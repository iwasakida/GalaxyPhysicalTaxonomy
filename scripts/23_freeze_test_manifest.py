"""Audit DESI test split, freeze N=1,024 stratified test manifest, and write pre-registered protocol."""
from datetime import datetime
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, atomic_parquet, context, digest, pcs, record

MANIFEST = import_module("01_manifest")


def main():
    _, cfg, run, _ = context()
    out = run / "final_test"
    out.mkdir(exist_ok=True)

    # 1) Load test split metadata (NO model predictions or scores!)
    obj_path = (ROOT / cfg["sources"]["objects"]).resolve()
    lat_path = (ROOT / cfg["sources"]["latent"]).resolve()
    phys_path = (ROOT / cfg["sources"]["physical"]).resolve()

    lat = pd.read_parquet(lat_path)
    test_lat = lat.loc[lat["split"].eq("test")].copy()
    test_lat["targetid"] = test_lat["targetid"].astype(np.int64)

    obj = pd.read_parquet(obj_path, columns=["targetid", "ra_deg", "dec_deg", "selected", "normalized", "shard", "shard_row"])
    obj["targetid"] = obj["targetid"].astype(np.int64)
    phys = pd.read_parquet(phys_path)
    phys["targetid"] = phys["targetid"].astype(np.int64)
    test_phys = phys.loc[phys["split"].eq("test")].copy()

    # Check zero overlap with development train/validation IDs and HEALPix blocks
    dev_manifest = pd.read_parquet(run / "manifest.parquet", columns=["targetid", "split", "healpix"])
    dev_ids = set(dev_manifest["targetid"].astype(np.int64).tolist())
    dev_hp = set(dev_manifest["healpix"].tolist())
    id_overlap = int(test_lat["targetid"].isin(dev_ids).sum())
    hp_overlap = int(test_lat["healpix"].isin(dev_hp).sum())
    if id_overlap > 0 or hp_overlap > 0:
        raise ValueError(f"Test leakage detected: id_overlap={id_overlap}, hp_overlap={hp_overlap}")

    # Merge objects + physical catalog on int64 targetid
    df = test_lat.merge(obj, on=["targetid", "shard", "shard_row"], how="inner", validate="one_to_one")
    df = df.merge(
        test_phys[["targetid", "group_match", "group_logmstar", "group_app_mag_r", "group_quiescent",
                   "fs_logmstar", "fs_sfr", "fs_age", "fs_tauv", "fs_dn4000", "fs_vdisp"]],
        on="targetid", how="left", validate="one_to_one",
    )

    # Exclude close pairs (<1") and external MaNGA/xGASS matches recorded in scale-v1 audit
    close_pairs = pd.read_csv(run / "close_pairs.csv")
    close_ids = set(close_pairs["targetid"].astype(np.int64)).union(set(close_pairs["targetid_other"].astype(np.int64)))
    ext_matches = pd.read_parquet(run / "external_matches.parquet")
    ext_ids = set(ext_matches["targetid"].astype(np.int64))

    excl_close = df["targetid"].isin(close_ids)
    excl_ext = df["targetid"].isin(ext_ids)
    bad_spec = ~np.isfinite(df[pcs(cfg["spectral_seed"])].to_numpy(float)).all(axis=1)
    keep = (~excl_close) & (~excl_ext) & (~bad_spec) & df["selected"].astype(bool) & df["normalized"].astype(bool)
    eligible = df.loc[keep].copy().reset_index(drop=True)

    # Stratify by bgs_class x z_band (same definition as 01_manifest.py)
    edges = [-np.inf, *cfg["z_edges"], np.inf]
    eligible["z_band"] = pd.cut(eligible["z"], bins=edges).astype(str)
    selected_1024 = MANIFEST.stratified(eligible, 1024, cfg["seed"]).reset_index(drop=True)
    selected_1024["sample_order"] = np.arange(1, len(selected_1024) + 1)

    atomic_parquet(selected_1024, out / "test_manifest_1024.parquet")

    # Lock SHA-256 hashes of all frozen models & transforms BEFORE evaluation
    frozen_artifacts = {
        "baselines_n243195": run / "full_scale" / "baselines_n243195.joblib",
        "v2_transforms": run / "multimodal_v2" / "transforms.joblib",
        "v2_seed42": run / "multimodal_v2" / "seed42" / "model.pt",
        "v2_seed43": run / "multimodal_v2" / "seed43" / "model.pt",
        "v2_seed44": run / "multimodal_v2" / "seed44" / "model.pt",
        "taxonomy_mixtures": run / "taxonomy_v2" / "mixture_models.joblib",
        "test_manifest_1024": out / "test_manifest_1024.parquet",
    }
    hashes = {k: digest(p) for k, p in frozen_artifacts.items()}
    audit = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "raw_test_rows": int(len(test_lat)),
        "excluded_close_pairs": int(excl_close.sum()),
        "excluded_external_matches": int(excl_ext.sum()),
        "eligible_test_rows": int(len(eligible)),
        "selected_test_1024": int(len(selected_1024)),
        "selected_test_1024_group_mass": int(selected_1024["group_match"].fillna(False).sum()),
        "selected_test_1024_healpix_blocks": int(selected_1024["healpix"].nunique()),
        "dev_id_overlap": id_overlap,
        "dev_healpix_overlap": hp_overlap,
        "frozen_sha256": hashes,
    }
    record(out / "test_protocol_audit.json", audit)

    # Write pre-registered protocol markdown
    proto = f"""# 事前登録：DESI 最終評価分割（`test`）1回限り評価プロトコル

固定日時：{audit['frozen_at']}。本プロトコルは **DESI `test` 分割の画像を1枚も取得・評価する前** に作成・凍結した。

## 1. テスト標本と漏洩監査
- 元のDESI `test` 分割：{audit['raw_test_rows']:,} 銀河（学習・検証との `TARGETID` 重複 = {id_overlap}、HEALPix重複 = {hp_overlap}）。
- 近接重複候補（<1秒角）隔離：{audit['excluded_close_pairs']} 件、MaNGA/xGASS外部候補隔離：{audit['excluded_external_matches']} 件。
- 適格テスト母集団：{audit['eligible_test_rows']:,} 銀河。
- 層化抽出（`bgs_class × z_band`, seed=42）：**{audit['selected_test_1024']:,} 銀河**（HEALPixブロック数 {audit['selected_test_1024_healpix_blocks']}、うちBGS Group恒星質量有効 {audit['selected_test_1024_group_mass']} 件）。
- 固定マニフェスト：[test_manifest_1024.parquet](final_test/test_manifest_1024.parquet)

## 2. 凍結モデル（再学習・ハイパーパラメータ調整なし）
| 成果物 | SHA-256 |
| --- | --- |
"""
    for k, h in hashes.items():
        proto += f"| `{k}` | `{h}` |\n"

    proto += """
## 3. 事前固定する評価手順と判定基準
1. **画像取得**：Legacy Surveys DR9（128×128, 0.262″/px, `grz` 線形FITS）を `test_manifest_1024.parquet` に対して取得。品質基準（WCSずれ ≤ 0.25 px, 無効画素率 ≤ 3%, 欠損バンドなし）を通過した同一ID集合のみで全手法を比較する。
2. **読出し器の適合**：すべての変換器（`pixel_pca`, `cca2`, `img_scaler`, `spec_scaler`, `SharedPrivateNetV2` 3初期値, `mixture_models`）は学習済みファイルをそのまま適用する。下流のRidge回帰器（`alpha=10`）は学習集合（243,195件）のみで1回適合し、`test` には推論のみを行う。
3. **主比較（対応ありHEALPixブロック再標本化 2,000回、95%区間）**：
   - `D_concat − V2_joint`（12次元共通・固有表現 vs 44次元単純連結）を `group_logmstar`、`fs_logmstar`、`fs_log_ssfr`、`fs_age`、`fs_tauv`、`fs_dn4000` で報告。
   - `D_concat − B_image`、`D_concat − C_spectrum`、`D_concat − E_cca2_residual`、`D_concat − A0_z_total_grz` を併記。
   - 95%区間がゼロを含む差は「改善未確定」と判定する。
4. **副次評価**：
   - 双方向検索 Recall@10（類似 `z, mag` 候補内、CCA2 vs `SharedPrivateNetV2` 3初期値）。
   - 画像のみ転用：$R^2(c_{\\text{img}} \\to c_{\\text{spec}})$、10成分GMM割当一致率、Brierスコア、信頼度別校正。
"""
    (run / "FINAL_TEST_PROTOCOL.md").write_text(proto)
    print(f"Froze test protocol: eligible={len(eligible):,}, selected={len(selected_1024):,}, "
          f"blocks={audit['selected_test_1024_healpix_blocks']}, group_mass={audit['selected_test_1024_group_mass']}")


if __name__ == "__main__":
    main()
