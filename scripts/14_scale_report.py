"""Refresh a readable run report from committed shards and measured results."""
from datetime import datetime
from importlib import import_module
import json
import shutil

import pandas as pd

from common import context, digest, environment, record

ACQUIRE = import_module("09_acquire_scale")


def main():
    _, _, run, raw = context()
    audit = json.loads((run / "audit.json").read_text())
    statuses = ACQUIRE.status_index(run / "image_shards")
    pilot = run / "pilot_reused.parquet"
    if pilot.exists():
        columns = ["targetid", "split", "sample_order", "status", "source", "bytes"]
        statuses = pd.concat([pd.read_parquet(pilot, columns=columns), statuses], ignore_index=True)
        statuses = statuses.drop_duplicates("targetid", keep="first")
    valid = statuses.loc[statuses.status.eq("ok")]
    counts = {str(k): int(v) for k, v in valid.split.value_counts().items()}
    train = audit["sample"]["train"]
    n_im = counts.get("train", 0)
    when = datetime.now().astimezone().isoformat(timespec="seconds")
    report = {"timestamp": when, "train_candidates": train, "validation_candidates": audit["sample"]["validation"],
              "image_counts": counts, "status": statuses.groupby(["split", "status"]).size().rename("n").reset_index().to_dict("records"),
              "raw_development_fits_bytes": int(pd.to_numeric(valid.bytes).sum()),
              "disk_available_bytes": shutil.disk_usage(raw).free, "environment": environment()}
    lines = ["# データの整備と学習曲線", "", f"更新 {when}、実行ID {run.name}。", "",
             f"候補は学習{train:,}件・検証{audit['sample']['validation']:,}件。確認済みのFITSは学習{n_im:,}件・"
             f"検証{counts.get('validation', 0):,}件。学習{train - n_im:,}件は未取得または未確認。"
             "最初のパイロットから再利用した画像を含む。", "",
             f"質量ラベル付き候補は学習{audit['labels']['train']:,}件・検証{audit['labels']['validation']:,}件。"
             "DESI最終評価分割のスコアは未算出。", ""]
    names = ["A_conditions", "B_image_or_photometry", "C_spectrum", "D_concat", "E_cca_residual", "F_joint"]
    for mode, label in [("image", "実FITS画像と分光"), ("catalog", "測光カタログ値と分光")]:
        path = run / f"curves_{mode}" / "metrics.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path)
        title = "学習ペア" if mode == "image" else "抽出母集団"
        methods = [n for n in names if n in m.method.unique()]
        headers = [title, "質量ラベル付き学習件数", *[n.split("_")[0] for n in methods]]
        lines.extend([f"## {label}", "",
                      f"同一の検証{int(m.n_validation.iloc[0]):,}件における恒星質量のMAE（dex）。"])
        if mode == "image":
            lines.append("FはCNN–MLPの3初期値の平均。最初の256学習画像は前回の実行から再利用した。")
        else:
            lines.append("BにはBGS Groupの静止系g−r色を用いた。測光カタログの比較で、画像ピクセルは未使用。")
        lines.extend(["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        for n, rows in m.groupby("n_train_pairs"):
            avg = rows.groupby("method").mae.mean()
            vals = [f"{n:,}", f"{int(rows.n_train.iloc[0]):,}", *[f"{avg[k]:.3f}" if k in avg else "—" for k in methods]]
            lines.append("| " + " | ".join(vals) + " |")
        lines.extend(["", f"[学習曲線](curves_{mode}/learning_curves.png) · [精度表](curves_{mode}/metrics.csv)", ""])
        report[mode] = {"max_curve_n": int(m.n_train_pairs.max()), "metrics_sha256": digest(path)}
    labels_path = run / "manga_label_summary.json"
    if labels_path.exists():
        labels = json.loads(labels_path.read_text())
        report["manga"] = labels
        lines.extend(["## MaNGA DR17", "", f"対象{labels['externally_reserved_ids']}銀河・{labels['planned_observations']}観測。"
                      f"品質基準を満たしたDₙ4000の銀河ラベルは{labels['usable_unique_labels']}件。"
                      f"有効半径がPSFより大きい対象は{labels['resolved_re_gt_psf']}件。", "",
                      "[ラベル](manga_radial_labels.parquet) · [観測監査](manga_maps_audit.parquet)", ""])
    for fname, label in [("manga_curve_comparison.csv", "NSA測光・形態と分光"), ("manga_pixel_metrics.csv", "DR9実画像と分光")]:
        path = run / fname
        if not path.exists():
            continue
        m = pd.read_csv(path)
        if "sample" in m:
            m = m.loc[m["sample"].eq("all_quality")]
        lines.extend([f"### {label}", "", "半径0.3–0.6から1.2–1.5 RₑへのDₙ4000差を5分割で評価。",
                      "差は単純連結のMAEから各手法のMAEを引いた値。", "",
                      "| 手法 | 件数 | MAE | 差 [95%区間] |", "| --- | ---: | ---: | --- |"])
        for row in m.itertuples(index=False):
            lines.append(f"| {row.method} | {row.n} | {row.mae:.3f} | {row.D_minus_method:.3f} "
                         f"[{row.improvement_lo:.3f}, {row.improvement_hi:.3f}] |")
        lines.extend(["", f"[精度表]({fname})", ""])
    paired = run / "cca_size_comparison" / "paired_gains.csv"
    if paired.exists():
        results = pd.read_csv(paired)
        milestones = {name: sorted(group.n_train_pairs.astype(int).tolist())
                      for name, group in results.groupby("dataset")}
        report["cca_milestones"] = milestones
        lines.extend(["## CCAと単純連結のサイズ別比較", "",
                      "同一の検証ID・空域を用い、誤差差と1,024件からの変化を対応ありで推定した。",
                      "[DESI・MaNGAの改善幅と区間](cca_size_comparison/REPORT.md)", ""])
    if (run / "database_coverage.json").exists():
        lines.extend(["## 銀河データベース", "",
                      "[SQLite本体](galaxy_database.sqlite3) · [最新の収録件数](database_coverage.json) · "
                      "[データベースの仕様](../../DATABASE.md)", ""])
    record(run / "scale_progress.json", report)
    (run / "PROGRESS.md").write_text("\n".join(lines) + "\n")
    print(f"{run.name}: {counts}, {report.get('manga', {}).get('usable_unique_labels', 0)} MaNGA labels")


if __name__ == "__main__":
    main()
