"""Compare CCA gains across sizes using paired errors and frozen validation cohorts."""
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import context

SIZES = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 70000, 131072, 243195)
METHODS = ("D_concat", "E_cca_residual")
MANGA_OUTCOME = "dn4000_outer_minus_inner"


def get_gains(frame, block, outcome):
    used = frame.loc[frame.method.isin(METHODS)].copy()
    used["absolute_error"] = (used[outcome] - used.prediction).abs()
    if used.targetid.dtype != np.int64:
        raise ValueError("Comparison requires exact int64 TARGETIDs")
    paired = used.pivot(index=["targetid", block, outcome], columns="method", values="absolute_error")
    if list(paired.columns) != list(METHODS) or paired.isna().any().any():
        raise ValueError("Incomplete same-object comparisons")
    paired["gain"] = paired[METHODS[0]] - paired[METHODS[1]]
    return paired


def intervals(values, blocks, seed, reps):
    _, at = np.unique(blocks, return_inverse=True)
    counts = np.bincount(at)
    sums = np.bincount(at, weights=values)
    draws = np.random.default_rng(seed).integers(len(counts), size=(reps, len(counts)))
    return np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975])


def summarize(datasets, cfg):
    rows = []
    for name, block, target, frames in datasets:
        if 1024 not in frames:
            continue
        base = get_gains(frames[1024], block, target)
        previous = get_gains(frames[70000], block, target) if 70000 in frames else None
        for n, frame in sorted(frames.items()):
            scores = get_gains(frame, block, target)
            if not scores.index.equals(base.index):
                raise ValueError(f"{name}, {n}: fixed validation targets, blocks or outcomes changed")
            blocks = scores.index.get_level_values(block).to_numpy()
            gain = scores.gain.to_numpy()
            change = gain - base.gain.to_numpy()
            seed, reps = cfg["seed"], cfg["evaluation"]["bootstrap"]
            lo, hi = intervals(gain, blocks, seed, reps)
            dl, dh = intervals(change, blocks, seed, reps)
            recent = {}
            if previous is not None and n > 70000:
                delta = gain - previous.gain.to_numpy()
                lower, upper = intervals(delta, blocks, seed, reps)
                recent = {"change_from_70000": delta.mean(), "change_70k_lo": lower, "change_70k_hi": upper}
            rows.append({"dataset": name, "n_train_pairs": n, "n_validation": len(scores),
                         "n_blocks": len(np.unique(blocks)), "concat_mae": scores[METHODS[0]].mean(),
                         "cca_mae": scores[METHODS[1]].mean(), "cca_gain": gain.mean(),
                         "gain_lo": lo, "gain_hi": hi, "gain_change_from_1024": change.mean(),
                         "gain_change_lo": dl, "gain_change_hi": dh, **recent})
    return pd.DataFrame(rows)


def fixed_manga(run):
    frames = {}
    original = pd.read_parquet(run / "manga_pixel_predictions.parquet")
    frozen = original.loc[original.method.eq(METHODS[0])].set_index("targetid").sort_index()
    columns = ["fold", "sky_group", MANGA_OUTCOME]
    for n in SIZES:
        path = run / "manga_pixel_curve" / f"n{n}" / "manga_pixel_predictions.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        for name, rows in frame.groupby("method"):
            aligned = rows.set_index("targetid").sort_index()
            if not aligned[columns].equals(frozen[columns]):
                raise ValueError(f"MaNGA size {n} method {name}: fixed labels, groups or folds changed")
        frames[n] = frame
    return frames


def method_table(frames, outcome):
    samples = []
    for n, rows in sorted(frames.items()):
        error = (rows[outcome] - rows.prediction).abs()
        summary = (rows.assign(absolute_error=error).groupby("method", sort=False).absolute_error
                   .agg(["mean", "size"]).reset_index().rename(columns={"mean": "mae", "size": "n_validation"}))
        samples.append(summary.assign(n_train_pairs=n))
    return pd.concat(samples, ignore_index=True)


def plot_methods(desi, manga, output):
    labels = ["A · Conditions", "B · Image + conditions", "C · Spectrum + conditions",
              "D · Concatenation", "E · CCA + residuals", "F · CNN–MLP"]
    names = {"A_conditions": 0, "B_image_or_photometry": 1, "B_image": 1,
             "C_spectrum": 2, "D_concat": 3, "E_cca_residual": 4,
             "F_joint": 5, "F_shared_private": 5}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, rows, title, unit in zip(axes, (desi, manga),
                                     ("DESI · 113 galaxies", "MaNGA · 149 galaxies"),
                                     ("Stellar mass MAE (dex)", "Outer − inner Dₙ4000 MAE")):
        for method, series in rows.groupby("method"):
            if method not in names:
                continue
            index = names[method]
            scores = series.groupby("n_train_pairs").mae.mean()
            ax.plot(scores.index, scores, "o-" if index != 4 else "s--",
                    color=f"C{index}", label=labels[index], markersize=4)
        ax.set(xscale="log", title=title, xlabel="Training pairs", ylabel=unit)
        ticks = [512, 2048, 8192, 32768, 70000, 131072, 243195]
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks], rotation=30, ha="right")
        ax.grid(alpha=.2)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(output / "method_curves.png", dpi=170)
    plt.close(fig)


def publish(run, table, manga):
    output = run / "cca_size_comparison"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "paired_gains.csv", index=False)
    if manga:
        by_method = method_table(manga, MANGA_OUTCOME)
        by_method.to_csv(output / "manga_methods.csv", index=False)
        desi = pd.read_csv(run / "curves_image" / "metrics.csv")
        plot_methods(desi.loc[desi.n_train_pairs.isin(SIZES)], by_method, output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (name, points) in zip(axes, table.groupby("dataset", sort=False)):
        x = points.n_train_pairs
        ax.axhline(0, color="0.4", linewidth=1)
        ax.errorbar(x, points.cca_gain, yerr=[points.cca_gain - points.gain_lo, points.gain_hi - points.cca_gain],
                    fmt="o-", capsize=4, linewidth=1.5)
        ax.set(xscale="log", title=name, xlabel="Training image–spectrum pairs", ylabel="MAE(concat) − MAE(CCA)")
        sizes = sorted(x)
        ticks = [v for v, following in zip(sizes, sizes[1:]) if following / v >= 1.12] + sizes[-1:]
        ax.set_xticks(ticks, [f"{n:,}" for n in ticks], rotation=35, ha="right")
        ax.minorticks_off()
        ax.grid(alpha=.2)
    fig.savefig(output / "paired_gains.png", dpi=170)
    plt.close(fig)
    t = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = ["# 学習件数とCCAの改善幅", "", f"更新 {t}。実行ID scale-v1。", "",
             "改善幅は「単純連結のMAE − CCA共通座標＋残差のMAE」。正の値がCCAの改善。"
             "区間は同じ銀河の誤差を対応させ、空域・群ブロックを2,000回再標本化して算出した。モデルの再学習によるばらつきは含まない。"
             "1,024件との差の区間も同じブロックを使った。", ""]
    for name, points in table.groupby("dataset", sort=False):
        desc = "恒星質量（dex）。" if name.startswith("DESI") else "外環−内環のDₙ4000。"
        lines.extend([f"## {name}", "", f"{desc} 検証{points.n_validation.iloc[0]}銀河・{points.n_blocks.iloc[0]}ブロック。", "",
                      "| 学習ペア | 単純連結MAE | CCA MAE | 改善幅 [95%区間] | 1,024件からの改善幅の変化 [95%区間] |",
                      "| ---: | ---: | ---: | ---: | ---: |"])
        for r in points.itertuples(index=False):
            lines.append(f"| {r.n_train_pairs:,} | {r.concat_mae:.6f} | {r.cca_mae:.6f} | "
                         f"{r.cca_gain:+.7f} [{r.gain_lo:+.7f}, {r.gain_hi:+.7f}] | "
                         f"{r.gain_change_from_1024:+.4f} [{r.gain_change_lo:+.4f}, {r.gain_change_hi:+.4f}] |")
        lines.append("")
        latest = points.iloc[-1]
        if pd.notna(latest.get("change_from_70000")):
            lines.extend([f"70,000件から{latest.n_train_pairs:,}件への改善幅の変化は"
                          f"{latest.change_from_70000:+.6f} [95%区間 {latest.change_70k_lo:+.6f}, "
                          f"{latest.change_70k_hi:+.6f}]。", ""])
    missing = any(not table.loc[table.dataset.eq(name), "n_train_pairs"].eq(4096).any()
                  for name in ("DESI stellar mass", "MaNGA Dn4000"))
    status = "4,096件は取得または評価の完了待ち。" if missing else "2,048件と4,096件の両方を比較済み。"
    if table.n_train_pairs.max() > 4096:
        by_dataset = table.groupby("dataset").n_train_pairs.max()
        status = "最新の比較は" + "、".join(f"{name} {n:,}件" for name, n in by_dataset.items()) + "。"
    lines.extend([status, "", "MaNGAの149件と5分割は既報の512件モデルの評価と同一。"
                  "今回の画像モデルの学習からは隔離済みで、131銀河は既存分光VAEの学習対象だった。", "",
                  "[改善幅の図](paired_gains.png) · [CSV](paired_gains.csv) · [DESIの手法別学習曲線](../curves_image/learning_curves.png)"])
    if manga:
        lines.extend(["", "[MaNGAの全手法・全サイズの精度表](manga_methods.csv) · "
                      "[両標本の手法別学習曲線](method_curves.png)。点は実測値。FはDESIで3シード平均、MaNGAでシード42。"])
    if not missing:
        d = table.loc[table.dataset.eq("DESI stellar mass")].set_index("n_train_pairs")
        m = table.loc[table.dataset.eq("MaNGA Dn4000")].set_index("n_train_pairs")
        dd = d.iloc[-1]
        md = m.iloc[-1]
        dn, mn = int(dd.name), int(md.name)
        change_note = ("変化の95%区間はゼロを含むため、改善幅が変わったかは確定していない。"
                       if dd.gain_change_lo <= 0 <= dd.gain_change_hi else
                       "変化の95%区間はゼロを含まない。")
        manga_note = ("95%区間はゼロを含み、MaNGAでの改善は確認できなかった。"
                      if md.gain_lo <= 0 <= md.gain_hi else "95%区間はゼロを含まない。")
        lines.extend(["", "## 判定", "",
                      f"DESIのCCA改善幅の点推定は1,024件で{d.loc[1024, 'cca_gain']:+.4f} dex、"
                      f"2,048件で{d.loc[2048, 'cca_gain']:+.4f} dex、最新の{dn:,}件で{dd.cca_gain:+.6f} dex。"
                      f"{dn:,}件と1,024件の改善幅の差は{dd.gain_change_from_1024:+.4f} dex。{change_note}", "",
                      f"MaNGAの{mn:,}件モデルの改善幅は{md.cca_gain:+.4f}。{manga_note}"])
        if dn >= 70000:
            lines.extend(["", "このCCAは両モダリティの残差を全て残すため、共通得点から元の標準化特徴を線形に復元できる。"
                          "単純連結とは特徴の座標系とリッジ正則化の効き方が異なる。"
                          "大標本での微小な誤差差から、独立した物理情報の改善は示せない。"])

    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(table.to_string(index=False))


def main():
    _, cfg, run, _ = context()
    p = pd.read_parquet(run / "curves_image" / "predictions.parquet")
    desi = {n: p.loc[p.n_train_pairs.eq(n)] for n in SIZES
            if p.n_train_pairs.eq(n).any()}
    manga = fixed_manga(run)
    table = summarize([("DESI stellar mass", "healpix", "group_logmstar", desi),
                       ("MaNGA Dn4000", "sky_group", MANGA_OUTCOME, manga)], cfg)
    if not len(table):
        raise ValueError("Missing matched comparison baseline at 1,024")
    publish(run, table, manga)


if __name__ == "__main__":
    main()
