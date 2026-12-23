"""64x64 Residual CNN azimuthal scrambling ablation (testing nonlinear spiral arm / bar signal)."""
from argparse import ArgumentParser
import copy
from datetime import datetime
from importlib import import_module
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from common import context, record

FEATURES = import_module("03_features")
ABLATION = import_module("07_ablation")
BENCH = import_module("17_full_scale_benchmark")
SCALE_ABL = import_module("20_scale_ablation")


def parse_args(parser: ArgumentParser):
    parser.add_argument("--n-train", type=int, default=3000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])


class CNN64Regressor(nn.Module):
    """64x64 Residual CNN predicting 3 targets simultaneously (group_logmstar, fs_log_ssfr, observed_dn4000)."""

    def __init__(self, out_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),  # 32x32
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),  # 16x16
            nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),  # 8x8
            nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),  # 4x4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 48), nn.SiLU(),
            nn.Linear(48, out_dim),
        )

    def forward(self, x, m):
        return self.net(torch.cat((x * m, m.to(x.dtype)), dim=1))


def downsample64(linear, masks, asinh_scale=0.04):
    transformed = np.arcsinh(linear / asinh_scale).astype(np.float32)
    pooled, pmask = FEATURES.block_pool(transformed, masks, 2)
    return pooled.astype(np.float32), pmask.astype(bool)


def warp_dataset(linear, masks, df, kind, seed, edges):
    if kind == "original":
        return linear, masks
    rng = np.random.default_rng(seed)
    phases = rng.uniform(-np.pi, np.pi, size=(len(df), len(edges)))
    out_im = np.empty_like(linear)
    out_mk = np.empty_like(masks)
    for i, r in enumerate(df.itertuples(index=False)):
        q = float(np.clip(r.axis_ratio, 0.35, 1.0)) if np.isfinite(r.axis_ratio) else 1.0
        pa = float(r.position_angle_rad) if np.isfinite(r.position_angle_rad) else 0.0
        angles = np.zeros(len(edges) + 1)
        if kind == "global":
            angles[:] = phases[i, 0]
        if kind in ("center", "all"):
            angles[:3] = phases[i, :3]
        if kind in ("outer", "all"):
            angles[3:6] = phases[i, 3:6]
        im_w, mk_w, _ = ABLATION.warp(linear[i], masks[i], r.cx, r.cy, q, pa, angles, edges)
        out_im[i] = im_w
        out_mk[i] = mk_w
    return out_im, out_mk


def train_cnn64(x_tr, m_tr, y_tr_std, y_tr_ok, x_stop, m_stop, y_stop_std, y_stop_ok, epochs, batch_size, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CNN64Regressor(out_dim=y_tr_std.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    xt, mt = torch.from_numpy(x_tr), torch.from_numpy(m_tr)
    yt, yk = torch.from_numpy(y_tr_std.astype(np.float32)), torch.from_numpy(y_tr_ok.astype(np.float32))
    xs, ms = torch.from_numpy(x_stop), torch.from_numpy(m_stop)
    ys, ysk = torch.from_numpy(y_stop_std.astype(np.float32)), torch.from_numpy(y_stop_ok.astype(np.float32))

    best_loss, best_state = np.inf, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xt))
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            if len(b) < 8:
                continue
            opt.zero_grad(set_to_none=True)
            pred = model(xt[b], mt[b])
            loss = (F.smooth_l1_loss(pred, yt[b], reduction="none") * yk[b]).sum() / yk[b].sum().clamp_min(1)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            ps = model(xs, ms)
            vloss = float(((F.smooth_l1_loss(ps, ys, reduction="none") * ysk).sum() / ysk.sum().clamp_min(1)).item())
        if vloss < best_loss:
            best_loss = vloss
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_cnn64(model, x, m, scaler, batch_size=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(x), batch_size):
            e = min(s + batch_size, len(x))
            preds.append(model(torch.from_numpy(x[s:e]), torch.from_numpy(m[s:e])).numpy())
    return scaler.inverse_transform(np.concatenate(preds, axis=0))


def main():
    args, cfg, run, _ = context(parse_args)
    torch.set_num_threads(4)
    out = run / "ablation_cnn64"
    out.mkdir(exist_ok=True)
    db_path = run / "galaxy_database.sqlite3"
    print(f"Loading 64x64 CNN ablation sample (n_train={args.n_train}, n_val={args.n_val})...", flush=True)
    df = SCALE_ABL.load_ablation_sample(db_path, args.n_train, args.n_val, cfg["seed"])
    tr_idx = np.flatnonzero(df["split"].eq("train"))
    va_idx = np.flatnonzero(df["split"].eq("validation"))

    # Inner HEALPix stopping split inside train
    tr_blocks = df.iloc[tr_idx]["healpix"].to_numpy()
    uniq_b = np.random.default_rng(cfg["seed"]).permutation(np.unique(tr_blocks))
    stop_b = set(uniq_b[:max(8, len(uniq_b) // 8)].tolist())
    is_stop = np.isin(tr_blocks, list(stop_b))
    fit_idx = tr_idx[~is_stop]
    stop_idx = tr_idx[is_stop]
    print(f"Split: fit={len(fit_idx)}, inner_stop={len(stop_idx)}, outer_val={len(va_idx)} "
          f"({df.iloc[va_idx]['healpix'].nunique()} blocks)", flush=True)

    linear, masks = SCALE_ABL.load_linear_fits(df)
    target_names = ["group_logmstar", "fs_log_ssfr", "observed_dn4000"]
    y_all = np.column_stack([df[t].to_numpy(float) for t in target_names])
    y_ok = np.isfinite(y_all)
    # Standardize targets on fit_idx
    scaler = StandardScaler()
    y_fit_clean = np.where(y_ok[fit_idx], y_all[fit_idx], np.nan)
    means = np.nanmean(y_fit_clean, axis=0)
    stds = np.nanstd(y_fit_clean, axis=0)
    scaler.mean_, scaler.scale_, scaler.var_ = means, stds, stds ** 2
    y_std = np.where(y_ok, (y_all - means) / stds, 0.0)

    x64_orig, m64_orig = downsample64(linear, masks)
    edges = [4, 8, 16, 24, 32, 40]
    blocks_va = df.iloc[va_idx]["healpix"].to_numpy()
    va_df = df.iloc[va_idx]
    summary_rows, strat_rows = [], []

    for seed in args.seeds:
        t0 = time.time()
        print(f"\n--- Seed {seed}: training original 64x64 CNN ---", flush=True)
        orig_model = train_cnn64(
            x64_orig[fit_idx], m64_orig[fit_idx], y_std[fit_idx], y_ok[fit_idx],
            x64_orig[stop_idx], m64_orig[stop_idx], y_std[stop_idx], y_ok[stop_idx],
            args.epochs, args.batch_size, seed,
        )
        p_orig = predict_cnn64(orig_model, x64_orig[va_idx], m64_orig[va_idx], scaler)
        e_orig = np.abs(p_orig - y_all[va_idx])
        for j, tname in enumerate(target_names):
            ok_j = y_ok[va_idx, j]
            lo, hi = BENCH.block_bootstrap_ci(e_orig[ok_j, j], blocks_va[ok_j], 2000, cfg["seed"])
            summary_rows.append({
                "seed": seed, "target": tname, "eval_type": "unchanged", "variant": "original",
                "n_val": int(ok_j.sum()), "mae": float(e_orig[ok_j, j].mean()),
                "delta_vs_orig": 0.0, "delta_lo": 0.0, "delta_hi": 0.0, "mae_lo": lo, "mae_hi": hi,
            })
        print(f"  Original CNN val MAE: " + ", ".join(
            f"{t}={e_orig[y_ok[va_idx, j], j].mean():.4f}" for j, t in enumerate(target_names)
        ) + f" [{time.time() - t0:.1f}s]", flush=True)

        # Frozen sensitivity on global, center, outer, all; Retrained on global and all
        for kind in ("global", "center", "outer", "all"):
            w_im, w_mk = warp_dataset(linear, masks, df, kind, seed, edges)
            x64_w, m64_w = downsample64(w_im, w_mk)
            # 1) Frozen sensitivity
            p_f = predict_cnn64(orig_model, x64_w[va_idx], m64_w[va_idx], scaler)
            e_f = np.abs(p_f - y_all[va_idx])
            for j, tname in enumerate(target_names):
                ok_j = y_ok[va_idx, j]
                diff = e_f[ok_j, j] - e_orig[ok_j, j]
                lo, hi = BENCH.block_bootstrap_ci(diff, blocks_va[ok_j], 2000, cfg["seed"])
                summary_rows.append({
                    "seed": seed, "target": tname, "eval_type": "frozen_sensitivity", "variant": kind,
                    "n_val": int(ok_j.sum()), "mae": float(e_f[ok_j, j].mean()),
                    "delta_vs_orig": float(diff.mean()), "delta_lo": lo, "delta_hi": hi,
                    "mae_lo": np.nan, "mae_hi": np.nan,
                })
            # 2) Retrained on global & all (key comparison: does all degrade more than global?)
            if kind in ("global", "all"):
                m_refit = train_cnn64(
                    x64_w[fit_idx], m64_w[fit_idx], y_std[fit_idx], y_ok[fit_idx],
                    x64_w[stop_idx], m64_w[stop_idx], y_std[stop_idx], y_ok[stop_idx],
                    args.epochs, args.batch_size, seed,
                )
                p_r = predict_cnn64(m_refit, x64_w[va_idx], m64_w[va_idx], scaler)
                e_r = np.abs(p_r - y_all[va_idx])
                for j, tname in enumerate(target_names):
                    ok_j = y_ok[va_idx, j]
                    diff = e_r[ok_j, j] - e_orig[ok_j, j]
                    lo, hi = BENCH.block_bootstrap_ci(diff, blocks_va[ok_j], 2000, cfg["seed"])
                    summary_rows.append({
                        "seed": seed, "target": tname, "eval_type": "refit_retrained", "variant": kind,
                        "n_val": int(ok_j.sum()), "mae": float(e_r[ok_j, j].mean()),
                        "delta_vs_orig": float(diff.mean()), "delta_lo": lo, "delta_hi": hi,
                        "mae_lo": np.nan, "mae_hi": np.nan,
                    })
                    if seed == args.seeds[0]:
                        for sname, smask in [
                            ("resolved_r50_gt8", va_df["r50_px"].gt(8.0).to_numpy()),
                            ("compact_r50_le8", va_df["r50_px"].le(8.0).to_numpy()),
                            ("faceon_q_gt0.7", va_df["axis_ratio"].gt(0.7).to_numpy()),
                            ("inclined_q_le0.7", va_df["axis_ratio"].le(0.7).to_numpy()),
                        ]:
                            m_sub = ok_j & smask
                            if m_sub.sum() >= 30:
                                sl, sh = BENCH.block_bootstrap_ci(
                                    e_r[m_sub, j] - e_orig[m_sub, j], blocks_va[m_sub], 2000, cfg["seed"]
                                )
                                strat_rows.append({
                                    "target": tname, "variant": kind, "stratum": sname, "n": int(m_sub.sum()),
                                    "delta_vs_orig": float((e_r[m_sub, j] - e_orig[m_sub, j]).mean()),
                                    "delta_lo": sl, "delta_hi": sh,
                                })
                print(f"  Retrained {kind:6s} val MAE: " + ", ".join(
                    f"{t}={e_r[y_ok[va_idx, j], j].mean():.4f}" for j, t in enumerate(target_names)
                ), flush=True)

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(out / "cnn64_ablation_summary.csv", index=False)
    pd.DataFrame(strat_rows).to_csv(out / "cnn64_ablation_stratified.csv", index=False)
    record(out / "cnn64_ablation_meta.json", {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_fit": int(len(fit_idx)), "n_inner_stop": int(len(stop_idx)), "n_val": int(len(va_idx)),
        "seeds": args.seeds, "epochs": args.epochs, "edges_px": edges,
    })

    print("\n=== 64x64 CNN AZIMUTHAL ABLATION (Mean across seeds) ===")
    agg = res_df.groupby(["target", "eval_type", "variant"], sort=False)[
        ["mae", "delta_vs_orig", "delta_lo", "delta_hi"]
    ].mean().reset_index()
    print(agg.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
