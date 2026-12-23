"""Train and evaluate Physics-Informed Shared-Private Multimodal Encoder (V2) at scale."""
from argparse import ArgumentParser
import copy
from datetime import datetime
from importlib import import_module
import json
import sqlite3
import time

from joblib import dump, load
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from common import atomic_parquet, context, pcs, record
from modeling import OBS, retrieval, standardizer

BENCH = import_module("17_full_scale_benchmark")


def parse_args(parser: ArgumentParser):
    parser.add_argument("--max-train", type=int, default=100000,
                        help="Max training pairs (default 100,000; 0 for all 243,195)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--common-dim", type=int, default=4)
    parser.add_argument("--private-dim", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-cnn", action="store_true", help="Ablation: tabular image features only")


class ResBlock2d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class SharedPrivateNetV2(nn.Module):
    """Dual-branch CNN+photometry and spectral MLP with unnormalized continuous coordinates."""

    def __init__(self, img_feat_dim, spec_dim, common_dim=4, private_dim=4, use_cnn=True):
        super().__init__()
        self.common_dim = common_dim
        self.private_dim = private_dim
        self.use_cnn = use_cnn
        cnn_out = 64 if use_cnn else 0
        if use_cnn:
            self.cnn = nn.Sequential(
                nn.Conv2d(6, 16, 3, stride=2, padding=1, bias=False),  # 16x16
                nn.BatchNorm2d(16), nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),  # 8x8
                nn.BatchNorm2d(32), nn.SiLU(),
                ResBlock2d(32),
                nn.Conv2d(32, 48, 3, stride=2, padding=1, bias=False),  # 4x4
                nn.BatchNorm2d(48), nn.SiLU(),
                nn.Conv2d(48, 64, 3, stride=2, padding=1, bias=False),  # 2x2
                nn.BatchNorm2d(64), nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
        self.phot_enc = nn.Sequential(
            nn.Linear(img_feat_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(),
        )
        self.img_head = nn.Sequential(
            nn.Linear(cnn_out + 64, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, common_dim + private_dim),
        )
        self.spec_enc = nn.Sequential(
            nn.Linear(spec_dim, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, common_dim + private_dim),
        )
        # Dedicated contrastive projection heads (keeps c unnormalized & scale-preserving)
        self.proj_img = nn.Sequential(nn.Linear(common_dim, 32), nn.SiLU(), nn.Linear(32, 32))
        self.proj_spec = nn.Sequential(nn.Linear(common_dim, 32), nn.SiLU(), nn.Linear(32, 32))
        # Decoders (self + cross-modal)
        self.img_decoder = nn.Sequential(
            nn.Linear(common_dim + private_dim, 64), nn.SiLU(),
            nn.Linear(64, img_feat_dim),
        )
        self.spec_decoder = nn.Sequential(
            nn.Linear(common_dim + private_dim, 64), nn.SiLU(),
            nn.Linear(64, spec_dim),
        )
        self.cross_img_to_spec = nn.Sequential(nn.Linear(common_dim, 32), nn.SiLU(), nn.Linear(32, spec_dim))
        self.cross_spec_to_img = nn.Sequential(nn.Linear(common_dim, 32), nn.SiLU(), nn.Linear(32, img_feat_dim))

    def encode_image(self, img_feat, pixels=None, mask=None):
        h_phot = self.phot_enc(img_feat)
        if self.use_cnn:
            x = torch.cat((pixels * mask, mask.to(pixels.dtype)), dim=1)
            h = torch.cat((self.cnn(x), h_phot), dim=1)
        else:
            h = h_phot
        z = self.img_head(h)
        return z[:, :self.common_dim], z[:, self.common_dim:]

    def encode_spec(self, spec):
        z = self.spec_enc(spec)
        return z[:, :self.common_dim], z[:, self.common_dim:]

    def forward(self, img_feat, spec, pixels=None, mask=None):
        ci, ui = self.encode_image(img_feat, pixels, mask)
        cs, us = self.encode_spec(spec)
        return ci, ui, cs, us


def corr_penalty(a, b):
    """Scale-invariant squared cross-correlation between common and private coords."""
    a0 = a - a.mean(0, keepdim=True)
    b0 = b - b.mean(0, keepdim=True)
    a_std = a0.std(0, keepdim=True).clamp_min(1e-4)
    b_std = b0.std(0, keepdim=True).clamp_min(1e-4)
    corr = (a0 / a_std).T @ (b0 / b_std) / max(len(a) - 1, 1)
    return corr.square().mean()


def var_floor(z, target_std=1.0):
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(target_std - std).mean()


def compute_losses(model, img_feat, spec, pixels, mask, temperature=0.12):
    ci, ui, cs, us = model(img_feat, spec, pixels, mask)
    pi = F.normalize(model.proj_img(ci), dim=1)
    ps = F.normalize(model.proj_spec(cs), dim=1)
    logits = (pi @ ps.T) / temperature
    labels = torch.arange(len(img_feat), device=img_feat.device)
    infonce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    align_mse = F.mse_loss(ci, cs)
    img_recon = F.mse_loss(model.img_decoder(torch.cat((ci, ui), dim=1)), img_feat)
    spec_recon = F.mse_loss(model.spec_decoder(torch.cat((cs, us), dim=1)), spec)
    cross_i2s = F.mse_loss(model.cross_img_to_spec(ci), spec)
    cross_s2i = F.mse_loss(model.cross_spec_to_img(cs), img_feat)
    decorr = corr_penalty(ci, ui) + corr_penalty(cs, us)
    vfloor = var_floor(ci) + var_floor(cs) + var_floor(ui) + var_floor(us)

    # Balanced physics-informed total loss
    total = (
        0.5 * infonce
        + 0.5 * align_mse
        + 1.0 * img_recon
        + 1.0 * spec_recon
        + 0.5 * cross_i2s
        + 0.5 * cross_s2i
        + 0.5 * decorr
        + 0.2 * vfloor
    )
    return total, torch.stack([total, infonce, align_mse, img_recon, spec_recon, cross_i2s, cross_s2i, decorr, vfloor])


def decode_blobs_batch(cnn32_series, mask_series, indices):
    a = np.stack([np.frombuffer(cnn32_series.iloc[i], dtype="<f2") for i in indices]).reshape(-1, 3, 32, 32)
    b = np.stack([np.unpackbits(np.frombuffer(mask_series.iloc[i], dtype=np.uint8), count=3072) for i in indices])
    b = b.reshape(a.shape).astype(bool)
    return torch.from_numpy(a.astype(np.float32)), torch.from_numpy(b)


def train_one_seed(df, img_std, spec_std, fit_idx, stop_idx, args, seed, out_dir):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SharedPrivateNetV2(
        img_std.shape[1], spec_std.shape[1],
        common_dim=args.common_dim, private_dim=args.private_dim,
        use_cnn=not args.no_cnn,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    img_t = torch.from_numpy(img_std.astype(np.float32))
    spec_t = torch.from_numpy(spec_std.astype(np.float32))
    cnn32_col, mask_col = df["cnn32"], df["cnn32_mask"]

    # Pre-decode stopping set once
    stop_pix, stop_msk = decode_blobs_batch(cnn32_col, mask_col, stop_idx) if not args.no_cnn else (None, None)
    stop_img = img_t[stop_idx]
    stop_spec = spec_t[stop_idx]

    best_val = np.inf
    best_epoch = 0
    best_state = None
    history = []
    cols = ["total", "infonce", "align_mse", "img_recon", "spec_recon", "cross_i2s", "cross_s2i", "decorr", "vfloor"]

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(fit_idx)
        tr_sum = np.zeros(len(cols), dtype=float)
        tr_n = 0
        for start in range(0, len(perm), args.batch_size):
            batch = perm[start:start + args.batch_size]
            if len(batch) < 16:
                continue
            pix, msk = decode_blobs_batch(cnn32_col, mask_col, batch) if not args.no_cnn else (None, None)
            optimizer.zero_grad(set_to_none=True)
            loss, terms = compute_losses(model, img_t[batch], spec_t[batch], pix, msk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_sum += terms.detach().numpy() * len(batch)
            tr_n += len(batch)
        scheduler.step()
        tr_avg = tr_sum / max(tr_n, 1)

        model.eval()
        va_sum = np.zeros(len(cols), dtype=float)
        va_n = 0
        with torch.no_grad():
            for start in range(0, len(stop_idx), 512):
                sl = slice(start, min(start + 512, len(stop_idx)))
                pix = stop_pix[sl] if not args.no_cnn else None
                msk = stop_msk[sl] if not args.no_cnn else None
                _, terms = compute_losses(model, stop_img[sl], stop_spec[sl], pix, msk)
                bs = sl.stop - sl.start
                va_sum += terms.numpy() * bs
                va_n += bs
        va_avg = va_sum / max(va_n, 1)
        history.append({"epoch": ep, "split": "train", **dict(zip(cols, tr_avg))})
        history.append({"epoch": ep, "split": "inner_val", **dict(zip(cols, va_avg))})
        dt = time.time() - t0
        print(f"  seed={seed} ep={ep:02d}/{args.epochs} tr={tr_avg[0]:.4f} va={va_avg[0]:.4f} "
              f"(nce={va_avg[1]:.3f} alg={va_avg[2]:.3f} im={va_avg[3]:.3f} sp={va_avg[4]:.3f} "
              f"dc={va_avg[7]:.4f}) [{dt:.1f}s]", flush=True)
        if va_avg[0] < best_val - 1e-4:
            best_val = float(va_avg[0])
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
        elif ep - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "weights": best_state,
        "img_feat_dim": img_std.shape[1],
        "spec_dim": spec_std.shape[1],
        "common_dim": args.common_dim,
        "private_dim": args.private_dim,
        "use_cnn": not args.no_cnn,
        "best_epoch": best_epoch,
        "best_inner_val": best_val,
    }, out_dir / "model.pt")
    pd.DataFrame(history).to_csv(out_dir / "learning_curve.csv", index=False)
    return model, best_epoch, best_val


def encode_all(model, df, img_std, spec_std, use_cnn=True, batch_size=1024):
    model.eval()
    n = len(df)
    cdim, pdim = model.common_dim, model.private_dim
    c_arr = np.empty((n, cdim), dtype=np.float32)
    ci_arr = np.empty((n, cdim), dtype=np.float32)
    ui_arr = np.empty((n, pdim), dtype=np.float32)
    cs_arr = np.empty((n, cdim), dtype=np.float32)
    us_arr = np.empty((n, pdim), dtype=np.float32)
    img_t = torch.from_numpy(img_std.astype(np.float32))
    spec_t = torch.from_numpy(spec_std.astype(np.float32))
    cnn32_col, mask_col = df["cnn32"], df["cnn32_mask"]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            idx = np.arange(start, stop)
            pix, msk = decode_blobs_batch(cnn32_col, mask_col, idx) if use_cnn else (None, None)
            ci, ui, cs, us = model(img_t[start:stop], spec_t[start:stop], pix, msk)
            ci_np, ui_np = ci.numpy(), ui.numpy()
            cs_np, us_np = cs.numpy(), us.numpy()
            ci_arr[start:stop] = ci_np
            ui_arr[start:stop] = ui_np
            cs_arr[start:stop] = cs_np
            us_arr[start:stop] = us_np
            c_arr[start:stop] = 0.5 * (ci_np + cs_np)
    return c_arr, ci_arr, ui_arr, cs_arr, us_arr


def evaluate_manga_v2(run, cfg, model, img_scaler, spec_scaler, pixel_pca, use_cnn):
    previous = pd.read_parquet(run / "manga_pixel_predictions.parquet")
    ref = previous.loc[previous.method.eq("D_concat")].reset_index(drop=True)
    external = pd.read_parquet(run / "manga_analysis_sample.parquet")
    cutouts = pd.read_parquet(run / "manga_validation_cutouts.parquet")
    usable = external.merge(cutouts.loc[cutouts.status.eq("ok")], on=["targetid", "split"],
                            suffixes=("_nsa", ""), validate="one_to_one")
    usable = usable.set_index("targetid").loc[ref.targetid].reset_index()
    usable["ha_ew_outer_minus_inner"] = usable["ha_ew_ring3"] - usable["ha_ew_ring0"]
    usable["hdelta_a_outer_minus_inner"] = usable["hdelta_a_ring3"] - usable["hdelta_a_ring0"]

    vec = BENCH.pooled16_from_blobs(usable["cnn32"], usable["cnn32_mask"])
    img_raw = np.column_stack([usable[BENCH.IMAGE_PHOT_COLS].to_numpy(float), pixel_pca.transform(vec)])
    spec_raw = usable[pcs(cfg["spectral_seed"])].to_numpy(float)
    obs = usable[OBS].to_numpy(float)
    img_std = img_scaler.transform(img_raw)
    spec_std = spec_scaler.transform(spec_raw)
    c, ci, ui, cs, us = encode_all(model, usable, img_std, spec_std, use_cnn=use_cnn)

    variants = {
        "D_concat": np.column_stack([obs, img_raw, spec_raw]),
        "V2_joint": np.column_stack([obs, c, ui, us]),
        "V2_shared": np.column_stack([obs, c]),
        "V2_private": np.column_stack([obs, ui, us]),
        "V2_image_only": np.column_stack([usable[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), ci, ui]),
        "V2_spec_only": np.column_stack([usable[["z", "continuum_snr"]].to_numpy(float), cs, us]),
    }
    groups = ref.sky_group.to_numpy()
    folds = ref.fold.to_numpy()
    splits = [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in range(5)]
    targets = [
        ("dn4000_outer_minus_inner", usable["dn4000_outer_minus_inner"].to_numpy(float)),
        ("ha_ew_outer_minus_inner", usable["ha_ew_outer_minus_inner"].to_numpy(float)),
        ("hdelta_a_outer_minus_inner", usable["hdelta_a_outer_minus_inner"].to_numpy(float)),
    ]
    rows = []
    for tname, y in targets:
        preds = {k: np.full(len(usable), np.nan) for k in variants}
        for tr, va in splits:
            for name, X in variants.items():
                pipe = make_pipeline(standardizer(), Ridge(alpha=cfg["baseline"]["ridge_alpha"]))
                pipe.fit(X[tr], y[tr])
                preds[name][va] = pipe.predict(X[va])
        ref_err = np.abs(y - preds["D_concat"])
        for name, pred in preds.items():
            err = np.abs(y - pred)
            diff = ref_err - err
            mae_lo, mae_hi = BENCH.block_bootstrap_ci(err, groups, cfg["evaluation"]["bootstrap"], cfg["seed"])
            d_lo, d_hi = BENCH.block_bootstrap_ci(diff, groups, cfg["evaluation"]["bootstrap"], cfg["seed"])
            rows.append({
                "subset": "MaNGA_149_5fold",
                "target": tname,
                "method": name,
                "n_train": int(len(usable) * 4 // 5),
                "n_val": int(len(usable)),
                "n_blocks": int(len(np.unique(groups))),
                "mae": float(err.mean()),
                "mae_lo": mae_lo,
                "mae_hi": mae_hi,
                "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
                "D_minus_method": float(diff.mean()),
                "gain_lo": d_lo,
                "gain_hi": d_hi,
            })
    return rows


def main():
    args, cfg, run, _ = context(parse_args)
    torch.set_num_threads(4)
    out = run / "multimodal_v2"
    out.mkdir(exist_ok=True)
    db_path = run / "galaxy_database.sqlite3"

    print("Loading full development dataset and baseline PCA...", flush=True)
    df = BENCH.load_development(db_path)
    base_models = load(run / "full_scale" / "baselines_n243195.joblib")
    pixel_pca = base_models["pixel_pca"]

    tr_all = np.flatnonzero(df["split"].eq("train"))
    va_all = np.flatnonzero(df["split"].eq("validation"))
    va_fixed = np.flatnonzero(df["split"].eq("validation") & df["fixed_validation"].eq(1))

    # Build 38D image summary features using frozen train-fit pixel_pca
    vec = BENCH.pooled16_from_blobs(df["cnn32"], df["cnn32_mask"])
    img_raw = np.column_stack([df[BENCH.IMAGE_PHOT_COLS].to_numpy(float), pixel_pca.transform(vec)])
    del vec
    spec_raw = df[pcs(cfg["spectral_seed"])].to_numpy(float)
    obs = df[OBS].to_numpy(float)

    # Select training subset (prefix by sample_order, preserving stratified order)
    if args.max_train > 0 and args.max_train < len(tr_all):
        tr_sub = tr_all[:args.max_train]
    else:
        tr_sub = tr_all
    # Inner HEALPix-blocked stopping split (never touches outer validation!)
    tr_blocks = df.iloc[tr_sub]["healpix"].to_numpy()
    uniq_blocks = np.random.default_rng(cfg["seed"]).permutation(np.unique(tr_blocks))
    n_stop_blocks = max(10, len(uniq_blocks) // 12)
    stop_block_set = set(uniq_blocks[:n_stop_blocks].tolist())
    is_stop = np.isin(tr_blocks, list(stop_block_set))
    fit_idx = tr_sub[~is_stop]
    stop_idx = tr_sub[is_stop]
    if len(stop_idx) > 4096:
        stop_idx = np.random.default_rng(cfg["seed"]).choice(stop_idx, 4096, replace=False)

    img_scaler = standardizer().fit(img_raw[fit_idx])
    spec_scaler = StandardScaler().fit(spec_raw[fit_idx])
    img_std = img_scaler.transform(img_raw)
    spec_std = spec_scaler.transform(spec_raw)
    dump({"img_scaler": img_scaler, "spec_scaler": spec_scaler, "pixel_pca": pixel_pca,
          "image_columns": BENCH.IMAGE_PHOT_COLS}, out / "transforms.joblib")

    print(f"Training SharedPrivateNetV2: fit={len(fit_idx):,}, inner_stop={len(stop_idx):,}, "
          f"outer_val={len(va_all):,}, use_cnn={not args.no_cnn}", flush=True)

    all_metrics = []
    seed_coords = []
    seed_diags = []

    tr_mask = df["split"].eq("train").to_numpy()
    va_mask = df["split"].eq("validation").to_numpy()
    va_fixed_mask = va_mask & df["fixed_validation"].eq(1).to_numpy()
    group_ok = df["group_match"].fillna(0).astype(bool).to_numpy()
    y_group = np.where(group_ok, df["group_logmstar"].to_numpy(float), np.nan)
    y_group = np.where((y_group >= 5) & (y_group <= 14), y_group, np.nan)

    for seed in args.seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        sdir = out / f"seed{seed}"
        model, best_ep, best_va = train_one_seed(df, img_std, spec_std, fit_idx, stop_idx, args, seed, sdir)
        print(f"Encoding all {len(df):,} galaxies for seed {seed}...", flush=True)
        c, ci, ui, cs, us = encode_all(model, df, img_std, spec_std, use_cnn=not args.no_cnn)
        seed_coords.append((c, ci, ui, cs, us))

        # Cross-modal transfer & diagnostics on outer validation
        def lin_r2(X, Y):
            p = make_pipeline(standardizer(), Ridge(alpha=cfg["baseline"]["ridge_alpha"]))
            p.fit(X[tr_sub], Y[tr_sub])
            return float(r2_score(Y[va_all], p.predict(X[va_all])))

        ret = retrieval(df.iloc[va_fixed], ci[va_fixed], cs[va_fixed], cfg["baseline"])
        # Measure cross-correlation between common and private on validation
        c_va, ui_va, us_va = c[va_all], ui[va_all], us[va_all]
        corr_cu_i = float(np.abs(np.corrcoef(ci[va_all].T, ui_va.T)[:args.common_dim, args.common_dim:]).max())
        corr_cu_s = float(np.abs(np.corrcoef(cs[va_all].T, us_va.T)[:args.common_dim, args.common_dim:]).max())
        diag = {
            "seed": seed,
            "best_epoch": best_ep,
            "best_inner_val": best_va,
            "n_fit": int(len(fit_idx)),
            "n_inner_stop": int(len(stop_idx)),
            "retrieval_fixed509": ret,
            "val_r2_img_to_spec6": lin_r2(np.column_stack([ci, ui]), spec_raw),
            "val_r2_c_img_to_spec6": lin_r2(ci, spec_raw),
            "val_r2_spec_to_img38": lin_r2(np.column_stack([cs, us]), img_std),
            "val_r2_c_img_to_c_spec": float(r2_score(cs[va_all], ci[va_all])),
            "max_abs_corr_ci_ui_val": corr_cu_i,
            "max_abs_corr_cs_us_val": corr_cu_s,
            "std_c_val": c_va.std(axis=0).tolist(),
            "std_ui_val": ui_va.std(axis=0).tolist(),
            "std_us_val": us_va.std(axis=0).tolist(),
        }
        record(sdir / "diagnostics.json", diag)
        seed_diags.append(diag)
        print("  Diagnostics:", json.dumps({k: v for k, v in diag.items() if not k.startswith("std_")}, indent=2), flush=True)

        # Evaluate readouts on seed 42 (and group_logmstar on all seeds)
        variants = {
            "D_concat": np.column_stack([obs, img_raw, spec_raw]),
            "V2_joint": np.column_stack([obs, c, ui, us]),
            "V2_shared": np.column_stack([obs, c]),
            "V2_private": np.column_stack([obs, ui, us]),
            "V2_image_only": np.column_stack([df[["aperture_r_mag", "r50_px", "axis_ratio"]].to_numpy(float), ci, ui]),
            "V2_spec_only": np.column_stack([df[["z", "continuum_snr"]].to_numpy(float), cs, us]),
        }
        b = cfg["baseline"]
        rows_seed = []
        rows_seed.extend(BENCH.evaluate_target(
            df, tr_mask, va_fixed_mask, "group_logmstar", y_group, variants,
            b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_fixed113"
        ))
        rows_seed.extend(BENCH.evaluate_target(
            df, tr_mask, va_mask, "group_logmstar", y_group, variants,
            b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_full5716"
        ))
        if seed == args.seeds[0]:
            for tname, col, lo_v, hi_v in [
                ("fs_logmstar", "fs_logmstar", 5.0, 14.0),
                ("fs_log_ssfr", "fs_log_ssfr", -16.0, -6.0),
                ("fs_age", "fs_age", 0.0, 15.0),
                ("fs_tauv", "fs_tauv", 0.0, 10.0),
                ("observed_dn4000", "observed_dn4000", 0.5, 3.5),
            ]:
                y = df[col].to_numpy(float)
                y = np.where(np.isfinite(y) & (y >= lo_v) & (y <= hi_v), y, np.nan)
                rows_seed.extend(BENCH.evaluate_target(
                    df, tr_mask, va_mask, tname, y, variants,
                    b["ridge_alpha"], cfg["seed"], cfg["evaluation"]["bootstrap"], "DESI_val_full29k"
                ))
            rows_seed.extend(evaluate_manga_v2(run, cfg, model, img_scaler, spec_scaler, pixel_pca, not args.no_cnn))
        for r in rows_seed:
            r["seed"] = seed
        all_metrics.extend(rows_seed)

    # Save primary seed coordinates + Procrustes-aligned multi-seed uncertainty
    base_c, base_ci, base_ui, base_cs, base_us = seed_coords[0]
    coord_df = df[["targetid", "split", "healpix"]].copy()
    names_blocks = [("common", base_c), ("img_common", base_ci), ("img_private", base_ui),
                    ("spec_common", base_cs), ("spec_private", base_us)]
    for prefix, arr in names_blocks:
        for i in range(arr.shape[1]):
            coord_df[f"{prefix}_{i+1}"] = arr[:, i]

    if len(seed_coords) > 1:
        for b_idx, (prefix, base_arr) in enumerate(names_blocks):
            aligned_list = [base_arr]
            cmy = base_arr[tr_sub].mean(0)
            for sc in seed_coords[1:]:
                arr = sc[b_idx]
                cmx = arr[tr_sub].mean(0)
                R, _ = orthogonal_procrustes(arr[tr_sub] - cmx, base_arr[tr_sub] - cmy)
                aligned_list.append((arr - cmx) @ R + cmy)
            sd = np.std(aligned_list, axis=0, ddof=1)
            for i in range(sd.shape[1]):
                coord_df[f"seed_sd_{prefix}_{i+1}"] = sd[:, i]

    atomic_parquet(coord_df, out / "coordinates_all.parquet")
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(out / "metrics_v2.csv", index=False)
    record(out / "summary_v2.json", {
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "args": {k: str(v) if hasattr(v, "__fspath__") else v for k, v in vars(args).items()},
        "n_fit": int(len(fit_idx)),
        "n_inner_stop": int(len(stop_idx)),
        "seeds": seed_diags,
    })

    print("\n=== SUMMARY (Seed 42) ===")
    s0 = metrics_df.loc[metrics_df["seed"].eq(args.seeds[0])]
    for (subset, target), grp in s0.groupby(["subset", "target"], sort=False):
        print(f"\n[{subset} | {target}]")
        for r in grp.itertuples(index=False):
            print(f"  {r.method:15s} MAE={r.mae:.5f}  D-m={r.D_minus_method:+.5f} [{r.gain_lo:+.5f}, {r.gain_hi:+.5f}]")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
