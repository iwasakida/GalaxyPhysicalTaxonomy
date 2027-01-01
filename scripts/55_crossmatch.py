"""Forced photometry and exact DRPall match. Preserve negative measurements."""

import hashlib
from importlib import import_module

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.stats import median_abs_deviation

fetch = import_module("54_uv_ir_images")
root, run, out = fetch.root, fetch.run, fetch.out
bands = {
    "galex": ("nuv", "fuv"),
    "unwise-neo7": ("w1", "w2"),
    "unwise-w3w4": ("w3", "w4"),
}
width = {"nuv": 5.3, "fuv": 4.2, "w1": 6.1, "w2": 6.4, "w3": 6.5, "w4": 12.0}


def aperture(im, mask, pix):
    # Shift the identical weighted aperture onto surrounding sky.
    sums = fftconvolve(im, mask[::-1, ::-1], mode="same")
    y, x = np.indices(im.shape) - len(im) // 2
    rho = pix * np.hypot(y, x)
    sky = sums[(rho >= 42) & (rho <= 49)]
    noise = median_abs_deviation(sky, scale="normal")
    signal = np.sum(im * mask) - np.median(sky)
    return signal, signal / noise if noise > 0 else np.nan


def measure(r, layer, path, ring_psf=8):
    labels, pix, n = fetch.layers[layer]
    data, h = fits.getdata(path, header=True)
    assert data.shape == (2, n, n) and h["BANDS"] == labels
    np.testing.assert_allclose(
        [
            h["CRVAL1"],
            h["CRVAL2"],
            h["CRPIX1"],
            h["CRPIX2"],
            h["CD1_1"] * 3600,
            h["CD2_2"] * 3600,
        ],
        [r.ra_deg, r.dec_deg, (n + 1) / 2, (n + 1) / 2, -pix, pix],
        atol=1e-7,
        rtol=0,
    )
    re = r.effective_radius_arcsec
    a = np.deg2rad(r.pa)
    y, x = (np.indices((n * 6, n * 6)) - (n * 6 - 1) / 2) * pix / 6
    rad = np.hypot(x, y)
    ell = (
        np.hypot(-x * np.sin(a) + y * np.cos(a), (x * np.cos(a) + y * np.sin(a)) / r.ba)
        / re
    )
    masks = {"total": rad <= np.clip(2 * re, 12, 21)}
    if re >= 8:
        masks.update(inner=(ell >= 0.3) & (ell < 0.6), outer=(ell >= 1.2) & (ell < 1.5))
    masks = {k: v.reshape(n, 6, n, 6).mean((1, 3)) for k, v in masks.items()}
    res = {}
    for band, im in zip(bands[layer], data.astype(float)):
        ok = (
            np.isfinite(im).all()
            and np.std(im) > 0
            and np.any(im[masks["total"] > 0] != 0)
        )
        res[band + "_coverage"] = ok
        if not ok:
            continue
        for side, mask in masks.items():
            if side != "total" and band == "w4":
                continue
            target = ring_psf if side != "total" else 12
            sm = gaussian_filter(
                im, np.sqrt(target**2 - width[band] ** 2) / (2.355 * pix)
            )
            key = band + "_" + side
            res[key], res[key + "_sn"] = aperture(sm, mask, pix)
    return res


def main():
    d = (
        pd.read_parquet(run / "sfh_truth/imaging.parquet")
        .query("all_fixed_flip")
        .sort_values("mangaid")
        .reset_index(drop=True)
    )
    drp = fits.getdata(root / "data/raw/drpall-v3_1_1.fits", 1)
    idx = pd.Index(drp["plateifu"].astype(str)).get_indexer(d.plateifu)
    assert (
        (idx >= 0).all()
        and np.array_equal(drp["mangaid"][idx].astype(str), d.mangaid)
        and d.mangaid.nunique() == len(d) == 356
    )
    base = d[
        [
            "mangaid",
            "plateifu",
            "block",
            "ra_deg",
            "dec_deg",
            "z",
            "ba",
            "pa",
            "effective_radius_arcsec",
            "sf",
            "primary",
            "mass",
            "balmer",
            "ha_ew_inner",
            "ha_ew_outer",
            "ha_ew_delta",
            "dn4000_delta",
            "raw_gr",
            "miles_equal",
            "mastar_equal",
            "ebv_inner",
            "ebv_outer",
        ]
    ].copy()
    for b, j in [("fuv", 0), ("nuv", 1), ("r", 4)]:
        flux = drp["nsa_elpetro_flux"][idx, j].astype(float)
        iv = drp["nsa_elpetro_flux_ivar"][idx, j].astype(float)
        base["nsa_" + b] = flux
        base["nsa_" + b + "_iv"] = iv
        base["nsa_" + b + "_sn"] = flux * np.sqrt(np.where(iv > 0, iv, np.nan))
        base["mw_" + b] = drp["nsa_extinction"][idx, j].astype(float)
    rows = []
    hashes = pd.read_csv(out / "downloads.csv").set_index(["plateifu", "layer"])
    for r in d.itertuples():
        row = {}
        for layer in bands:
            p = out / "images" / f"{r.plateifu}_{layer}.fits"
            if p.exists():
                if (r.plateifu, layer) in hashes.index:
                    assert (
                        hashlib.sha256(p.read_bytes()).hexdigest()
                        == hashes.loc[(r.plateifu, layer), "sha256"]
                    )
                row.update(measure(r, layer, p))
        rows.append(row)
    tab = pd.concat([base, pd.DataFrame(rows)], axis=1)
    tab.to_csv(out / "photometry.csv", index=False)
    for k in tab:
        if k.endswith("_sn"):
            print(k, tab[k].count(), (tab[k] >= 3).sum())


if __name__ == "__main__":
    main()
