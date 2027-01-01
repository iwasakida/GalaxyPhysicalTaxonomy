"""Measure elliptical annular colours in Legacy Surveys DR9 independently of FIREFLY."""

import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.ndimage import gaussian_filter

root = Path(__file__).resolve().parents[1]
run = root / "runs/scale-v1"
src = run / "sfh_disagreement"
out = run / "sfh_truth"
lib = out / "lib"
prev = import_module("30_axis_rotation")


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def data():
    s = pd.read_parquet(run / "manga_expanded/sample.parquet")
    d = pd.read_parquet(src / "diagnosis.parquet")
    cols = [
        "mangaid",
        "plateifu",
        "effective_radius_arcsec",
        "psf_arcsec",
        "fits_path",
        "sha256",
        "pixel_scale_x",
        "ra_deg",
        "dec_deg",
        "cx",
        "cy",
    ]
    v = d.merge(s[cols], on=["mangaid", "plateifu"], validate="one_to_one")
    assert len(v) == 1930 and v.all_fixed_flip.sum() == 356
    with fits.open(root / "data/raw/drpall-v3_1_1.fits") as f:
        g = f["MANGA"].data
        tab = pd.DataFrame(
            {
                "plateifu": np.char.strip(g["plateifu"]),
                "pa": g["nsa_elpetro_phi"].astype(float),
                "axis": g["nsa_elpetro_ba"].astype(float),
                "re": g["nsa_elpetro_th50_r"].astype(float),
            }
        )
    v = v.merge(tab, on="plateifu", validate="one_to_one")
    assert len(v) == 1930 and v.pa.between(0, 360).all()
    np.testing.assert_allclose(v.ba, v.axis)
    coord = SkyCoord(v.ra_deg.to_numpy(), v.dec_deg.to_numpy(), unit="deg")
    v["north"] = (v.dec_deg >= 32.375) & (coord.galactic.b.deg > 0)
    return v


def colour(flux):
    return -2.5 * np.log10(flux[..., 0:2] / flux[..., 1:3])


def radius(row, shape):
    y, x = np.indices(shape)
    a = np.deg2rad(row.pa)
    e = (row.cx - x) * row.pixel_scale_x
    n = (y - row.cy) * row.pixel_scale_x
    return (
        np.hypot(
            e * np.sin(a) + n * np.cos(a), (e * np.cos(a) - n * np.sin(a)) / row.ba
        )
        / row.effective_radius_arcsec
    )


def measure(row):
    assert digest(row.fits_path) == row.sha256
    image, h = fits.getdata(row.fits_path, header=True)
    assert (
        h["BANDS"] == "grz"
        and h["CD1_1"] < 0 < h["CD2_2"]
        and image.shape == (3, 128, 128)
    )
    r = radius(row, image.shape[1:])
    geom = [(r >= a) & (r < b) for a, b in [(0.3, 0.6), (1.2, 1.5)]]
    ok = np.isfinite(image).all(axis=0)
    masks = [s & ok for s in geom]
    result = {
        "mangaid": row.mangaid,
        "full": 1.5 * row.effective_radius_arcsec <= 63.5 * row.pixel_scale_x,
        "pixels": min(m.sum() for m in masks),
        "finite": all(m.sum() == s.sum() for m, s in zip(masks, geom, strict=True)),
    }
    for method, img, fn in [
        ("raw", image, np.mean),
        ("median", image, np.median),
        ("smooth", gaussian_filter(np.nan_to_num(image), sigma=(0, 2.5, 2.5)), np.mean),
    ]:
        f = np.array([fn(img[:, m], axis=1) for m in masks])
        if method == "raw":
            for i, reg in enumerate(["inner", "outer"]):
                for j, band in enumerate("grz"):
                    result[f"{reg}_{band}"] = f[i, j]
        delta = colour(f)[1] - colour(f)[0] if np.all(f > 0) else [np.nan, np.nan]
        result[method + "_gr"], result[method + "_rz"] = delta
    return result


def main():
    d = data()
    print((d.effective_radius_arcsec / d.re).describe())
    t = pd.DataFrame([measure(r) for r in d.itertuples()])
    v = d.merge(t, on="mangaid", validate="one_to_one")
    v["valid"] = v.finite & v.raw_gr.notna() & v.raw_rz.notna() & v.pixels.ge(5)
    v["primary"] = v.valid & v.full & v.effective_radius_arcsec.gt(v.psf_arcsec)
    print(v.groupby("all_fixed_flip")[["valid", "primary", "full"]].sum())
    v.to_parquet(out / "imaging.parquet", index=False)
    v[
        [
            "mangaid",
            "plateifu",
            "sha256",
            "primary",
            "valid",
            "pixels",
            "north",
            "raw_gr",
            "raw_rz",
            "median_gr",
            "median_rz",
            "smooth_gr",
            "smooth_rz",
        ]
    ].to_csv(out / "photometry.csv", index=False)
    paths = [
        *lib.glob("*"),
        root / "data/raw/drpall-v3_1_1.fits",
        src / "diagnosis.parquet",
        src / "diagnostics.npz",
        run / "sfh_models/paired.npz",
        run / "manga_expanded/sample.parquet",
    ]
    (out / "sources.json").write_text(
        json.dumps({p.name: digest(p) for p in paths}, indent=2)
    )


if __name__ == "__main__":
    main()
