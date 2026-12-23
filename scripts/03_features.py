"""Extract aperture photometry, rotation asymmetry and train-only pixel PCA."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from sklearn.decomposition import PCA

from common import atomic_parquet, context, record
from imaging import radii, read_image, subtract_sky


def photometry(linear, valid, cx, cy, settings):
    radius = radii(linear.shape[-2:], cx, cy)
    y, x = np.indices(radius.shape)
    flipped = [2 * cy - y, 2 * cx - x]
    annuli = settings["aperture_px"]
    prev = np.r_[0, annuli[:-1]]
    result = {}
    for band, flux, mask in zip("grz", linear, valid):
        sums = []
        for lo, hi in zip(prev, annuli):
            region = (radius >= lo) & (radius < hi)
            use = region & mask
            total = float(flux[use].sum()) if use.sum() >= 0.9 * region.sum() else np.nan
            result[f"ann_{band}_{hi}"] = total
            sums.append(total)
        aperture = np.cumsum(sums)
        total = aperture[-1]
        result[f"c_{band}"] = aperture[1] / total if total > 0 else np.nan
        result[f"flux_{band}"] = total
        turned = map_coordinates(flux, flipped, order=1, mode="constant", cval=0)
        match = mask & (map_coordinates(mask.astype(float), flipped, order=1, mode="constant") > 0.999)
        inside = match & (radius < annuli[-1])
        denom = np.abs(flux[inside]).sum()
        result[f"asym_{band}"] = np.abs((flux - turned)[inside]).sum() / (2 * denom) if denom > 0 else np.nan
    for lo, hi in zip("gr", "rz"):
        for r in annuli:
            a, b = result[f"ann_{lo}_{r}"], result[f"ann_{hi}_{r}"]
            result[f"color_{lo}{hi}_{r}"] = -2.5 * np.log10(a / b) if min(a, b) > 0 else np.nan
    rflux = result["flux_r"]
    result["aperture_r_mag"] = 22.5 - 2.5 * np.log10(rflux) if rflux > 0 else np.nan
    rimage = linear[1]
    rr = radius[valid[1] & (radius < annuli[-1])]
    w = np.clip(rimage[valid[1] & (radius < annuli[-1])], 0, None)
    order = np.argsort(rr)
    result["r50_px"] = np.interp(w.sum() / 2, np.cumsum(w[order]), rr[order]) if w.sum() > 0 else np.nan
    positive = valid[1] & (radius < annuli[2])
    xy = np.column_stack([x[positive] - cx, y[positive] - cy])
    weight = np.clip(rimage[positive], 0, None)
    result["axis_ratio"] = result["position_angle_rad"] = np.nan
    if weight.sum() > 0:
        eigen, vectors = np.linalg.eigh((xy.T * weight) @ xy / weight.sum())
        if eigen[-1] > 0:
            result["axis_ratio"] = float(np.sqrt(max(0, eigen[0]) / eigen[1]))
            result["position_angle_rad"] = float(np.arctan2(vectors[1, 1], vectors[0, 1]))
    return result


def block_pool(images, valid, block):
    n, c, h, w = images.shape
    shape = (n, c, h // block, block, w // block, block)
    count = valid.reshape(shape).sum(axis=(3, 5))
    flux = np.where(valid, images, 0).reshape(shape).sum(axis=(3, 5))
    return flux / np.maximum(count, 1), count > 0


def fitted_asinh(linear, valid):
    return np.array([max(1e-6, np.quantile(np.abs(im[ok]), 0.75))
                     for im, ok in zip(linear.transpose(1, 0, 2, 3), valid.transpose(1, 0, 2, 3))])


def main():
    _, cfg, run, _ = context()
    manifest = pd.read_parquet(run / "manifest.parquet")
    catalog = pd.read_parquet(run / "cutouts.parquet")
    data = manifest.merge(catalog.loc[catalog.status.eq("ok")], on=["targetid", "split"], validate="one_to_one")
    records, images, masks = [], [], []
    settings = cfg["features"]
    for row in data.itertuples(index=False):
        image, valid, quality = read_image(Path(row.fits_path), row, cfg["image"])
        if quality["sha256"] != row.sha256:
            raise ValueError(f"FITS digest changed for {row.targetid}")
        radius = radii(image.shape[-2:], row.cx, row.cy)
        linear, sky = subtract_sky(image, valid, radius, settings["sky_annulus_px"])
        records.append(photometry(linear, valid, row.cx, row.cy, settings)
                       | {f"sky_{b}": sky[i] for i, b in enumerate("grz")})
        images.append(linear)
        masks.append(valid)
    images, masks = np.stack(images), np.stack(masks)
    train = data.split.eq("train").to_numpy()
    if train.sum() <= settings["pca_components"] or train.all():
        raise ValueError("Acquire usable train and validation cutouts before extracting features")
    scale = fitted_asinh(images[train], masks[train])
    transformed = np.arcsinh(images / scale[None, :, None, None]).astype(np.float32)
    small, small_mask = block_pool(transformed, masks, 8)
    pixels = small.reshape(len(small), -1)
    pca = PCA(n_components=settings["pca_components"], random_state=cfg["seed"]).fit(pixels[train])
    pixel_features = pd.DataFrame(pca.transform(pixels), columns=[f"img_pc{i+1}" for i in range(pca.n_components_)])
    features = pd.concat([data.reset_index(drop=True), pd.DataFrame(records), pixel_features], axis=1)
    atomic_parquet(features.drop(columns="wcs_header"), run / "features.parquet")
    np.savez_compressed(run / "image_arrays.npz", targetid=features.targetid.to_numpy(),
                        linear=images, mask=masks, scale=scale, downsampled=small.astype(np.float32),
                        downsampled_mask=small_mask, cx=features.cx, cy=features.cy)
    joblib.dump(pca, run / "image_pca.joblib")
    record(run / "features_definition.json", {
        "aperture_px": settings["aperture_px"], "sky_annulus_px": settings["sky_annulus_px"],
        "asinh_divisor_grz": scale.tolist(), "asymmetry": "paired valid pixels, half-normalized absolute difference",
        "aperture_r_mag": "r nanomaggies, sky-subtracted circular 32px flux; zeropoint 22.5",
        "r50_px": "positive r light in outermost fixed aperture",
        "position_angle": "eigenvector of positive r flux moments within third aperture",
        "mask": "finite/nonzero FITS coverage; no survey maskbits in this pilot",
        "pixel_pca": "8x8 valid-pixel block means of asinh images; train-only PCA",
        "pca_explained_fraction": pca.explained_variance_ratio_.tolist(),
        "counts": {str(k): int(v) for k, v in features.split.value_counts().items()},
    })
    print(features.groupby("split").size())


if __name__ == "__main__":
    main()
