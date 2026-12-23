from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.visualization import make_lupton_rgb
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import gaussian_filter

from common import digest


def read_image(path, row, cfg):
    with fits.open(path, memmap=False) as hdus:
        hdus.verify("exception")
        header = hdus[0].header.copy()
        image = np.asarray(hdus[0].data, dtype=np.float32)
    size = cfg["size"]
    if image.shape != (len(cfg["bands"]), size, size):
        raise ValueError(f"FITS shape {image.shape}")
    bands = "".join(str(header[f"BAND{k}"]).lower() for k in range(image.shape[0]))
    if bands != cfg["bands"]:
        raise ValueError(f"Unexpected bands {bands}")
    if header.get("VERSION", "").upper() != cfg["layer"].removeprefix("ls-").upper():
        raise ValueError("Unexpected survey release")
    wcs = WCS(header, naxis=2).celestial
    scales = proj_plane_pixel_scales(wcs) * 3600
    if not np.allclose(scales, cfg["pixscale"], rtol=1e-3):
        raise ValueError(f"Unexpected pixel scales {scales}")
    cx, cy = map(float, wcs.world_to_pixel_values(row.ra_deg, row.dec_deg))
    offset = np.hypot(cx - (size - 1) / 2, cy - (size - 1) / 2)
    if not np.isfinite(offset) or offset > cfg["max_center_offset_px"]:
        raise ValueError(f"WCS center offset {offset:g} px")
    valid = np.isfinite(image) & (image != 0)
    fraction = 1 - valid.mean(axis=(1, 2))
    if np.any(fraction > cfg["max_bad_fraction"]):
        raise ValueError(f"Missing/zero pixel fractions {fraction}")
    r = np.hypot(*np.indices((size, size)) - np.array([cy, cx])[:, None, None])
    smoothed = gaussian_filter(np.where(valid[1], image[1], 0), 1.2)
    yp, xp = np.unravel_index(np.argmax(np.where(r <= 12, smoothed, -np.inf)), r.shape)
    peak_offset = np.hypot(xp - cx, yp - cy)
    quality = {
        "fits_path": str(Path(path).resolve()), "sha256": digest(path), "bytes": path.stat().st_size,
        "release": header["VERSION"], "bands": bands, "shape": "x".join(map(str, image.shape)),
        "pixel_scale_x": float(scales[0]), "pixel_scale_y": float(scales[1]),
        "cx": cx, "cy": cy, "wcs_offset_px": offset, "r_peak_offset_px": peak_offset,
        "center_review": bool(peak_offset > 4), "wcs_header": wcs.to_header_string(),
        **{f"bad_{b}": f for b, f in zip(bands, fraction)},
    }
    return image, valid, quality


def radii(shape, cx, cy):
    y, x = np.indices(shape)
    return np.hypot(x - cx, y - cy)


def subtract_sky(image, valid, radius, sky_annulus):
    lo, hi = sky_annulus
    sky = (radius >= lo) & (radius < hi)
    bg = np.array([np.median(x[good & sky]) for x, good in zip(image, valid)])
    corrected = np.where(valid, image - bg[:, None, None], 0)
    return corrected.astype(np.float32), bg


def rgb(image):
    z, r, g = image[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return make_lupton_rgb(z * 0.65, r, g * 1.4, Q=8, stretch=0.13)


def montage(rows, cfg, path, cols=8):
    fig, axes = plt.subplots((len(rows) + cols - 1) // cols, cols, squeeze=False,
                             figsize=(cols * 1.8, ((len(rows) + cols - 1) // cols) * 1.85))
    for ax in axes.flat:
        ax.set_axis_off()
    for row, ax in zip(rows.itertuples(index=False), axes.flat):
        label = f"{row.targetid}\nz={row.z:.3f}"
        if row.status == "ok":
            image, valid, quality = read_image(Path(row.fits_path), row, cfg["image"])
            rr = radii(image.shape[-2:], quality["cx"], quality["cy"])
            linear, _ = subtract_sky(image, valid, rr, cfg["features"]["sky_annulus_px"])
            ax.imshow(rgb(linear), origin="lower")
            ax.plot(quality["cx"], quality["cy"], "+", color="cyan", ms=7, mew=0.7)
            label += " *" if quality["center_review"] else ""
        else:
            label += " FAILED"
        ax.set_title(label, fontsize=7)
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)
