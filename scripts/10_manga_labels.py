"""Acquire DR17 MaNGA MAPS and reproduce the four-annulus DAP label measurements."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from common import ROOT, atomic_parquet, context, digest, record

DAP = "HYB10-MILESHC-MASTARSSP"
BASE = "https://dr17.sdss.org/sas/dr17/manga/spectro/analysis/v3_1_1/3.1.0"
PROFILE_SOURCE = ROOT.parent / "MaNGA_RadialManifold" / "pilot.py"
SPEC = spec_from_file_location("reference_manga_profile", PROFILE_SOURCE)
PROFILE = module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


def candidates(matches, drpall):
    with fits.open(drpall, memmap=True) as h:
        table = h["MANGA"].data
        drp = pd.DataFrame({"mangaid": np.char.strip(table["mangaid"]),
                            "plateifu": np.char.strip(table["plateifu"]),
                            "drp3qual": table["drp3qual"].astype(int)})
    use = matches.loc[matches.survey.eq("MaNGA") & matches.match_status.eq("unique") &
                      matches.split.ne("test"), ["external_id", "targetid", "split", "healpix", "sep_arcsec", "delta_z"]]
    available = use.merge(drp, left_on="external_id", right_on="mangaid", validate="one_to_many")
    available = available.drop_duplicates(["targetid", "plateifu"]).sort_values(["drp3qual", "targetid", "plateifu"])
    return available


def acquire(path, url):
    if path.exists():
        return "cache"
    part = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(12, 35), stream=True) as response:
                response.raise_for_status()
                with part.open("wb") as file:
                    for chunk in response.iter_content(128 * 1024):
                        file.write(chunk)
            with fits.open(part, memmap=False, lazy_load_hdus=False) as h:
                if h[0].header.get("DAPTYPE") != DAP:
                    raise ValueError("Unexpected MaNGA MAPS file")
            part.replace(path)
            return "network"
        except (requests.RequestException, ValueError, OSError) as exc:
            part.unlink(missing_ok=True)
            if attempt == 2 or (isinstance(exc, requests.HTTPError) and exc.response.status_code == 404):
                raise
            time.sleep(3 * (attempt + 1))


def measurement(row, cache, local):
    plate, ifu = row.plateifu.split("-")
    name = f"manga-{row.plateifu}-MAPS-{DAP}.fits.gz"
    url = f"{BASE}/{DAP}/{plate}/{ifu}/{name}"
    path = local.get(name, cache / name)
    result = {"targetid": int(row.targetid), "mangaid": row.mangaid, "plateifu": row.plateifu,
              "vae_split": row.split, "healpix": int(row.healpix), "sep_arcsec": row.sep_arcsec,
              "delta_z": row.delta_z, "url": url}
    try:
        source = acquire(path, url)
        with fits.open(path, memmap=False) as h:
            hdr = h[0].header
            if hdr["MANGAID"] != row.mangaid or hdr["PLATEIFU"] != row.plateifu:
                raise ValueError("MAPS identity disagree")
            if "REFF" not in hdr or hdr["REFF"] <= 0:
                return result | {"status": "invalid_geometry", "source": source,
                                   "error": "No positive effective radius", "dapqual": hdr["DAPQUAL"],
                                   "drp3qual": hdr["DRP3QUAL"], "map_sha256": digest(path),
                                   "map_path": str(path), "bytes": path.stat().st_size}
            rr = h["SPX_ELLCOO"].data[PROFILE.channel(h["SPX_ELLCOO"], "R/Re")]
            values = {}
            for label, ext, line, bin_label in PROFILE.LINES:
                k = PROFILE.channel(h[ext], line)
                levels, counts = PROFILE.profile(h[ext].data[k], h[f"{ext}_IVAR"].data[k],
                                                 h[f"{ext}_MASK"].data[k], rr,
                                                 h["BINID"].data[PROFILE.channel(h["BINID"], bin_label)])
                for j, (value, count) in enumerate(zip(levels, counts)):
                    values[f"{label}_ring{j}"] = float(value)
                    values[f"{label}_bins_ring{j}"] = int(count)
            status = "ok" if hdr["DAPQUAL"] == hdr["DRP3QUAL"] == 0 else "quality_flags"
            if status == "ok" and min(values[f"dn4000_bins_ring{j}"] for j in (0, 3)) < 5:
                status = "too_few_valid_bins"
            if status == "ok" and not np.isfinite(values["dn4000_ring0"] + values["dn4000_ring3"]):
                status = "invalid_dn4000"
            psf = max(hdr[n] for n in ("GFWHM", "RFWHM", "IFWHM"))
            return result | values | {"status": status, "source": source, "error": "",
                                       "dapqual": hdr["DAPQUAL"], "drp3qual": hdr["DRP3QUAL"],
                                       "effective_radius_arcsec": hdr["REFF"], "psf_arcsec": psf,
                                       "resolved_re_gt_psf": bool(hdr["REFF"] > psf),
                                       "dn4000_outer_minus_inner": values["dn4000_ring3"] - values["dn4000_ring0"],
                                       "map_sha256": digest(path), "map_path": str(path),
                                       "bytes": path.stat().st_size}
    except (requests.RequestException, ValueError, OSError, KeyError) as exc:
        return result | {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def options(p):
    p.add_argument("--retry-failed", action="store_true")


def main():
    args, cfg, run, raw = context(options)
    cache = raw / "manga-dr17-maps"
    cache.mkdir(exist_ok=True)
    local = {p.name: p for path in ("MaNGA_GasStellarMetallicity/raw/pilot_maps",
                                    "MaNGA_ChemicalEvolution/maps_mask_pilot/raw")
             for p in (ROOT.parent / path).glob("*MAPS*.fits.gz")}
    matches = pd.read_parquet(run / "external_matches.parquet")
    plan = candidates(matches, raw / "drpall-v3_1_1.fits")
    atomic_parquet(plan, run / "manga_maps_plan.parquet")
    progress = run / "manga_maps_audit.parquet"
    prior = pd.read_parquet(progress) if progress.exists() else pd.DataFrame(columns=["plateifu", "status"])
    if len(prior):
        # PLATEIFU is the source identity. Reattach exact int64 IDs before
        # resuming caches created by older pandas concat behavior.
        prior = prior.drop(columns=["targetid", "healpix"]).merge(
            plan[["plateifu", "targetid", "healpix"]], on="plateifu", how="left", validate="one_to_one")
        if prior.targetid.isna().any() or prior.targetid.dtype != np.int64:
            raise ValueError("MaNGA cached observations do not match the exact TARGETID registry")
    pending = plan.loc[~plan.plateifu.isin(prior.plateifu if not args.retry_failed else
                                          prior.loc[prior.status.ne("failed"), "plateifu"])]
    with ThreadPoolExecutor(max_workers=cfg["scale"]["manga_workers"]) as pool:
        for n in range(0, len(pending), 12):
            jobs = [pool.submit(measurement, row, cache, local)
                    for row in pending.iloc[n:n + 12].itertuples(index=False)]
            rows = pd.DataFrame([job.result() for job in jobs])
            prior = (pd.concat([prior, rows], ignore_index=True).drop_duplicates("plateifu", keep="last")
                     if len(prior) else rows)
            if prior.targetid.dtype != np.int64:
                raise ValueError("MaNGA TARGETID lost its int64 representation")
            atomic_parquet(prior, progress)
            print(f"{len(prior)}/{len(plan)}", prior.status.value_counts().to_dict(), flush=True)
    atomic_parquet(prior, progress)
    valid = prior.loc[prior.status.eq("ok")].copy()
    if len(valid):
        valid["psf_over_re"] = valid.psf_arcsec / valid.effective_radius_arcsec
        valid["minimum_dn4000_bins"] = valid[["dn4000_bins_ring0", "dn4000_bins_ring3"]].min(axis=1)
        valid = valid.sort_values(["resolved_re_gt_psf", "minimum_dn4000_bins", "psf_over_re"],
                                  ascending=[False, False, True]).drop_duplicates("targetid")
    atomic_parquet(valid, run / "manga_radial_labels.parquet")
    record(run / "manga_label_summary.json", {
        "externally_reserved_ids": int(plan.targetid.nunique()), "planned_observations": len(plan),
        "observation_status": {str(k): int(v) for k, v in prior.status.value_counts().items()},
        "usable_unique_labels": len(valid), "resolved_re_gt_psf": int(valid.resolved_re_gt_psf.sum()) if len(valid) else 0,
        "vae_split": {str(k): int(v) for k, v in valid.vae_split.value_counts().items()},
        "profile_source_sha256": digest(PROFILE_SOURCE), "ring_edges_re": PROFILE.EDGES.tolist(),
        "main_label": "Dn4000 at 1.2–1.5 Re minus at 0.3–0.6 Re, at least 5 independent valid DAP bins per annulus",
    })


if __name__ == "__main__":
    main()
