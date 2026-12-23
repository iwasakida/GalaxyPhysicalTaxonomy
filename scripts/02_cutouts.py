"""Fetch and verify Legacy Surveys FITS for a fixed manifest."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from threading import Lock
import time
from urllib.parse import urlencode
import warnings

from astropy.utils.exceptions import AstropyWarning
import numpy as np
import pandas as pd
import requests

from common import atomic_parquet, context
from imaging import montage, read_image

REQUEST_GATE = Lock()


def pace_request():
    with REQUEST_GATE:
        time.sleep(0.40)


def download(row, cfg, directory, previous):
    params = dict(ra=f"{row.ra_deg:.9f}", dec=f"{row.dec_deg:.9f}",
                  **{k: cfg[k] for k in ("size", "pixscale", "layer", "bands")})
    url = f'{cfg["url"]}?{urlencode(params)}'
    path = directory / f"{row.targetid}.fits"
    meta = dict(targetid=row.targetid, url=url, split=row.split)
    error = ""
    if path.exists():
        try:
            _, _, quality = read_image(path, row, cfg)
            if previous and previous.get("status") == "ok" and previous.get("sha256") != quality["sha256"]:
                raise ValueError("Cache digest changed")
            return (meta | quality | {"status": "ok", "source": "cache", "requested_at": previous.get("requested_at"),
                                     "attempts": 0, "retries": previous.get("retries", 0), "error": ""})
        except (OSError, KeyError, ValueError) as exc:
            error = f"cache invalid: {exc}"
    for attempt in range(1, cfg["attempts"] + 1):
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            pace_request()
            with requests.get(url, timeout=(10, cfg["timeout"]), stream=True,
                              headers={"User-Agent": "GalaxyPhysicalTaxonomy/0.1 scientific pilot"}) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=directory, suffix=".part") as tmp:
                    size = 0
                    for chunk in response.iter_content(65536):
                        size += len(chunk)
                        if size > 8 * cfg["size"] ** 2 * len(cfg["bands"]) + 32768:
                            raise ValueError("Unexpected large cutout")
                        tmp.write(chunk)
                    tmp.flush()
                    tmp.seek(0)
                    if tmp.read(9) != b"SIMPLE  =":
                        raise ValueError("Response is not FITS")
                    with warnings.catch_warnings():
                        warnings.filterwarnings("error", category=AstropyWarning)
                        _, _, quality = read_image(Path(tmp.name), row, cfg)
                    install = path.with_suffix(".pending")
                    tmp.seek(0)
                    install.write_bytes(tmp.read())
                    install.replace(path)
            quality["fits_path"] = str(path.resolve())
            return meta | quality | dict(status="ok", source="network", requested_at=timestamp,
                                         attempts=attempt, retries=attempt - 1, error="")
        except (requests.RequestException, OSError, ValueError, KeyError, AstropyWarning) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, requests.HTTPError) and exc.response.status_code in (400, 404):
                break
            if attempt < cfg["attempts"]:
                retry_after = exc.response.headers.get("Retry-After", "") if isinstance(exc, requests.HTTPError) else ""
                delay = min(60, int(retry_after)) if retry_after.isdecimal() else 4 * attempt
                time.sleep(delay)
    return meta | dict(status="failed", source="network", requested_at=timestamp,
                       attempts=attempt, retries=attempt - 1, error=error)


def options(parser):
    parser.add_argument("--preview", type=int, choices=(1, 32))


def main():
    args, cfg, run, raw = context(options)
    sample = pd.read_parquet(run / "manifest.parquet")
    cache = raw / cfg["image"]["layer"] / f'{cfg["image"]["size"]}-{cfg["image"]["pixscale"]}-{cfg["image"]["bands"]}'
    cache.mkdir(parents=True, exist_ok=True)
    path = run / "cutouts.parquet"
    prior = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    lookup = prior.set_index("targetid").to_dict("index") if len(prior) else {}
    chosen = sample.loc[sample.split.eq("train")].head(args.preview) if args.preview else sample
    with ThreadPoolExecutor(max_workers=cfg["image"]["workers"]) as pool:
        calls = [pool.submit(download, row, cfg["image"], cache, lookup.get(row.targetid, {}))
                 for row in chosen.itertuples(index=False)]
        for i, (row, call) in enumerate(zip(chosen.itertuples(index=False), calls), start=1):
            result = call.result()
            lookup[row.targetid] = result
            print(f"{i}/{len(chosen)} {row.targetid} {result['status']} {result['source']} {result['error']}", flush=True)
            atomic_parquet(pd.DataFrame([v | {"targetid": k} for k, v in lookup.items()]), path)
    merged = chosen.merge(pd.read_parquet(path), on=["targetid", "split"], validate="one_to_one")
    if args.preview:
        name = f"preview_{args.preview}.png" if args.preview == 1 else "montage.png"
        montage(merged, cfg, run / name, cols=1 if args.preview == 1 else 8)
    else:
        montage(merged.loc[merged.split.eq("validation")], cfg, run / "montage_validation.png")
    cols = ["targetid", "split", "z_band", "bgs_class", "healpix", "group_app_mag_r",
            "status", "error", "wcs_offset_px", "r_peak_offset_px", "center_review", "bad_g", "bad_r", "bad_z"]
    merged.reindex(columns=cols).to_csv(run / f"quality{'_preview' if args.preview else ''}.csv", index=False)
    merged["magnitude_bin"] = pd.cut(merged.group_app_mag_r, [-np.inf, 18, 19, 20, np.inf]).astype(str)
    summaries = []
    for key in ["z_band", "bgs_class", "healpix", "magnitude_bin"]:
        summary = merged.groupby(["split", key, "status"], observed=True).size().rename("n").reset_index()
        summaries.append(summary.rename(columns={key: "value"}).assign(stratum=key))
    pd.concat(summaries).to_csv(run / f"coverage{'_preview' if args.preview else ''}.csv", index=False)
    print(merged.groupby(["split", "status"]).size().to_string())
    if not merged.status.eq("ok").any():
        raise SystemExit("No usable images")


if __name__ == "__main__":
    main()
