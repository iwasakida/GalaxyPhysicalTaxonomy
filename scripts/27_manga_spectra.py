"""Get DESI-DR1 spectra for previously unseen galaxies. Uses the BGS preparation environment."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import requests
from sparcl.client import SparclClient

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent / "GalaxySpectra-VAE/scripts"))
from prepare_desi_bgs_20k import DR, prepare_spectrum, retrieve_sparcl

out = root / "runs/scale-v1/manga_expanded"
local = threading.local()


def fetch(rows):
    if not hasattr(local, "client"):
        local.client = SparclClient(
            announcement=False, connect_timeout=20, read_timeout=120
        )
        local.http = requests.Session()
    client = local.client
    lookup = {row["targetid"]: row for row in rows}
    found = client.find(
        ["sparcl_id", "targetid"],
        constraints={"data_release": DR, "targetid": list(lookup)},
        limit=500,
    )
    if len(found.records) == 500:
        raise ValueError("Truncated SPARCL match")
    records = retrieve_sparcl(client, local.http, found.ids) if found.ids else []
    for rec in records:
        row = lookup[rec["targetid"]]
        if (
            rec.get("survey") != row["desi_survey"]
            or rec.get("program") != row["program"]
            or rec.get("healpix") != row["healpix"]
            or rec.get("redshift") is None
            or abs(rec["redshift"] - row["z"]) > 1e-7
        ):
            continue
        if row["desi_survey"] == "main" and row["program"] == "bright":
            flux, ivar, valid, _, scale, ok, snr, sid = prepare_spectrum(
                SimpleNamespace(**rec), row
            )
        else:
            flux, ivar, valid, scale, ok, snr, sid = other_program(rec, row["z"])
        path = out / "spectra" / f"{row['targetid']}.npz"
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(
                stream,
                targetid=row["targetid"],
                flux=flux.astype("f4"),
                ivar=ivar.astype("f4"),
                valid=valid,
                continuum_snr=snr,
                scale=scale,
                normalized=ok,
                sparcl_id=sid,
            )
        path.with_suffix(".tmp").replace(path)


def other_program(rec, z):
    from prepare_desi_bgs_20k import WAVE, WINDOW_BINS, resample

    wave, f, w, mask = (
        np.asarray(rec[k]) for k in ("wavelength", "flux", "ivar", "mask")
    )
    good = (mask == 0) & np.isfinite(f) & np.isfinite(w) & (w > 0)
    flux, ivar = resample(
        wave, np.where(good, f, 0), np.where(good, w, 0), z, grid=WAVE
    )
    valid = ivar > 0
    band = WINDOW_BINS["continuum"]
    use = valid & band
    scale = np.median(flux[use]) if use.any() else np.nan
    snr = np.median(flux[use] * np.sqrt(ivar[use])) if use.any() else np.nan
    ok = np.isfinite(scale) and scale > 0 and use.sum() >= 0.9 * band.sum()
    if ok:
        flux /= scale
        ivar *= scale**2
    return flux, ivar, valid, scale, ok, snr, str(rec["sparcl_id"])


if __name__ == "__main__":
    (out / "spectra").mkdir(exist_ok=True)
    data = pq.read_table(out / "plan.parquet").to_pylist()
    for batch in [80, 20, 5]:
        todo = {
            x["targetid"]: x
            for x in data
            if x["split"] == "external"
            and not (out / "spectra" / f"{x['targetid']}.npz").exists()
        }
        rows = list(todo.values())
        print(len(rows), "pending", flush=True)
        with ThreadPoolExecutor(3) as pool:
            futures = [
                pool.submit(fetch, rows[i : i + batch])
                for i in range(0, len(rows), batch)
            ]
            for i, future in enumerate(futures):
                try:
                    future.result()
                except (requests.RequestException, ValueError, OSError) as error:
                    print(type(error).__name__, str(error)[:240], flush=True)
                print(i + 1, len(futures), flush=True)
