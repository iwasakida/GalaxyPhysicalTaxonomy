"""Acquire a reproducible DR9 queue and write independently reusable feature shards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from importlib import import_module
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from common import atomic_parquet, context, record
from imaging import radii, read_image, subtract_sky

cutouts = import_module("02_cutouts")
features = import_module("03_features")


def extract(row, cfg, cache, previous):
    result = cutouts.download(row, cfg["image"], cache, previous)
    if result["status"] != "ok":
        return result
    try:
        image, valid, _ = read_image(Path(result["fits_path"]), row, cfg["image"])
        cx, cy = result["cx"], result["cy"]
        radius = radii(image.shape[-2:], cx, cy)
        linear, sky = subtract_sky(image, valid, radius, cfg["features"]["sky_annulus_px"])
        values = features.photometry(linear, valid, cx, cy, cfg["features"])
        # A fixed monotonic stretch keeps sky-subtracted fluxes comparable across
        # stages. The linear full-resolution FITS is retained for reprocessing.
        transformed = np.arcsinh(linear / np.float32(0.04))
        CNN, mask = features.block_pool(transformed[None], valid[None], 4)
        return result | values | {f"sky_{b}": sky[i] for i, b in enumerate("grz")} | {
            "cnn32": CNN.astype("<f2").tobytes(), "cnn32_mask": np.packbits(mask).tobytes(),
        }
    except (ValueError, OSError, KeyError) as exc:
        return result | {"status": "features_failed", "error": str(exc)}


def options(p):
    p.add_argument("--train-limit", type=int)
    p.add_argument("--include-remaining-validation", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--reuse-pilot", action="store_true")


def queue(frame, nval, ntrain, remaining):
    val = frame.loc[frame.split.eq("validation")].sort_values("sample_order")
    train = frame.loc[frame.split.eq("train")].sort_values("sample_order").head(ntrain)
    # Fix validation before growing training. Process as ordered bounded batches.
    return pd.concat([val.head(nval), train, val.iloc[nval:] if remaining else val.iloc[:0]], ignore_index=True)


def status_index(shards):
    files = sorted(shards.glob("part-*.parquet"))
    if not files:
        return pd.DataFrame(columns=["targetid", "status", "split", "sample_order", "bytes", "source"])
    table = pd.concat([pd.read_parquet(path, columns=["targetid", "status", "split", "sample_order", "bytes", "source"])
                       for path in files], ignore_index=True)
    return table.drop_duplicates("targetid", keep="last")


def acquire(args, cfg, run, raw):
    manifest = pd.read_parquet(run / "manifest.parquet",
                               columns=["targetid", "split", "ra_deg", "dec_deg", "sample_order"])
    settings = cfg["scale"]
    validation_size = settings["validation_size"]
    plan = queue(manifest, validation_size, args.train_limit or settings["initial_train_size"],
                 args.include_remaining_validation)
    shards = run / "image_shards"
    shards.mkdir(exist_ok=True)
    prior = status_index(shards)
    done = prior.loc[prior.status.eq("ok")] if args.retry_failed else prior
    pending = plan.loc[~plan.targetid.isin(done.targetid)]
    cache = raw / cfg["image"]["layer"] / f'{cfg["image"]["size"]}-{cfg["image"]["pixscale"]}-{cfg["image"]["bands"]}'
    cache.mkdir(parents=True, exist_ok=True)
    previous = pd.read_parquet(run.parent / "pilot-v1" / "cutouts.parquet").set_index("targetid").to_dict("index")
    batch_size = settings["acquisition_batch"]
    offset = len(list(shards.glob("part-*.parquet")))
    history = run / "acquisition.jsonl"
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=cfg["image"]["workers"]) as pool:
        for begin in range(0, len(pending), batch_size):
            if min(shutil.disk_usage(raw).free, shutil.disk_usage(run).free) < settings["min_free_gib"] * 1024**3:
                raise RuntimeError("Disk reserve reached. Re-run with GALAXY_TAXONOMY_RAW on larger storage.")
            batch = pending.iloc[begin:begin + batch_size]
            calls = [pool.submit(extract, row, cfg, cache, previous.get(row.targetid, {}))
                     for row in batch.itertuples(index=False)]
            results = pd.DataFrame([call.result() | {"sample_order": int(row.sample_order)}
                                    for call, row in zip(calls, batch.itertuples(index=False))])
            for key in ("bytes", "cnn32", "cnn32_mask"):
                if key not in results:
                    results[key] = None
            # Keep the large WCS header in the checked FITS and the source inventory.
            atomic_parquet(results.drop(columns="wcs_header", errors="ignore"), shards / f"part-{offset:06d}.parquet")
            offset += 1
            items = {"part": offset - 1, "n": len(results), "ok": int(results.status.eq("ok").sum()),
                     "train_ok": int((results.status.eq("ok") & results.split.eq("train")).sum()),
                     "validation_ok": int((results.status.eq("ok") & results.split.eq("validation")).sum()),
                     "run_seconds": round(time.monotonic() - start, 1)}
            with history.open("a") as file:
                file.write(json.dumps(items) + "\n")
            print(items, flush=True)
    final = status_index(shards)
    summary = {
        "planned_train": int(plan.split.eq("train").sum()),
        "planned_validation": int(plan.split.eq("validation").sum()),
        "status": final.groupby(["split", "status"]).size().rename("n").reset_index().to_dict("records"),
        "raw_fits_bytes": int(pd.to_numeric(final.loc[final.status.eq("ok"), "bytes"]).sum()),
        "validation_fixed_prefix": validation_size,
    }
    record(run / "acquisition_summary.json", summary)


def reuse_pilot(cfg, run, raw):
    manifest = pd.read_parquet(run / "manifest.parquet", columns=["targetid", "split", "ra_deg", "dec_deg"])
    pilot_run = run.parent / "pilot-v1"
    old = pd.read_parquet(pilot_run / "manifest.parquet", columns=["targetid", "split", "sample_order"])
    rows = old.loc[old.split.eq("train")].merge(manifest, on=["targetid", "split"], validate="one_to_one")
    previous = pd.read_parquet(pilot_run / "cutouts.parquet").set_index("targetid").to_dict("index")
    cache = raw / cfg["image"]["layer"] / f'{cfg["image"]["size"]}-{cfg["image"]["pixscale"]}-{cfg["image"]["bands"]}'
    if not all(cache.joinpath(f"{v}.fits").is_file() for v in rows.targetid):
        raise ValueError("Pilot FITS cache is incomplete")
    rows = rows.sort_values("sample_order")
    out = []
    for index, row in enumerate(rows.itertuples(index=False)):
        out.append(extract(row, cfg, cache, previous[row.targetid]) |
                   {"sample_order": index - len(rows), "acquired_for": "development_pilot"})
    table = pd.DataFrame(out)
    atomic_parquet(table.drop(columns="wcs_header"), run / "pilot_reused.parquet")
    print("Reused pilot:", table.status.value_counts().to_dict(), flush=True)


def main():
    args, cfg, run, raw = context(options)
    if args.reuse_pilot:
        reuse_pilot(cfg, run, raw)
        return
    with (run / "acquisition.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquire(args, cfg, run, raw)


if __name__ == "__main__":
    main()
