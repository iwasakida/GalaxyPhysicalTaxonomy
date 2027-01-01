"""Paired Balmer fluxes in the same MaNGA annuli. Keep the compact extraction."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from astropy.io import fits

maps = import_module("10_manga_labels")
run = Path(__file__).resolve().parents[1] / "runs/scale-v1"
out = run / "ff_uv_ir"


def measure(r):
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / r.url.split("/")[-1]
        maps.acquire(path, r.url)
        assert maps.digest(path) == r.map_sha256
        row = {
            "mangaid": r.mangaid,
            "plateifu": r.plateifu,
            "url": r.url,
            "map_sha256": r.map_sha256,
        }
        with fits.open(path) as h:
            assert h[0].header["MANGAID"] == r.mangaid
            rr = h["SPX_ELLCOO"].data[maps.PROFILE.channel(h["SPX_ELLCOO"], "R/Re")]
            ix = [
                maps.PROFILE.channel(h["EMLINE_GFLUX"], s)
                for s in ("Ha-6564", "Hb-4862")
            ]
            f, iv, mask = [
                h["EMLINE_GFLUX" + k].data[ix].astype(float)
                for k in ("", "_IVAR", "_MASK")
            ]
            valid = ((mask == 0) & (iv > 0) & np.isfinite(f)).all(axis=0)
            for side, lo, hi in [("inner", 0.3, 0.6), ("outer", 1.2, 1.5)]:
                sel = valid & (rr >= lo) & (rr < hi)
                row["n_" + side] = int(sel.sum())
                if sel.sum() < 5:
                    continue
                flux = f[:, sel].sum(1)
                sn = flux / np.sqrt((1 / iv[:, sel]).sum(1))
                for j, k in enumerate(["ha", "hb"]):
                    row[k + "_" + side] = flux[j]
                    row[k + "_sn_" + side] = sn[j]
                row["ratio_" + side] = flux[0] / flux[1] if min(sn) >= 5 else np.nan
        return row


if __name__ == "__main__":
    data = pd.read_parquet(run / "manga_expanded/observations.parquet")
    d = pd.read_csv(out / "photometry.csv")[["plateifu", "mangaid"]].merge(
        data, on=["plateifu", "mangaid"], validate="1:1"
    )
    assert len(d) == 356 and d.map_sha256.notna().all()
    ids = (
        pd.read_csv(out / "photometry.csv").query("effective_radius_arcsec>=8").plateifu
    )
    # Preserve the eight additional commissioning extractions outside the analysis cut.
    pilot = [
        "8082-12704",
        "8621-3704",
        "8139-1902",
        "8717-6102",
        "11745-9102",
        "8589-9101",
        "8486-6104",
        "8600-6104",
    ]
    d = d[d.plateifu.isin(ids) | d.plateifu.isin(pilot)]
    p = out / "balmer.csv"
    rows = pd.read_csv(p).to_dict("records") if p.exists() else []
    d = d[~d.plateifu.isin([x["plateifu"] for x in rows])]
    with ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(measure, r) for r in d.itertuples()]
        for j in jobs:
            try:
                rows.append(j.result())
            except (maps.requests.RequestException, OSError, ValueError) as exc:
                print(type(exc), exc, flush=True)
                if not rows:
                    continue
            if rows:
                pd.DataFrame(rows).to_csv(p, index=False)
                print(len(rows), flush=True)
