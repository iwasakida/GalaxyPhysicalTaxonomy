"""Cache GALEX and unWISE FITS cutouts. Respect server retry delays."""

import hashlib
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from astropy.io import fits

root = Path(__file__).resolve().parents[1]
run = root / "runs/scale-v1"
out = run / "ff_uv_ir"
images = out / "images"
layers = {
    "galex": ("nf", 1.5, 96),
    "unwise-w3w4": ("34", 2.75, 64),
    "unwise-neo7": ("12", 2.75, 64),
}
local = threading.local()
pause = 0


def fetch(task):
    global pause
    row, layer = task
    bands, pix, n = layers[layer]
    path = images / f"{row.plateifu}_{layer}.fits"
    url = f"https://www.legacysurvey.org/viewer/fits-cutout?ra={row.ra_deg:.8f}&dec={row.dec_deg:.8f}&size={n}&pixscale={pix}&layer={layer}"
    if not hasattr(local, "s"):
        local.s = requests.Session()
    status = ""
    for trial in range(4):
        try:
            if path.exists():
                blob = path.read_bytes()
            else:
                while time.monotonic() < pause:
                    time.sleep(1)
                res = local.s.get(url, timeout=35)
                if res.status_code == 429:
                    pause = max(
                        pause,
                        time.monotonic()
                        + max(int(res.headers.get("Retry-After", "8")), 5),
                    )
                    status = "429"
                    continue
                if res.status_code == 404:
                    status = "no_coverage"
                    break
                res.raise_for_status()
                blob = res.content
                time.sleep(0.35)
            with fits.open(io.BytesIO(blob)) as f:
                assert f[0].header["BANDS"] == bands and f[0].data.shape == (2, n, n)
            if not path.exists():
                path.write_bytes(blob)
            return [
                row.mangaid,
                row.plateifu,
                layer,
                url,
                "ok",
                hashlib.sha256(blob).hexdigest(),
            ]
        except (
            requests.RequestException,
            OSError,
            ValueError,
            KeyError,
            AssertionError,
        ) as e:
            status = str(e)[:110] or str(type(e))
            time.sleep(2**trial)
    return [row.mangaid, row.plateifu, layer, url, status, None]


if __name__ == "__main__":
    images.mkdir(exist_ok=True)
    d = pd.read_parquet(run / "sfh_truth/imaging.parquet").query("all_fixed_flip")
    assert len(d) == 356
    with ThreadPoolExecutor(3) as pool:
        records = []
        for result in pool.map(fetch, [(r, l) for r in d.itertuples() for l in layers]):
            records.append(result)
            if len(records) % 30 == 0 or len(records) == len(d) * 3:
                t = pd.DataFrame(
                    records,
                    columns=["mangaid", "plateifu", "layer", "url", "status", "sha256"],
                )
                t.to_csv(out / "downloads.csv", index=False)
                print(len(t), t.status.value_counts().head(3).to_dict(), flush=True)
