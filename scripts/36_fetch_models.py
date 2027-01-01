"""Fetch only DR17 FIREFLY annular SFH comparison inputs."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

model = sys.argv[2]
assert model in {"miles", "mastar"}
etag = {"miles": "60af611a-1842ef100", "mastar": "60e6df3e-1842ef100"}[model]
url = f"https://dr17.sdss.org/sas/dr17/manga/spectro/firefly/v3_1_1/manga-firefly-v3_1_1-{model}.fits"
cache = Path(sys.argv[1]) / model
cache.mkdir(exist_ok=True, parents=True)
step = 64 * 1024**2


def get(pair):
    start, end = pair
    p = cache / str(start)
    h = p.with_suffix(".headers")

    def valid():
        return (
            p.exists()
            and p.stat().st_size == end - start
            and h.exists()
            and f"content-range: bytes {start}-{end - 1}/6512636160"
            in h.read_text().lower()
            and f'"{etag}"' in h.read_text()
        )

    if not valid():
        subprocess.run(
            [
                "curl",
                "-fsS",
                "--retry",
                "5",
                "--connect-timeout",
                "10",
                "--retry-all-errors",
                "--max-time",
                "240",
                "-H",
                f'If-Match: "{etag}"',
                "-r",
                f"{start}-{end - 1}",
                "-D",
                str(h),
                "-o",
                str(p),
                url,
            ],
            check=True,
        )
    assert valid()
    print(start, flush=True)
    return [start, end, hashlib.sha256(p.read_bytes()).hexdigest()]


ranges = [(5760, 1481430), (604045440, 137408000), (1823569920, 480928000)]
if model == "mastar":
    ranges.extend([(2880000, 601160000), (3506829120, 2885568000)])
jobs = [(i, min(i + step, a + n)) for a, n in ranges for i in range(a, a + n, step)]
with ThreadPoolExecutor(6) as pool:
    result = list(pool.map(get, jobs))
(cache / "ranges.json").write_text(json.dumps({"url": url, "parts": result}, indent=2))
