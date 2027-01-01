"""Fetch only DR17 FIREFLY MILES geometry, SFH and galaxy identifiers."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

url = "https://data.sdss.org/sas/dr17/manga/spectro/firefly/v3_1_1/manga-firefly-v3_1_1-miles.fits"
cache = Path(sys.argv[1])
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
            and '"60af611a-1842ef100"' in h.read_text()
        )

    if not valid():
        subprocess.run(
            [
                "curl",
                "-fsS",
                "--retry",
                "5",
                "--max-time",
                "240",
                "-H",
                'If-Match: "60af611a-1842ef100"',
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


jobs = [
    (i, min(i + step, a + n))
    for a, n in [(5760, 1481430), (2880000, 601160000), (3506829120, 2885568000)]
    for i in range(a, a + n, step)
]
with ThreadPoolExecutor(4) as pool:
    result = list(pool.map(get, jobs))
(cache / "ranges.json").write_text(json.dumps({"url": url, "parts": result}, indent=2))
