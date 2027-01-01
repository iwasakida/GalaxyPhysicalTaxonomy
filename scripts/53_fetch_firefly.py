"""Fetch and verify the DR17-tagged FIREFLY code and Kroupa templates."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

dest = Path(__file__).resolve().parents[1] / "runs/scale-v1/ff_uv_ir/firefly"
dest.mkdir(parents=True, exist_ok=True)
sha = "ef470a1d7b2eadeec16c4efaf97ee157311a930b"
repo = "FireflySpectra/firefly_release"


def download(url, path):
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "4",
            "--connect-timeout",
            "15",
            "--max-time",
            "220",
            url,
            "-o",
            str(path),
        ],
        check=True,
    )


tree = dest / "tree.json"
if not tree.exists():
    download(f"https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1", tree)
meta = json.loads(tree.read_text())
assert meta["sha"] == sha


def fetch(x):
    name = x["path"]
    p = dest / name
    if x["type"] != "blob" or not (
        name.startswith(
            (
                "python/",
                "run/",
                "data/massloss",
                "data/MaNGA",
                "stellar_population_models/SSP_M11_MILES/ssp_M11_MILES.kr",
                "stellar_population_models/MaStar_SSP_v1.1",
            )
        )
        or name == "README.md"
    ):
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.stat().st_size != x["size"]:
        download(f"https://raw.githubusercontent.com/{repo}/{sha}/{name}", p)
    assert (
        hashlib.sha1(f"blob {x['size']}\0".encode() + p.read_bytes()).hexdigest()
        == x["sha"]
    )


with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, meta["tree"]))
