"""Fetch the two public pPXF libraries used by the injection experiment."""

import hashlib
from pathlib import Path

import requests

root = Path(__file__).resolve().parents[1] / "runs/scale-v1/sfh_truth/lib"
commit = "ee81d141a350a852833948a68af9ca194cde2e8e"
hashes = {
    "fsps": "ba91a316c75a1725831edbc3700725abe9e4f51111a55d3860253844be8d7ff5",
    "galaxev": "b267e087a74ffa8fd08833ad44d1e28f588c9e6a4a0d32aa9e29975c464d70a7",
}


def main():
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in hashes.items():
        path = root / (name + ".npz")
        if path.exists():
            blob = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/micappe/ppxf_data/{commit}/spectra_{name}_9.0.npz"
            response = requests.get(url, timeout=180)
            response.raise_for_status()
            blob = response.content
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Unexpected content for {name}")
        if not path.exists():
            path.write_bytes(blob)
        print(name, expected)


if __name__ == "__main__":
    main()
