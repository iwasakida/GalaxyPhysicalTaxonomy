import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation")


def context(extra=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.yaml")
    if extra:
        extra(parser)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    run = ROOT / cfg["run"]
    raw = Path(os.environ.get("GALAXY_TAXONOMY_RAW", ROOT / cfg["raw"])).expanduser().resolve()
    run.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    snapshot = run / "config.yaml"
    if snapshot.exists() and snapshot.read_bytes() != args.config.read_bytes():
        raise ValueError("Config changed. Use a new run directory.")
    snapshot.write_bytes(args.config.read_bytes())
    return args, cfg, run, raw


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_inventory(paths):
    return {k: {"path": str(p), "sha256": digest(p)} for k, p in paths.items()}


def checked_read(path, columns, split=False):
    schema = pq.ParquetFile(path).schema_arrow
    if schema.field("targetid").type != pa.int64() or set(columns) - set(schema.names):
        raise ValueError(f"Unexpected schema in {path}")
    filters = [("split", "in", list(SPLITS))] if split else None
    table = pd.read_parquet(path, columns=columns, filters=filters)
    if table.targetid.isna().any() or not table.targetid.is_unique:
        raise ValueError(f"Null or duplicate TARGETID in {path}")
    return table


def atomic_parquet(frame, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def pcs(seed):
    return [f"pc{i}_{seed}" for i in range(1, 7)]


def environment():
    return {"platform": platform.platform(), "python": platform.python_version(),
            "source_sha256": {p.name: digest(p) for p in sorted((ROOT / "scripts").glob("*.py"))},
            "requirements_sha256": digest(ROOT / "requirements.txt")}
