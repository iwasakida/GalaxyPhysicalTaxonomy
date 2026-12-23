"""Build the searchable SQLite catalogue and incrementally index committed cutouts."""
from datetime import datetime
import json
import fcntl
import math
import sqlite3
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import ROOT, context, digest, record

DEV = ("train", "validation")


def ident(name):
    return '"' + name.replace('"', '""') + '"'


def arrow_type(dtype):
    if (pa.types.is_integer(dtype) or pa.types.is_boolean(dtype)):
        return "INTEGER"
    if pa.types.is_floating(dtype):
        return "REAL"
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype):
        return "BLOB"
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_null(dtype):
        return "TEXT"
    if pa.types.is_dictionary(dtype):
        return arrow_type(dtype.value_type)
    raise TypeError(f"Unsupported Arrow type: {dtype}")


def target_schema(schema):
    if "targetid" in schema.names and schema.field("targetid").type != pa.int64():
        raise ValueError("TARGETID must use int64")


def make_table(db, name, schema, key=(), checked_images=False):
    target_schema(schema)
    cols = [f"{ident(f.name)} {arrow_type(f.type)}" for f in schema]
    if key:
        keys = ", ".join(map(ident, key))
        cols.append(f"PRIMARY KEY ({keys})")
    if checked_images:
        cols.append("""CHECK (status IS NOT NULL AND (status <> 'ok' OR
            (fits_path IS NOT NULL AND length(sha256) = 64 AND bytes > 0
             AND cnn32 IS NOT NULL AND length(cnn32) = 6144
             AND cnn32_mask IS NOT NULL AND length(cnn32_mask) = 384)))""")
    definition = ", ".join(cols)
    db.execute(f"CREATE TABLE IF NOT EXISTS {ident(name)} ({definition}) STRICT")


def row_values(batch, names):
    sets = [batch[name].to_pylist() if name in batch.schema.names else [None] * len(batch) for name in names]
    for row in zip(*sets):
        yield tuple(None if isinstance(x, float) and not math.isfinite(x) else x for x in row)


def install_rows(db, table, schema, batches, images=False):
    names = schema.names
    fields = ", ".join(map(ident, names))
    values = ", ".join("?" for _ in names)
    sql = f"INSERT INTO {ident(table)} ({fields}) VALUES ({values})"
    if images:
        assignments = ", ".join(f"{ident(k)} = excluded.{ident(k)}" for k in names if k != "targetid")
        sql += f""" ON CONFLICT(targetid) DO UPDATE SET {assignments}
                    WHERE excluded.status = 'ok' OR {ident(table)}.status <> 'ok'"""
    for batch in batches:
        target_schema(batch.schema)
        if images and ("targetid" not in batch.schema.names or batch["targetid"].null_count):
            raise ValueError("Image TARGETID is missing")
        db.executemany(sql, row_values(batch, names))


def fingerprints(paths):
    return json.dumps({str(p): digest(p) for p in paths}, sort_keys=True)


def install_static(db, name, paths, load, key=()):
    hashes = fingerprints(paths)
    row = db.execute("SELECT digest FROM sources WHERE name = ?", (name,)).fetchone()
    if row and row[0] == hashes:
        return
    data = load()
    target_schema(data.schema)
    if any(data[k].null_count for k in key):
        raise ValueError(f"{name}: null primary identifier")
    if row and name == "galaxies":
        raise ValueError("Published galaxy manifest changed; use a separate database")
    make_table(db, name, data.schema, key)
    db.execute(f"DELETE FROM {ident(name)}")
    install_rows(db, name, data.schema, data.to_batches(max_chunksize=4096))
    db.execute("INSERT OR REPLACE INTO sources VALUES (?, ?, ?)", (name, hashes, len(data)))


def joined_spectrum(path, manifest, columns, redshift, filters=None):
    frame = pq.read_table(path, columns=columns, filters=filters)
    target_schema(frame.schema)
    data = frame.to_pandas()
    source_ids = manifest.rename(columns={"healpix": "healpix_desi", "z": "z_desi"})
    data = source_ids.merge(data, on="targetid", how="inner", validate="one_to_one")
    if not data.healpix_desi.eq(data.healpix).all():
        raise ValueError(f"{path.name}: HEALPix mismatch")
    if redshift == "z":
        if not data.z_desi.eq(data.z).all():
            raise ValueError(f"{path.name}: DESI redshift mismatch")
    else:
        agrees = data.catalog_z.notna() & data.catalog_z.sub(data.z_desi).abs().le(1e-4)
        data = data.loc[agrees]
    return pa.Table.from_pandas(data[columns], preserve_index=False)


def associations(db, cfg, run):
    for table, file, key in (
        ("galaxies", "manifest.parquet", ("targetid",)),
        ("fixed_image_validation", "fixed_image_validation.parquet", ("targetid",)),
        ("external_catalog", "external_catalog_audit.parquet", ("survey", "external_id")),
        ("external_matches", "external_matches.parquet", ()),
        ("manga_labels", "manga_radial_labels.parquet", ("targetid",)),
        ("manga_map_audit", "manga_maps_audit.parquet", ("plateifu",)),
        ("manga_analysis_sample", "manga_analysis_sample.parquet", ("targetid",)),
    ):
        path = run / file
        install_static(db, table, [path], lambda: pq.read_table(path), key)

    manifest_path = run / "manifest.parquet"
    manifest = pd.read_parquet(manifest_path, columns=["targetid", "healpix", "z"])
    latent = (ROOT / cfg["sources"]["latent"]).resolve()
    physical = (ROOT / cfg["sources"]["physical"]).resolve()
    fastspec = latent.parents[1] / "desi-dr1-bgs-spectral-gsom-all" / "fastspec.parquet"
    base = ["targetid", "healpix", "z"]
    filter_dev = [("split", "in", list(DEV))]
    latent_cols = base + [c for c in pq.read_schema(latent).names if c.startswith(("observed_", "latent"))]
    for name, path, columns, z, filters in (
        ("spectral_diagnostics", latent, latent_cols, "z", filter_dev),
        ("physical_catalog", physical, pq.read_schema(physical).names, "z", filter_dev),
        ("fastspecfit", fastspec, pq.read_schema(fastspec).names, "catalog_z", None),
    ):
        install_static(db, name, [manifest_path, path],
                       lambda: joined_spectrum(path, manifest, columns, z, filters), ("targetid",))


def ingest_images(db, run):
    pilot = run / "pilot_reused.parquet"
    external = run / "manga_validation_cutouts.parquet"
    development = "development_images"
    schema = pq.read_schema(pilot)
    make_table(db, development, schema, ("targetid",), checked_images=True)
    make_table(db, "manga_images", pq.read_schema(external), ("targetid",), checked_images=True)
    install_static(db, "manga_images", [external], lambda: pq.read_table(external), ("targetid",))
    files = [pilot, *sorted((run / "image_shards").glob("part-*.parquet"))]
    committed = {p for p, in db.execute("SELECT path FROM image_shards")}
    fresh = [p for p in files if p.name not in committed]
    for path in fresh:
        source = pq.ParquetFile(path)
        with db:
            install_rows(db, development, schema, source.iter_batches(batch_size=128), images=True)
            db.execute("INSERT INTO image_shards VALUES (?, ?, ?)",
                       (path.name, digest(path), source.metadata.num_rows))
    return len(fresh)


def views(db):
    db.executescript("""
        CREATE INDEX IF NOT EXISTS galaxies_split_order ON galaxies(split, sample_order);
        CREATE INDEX IF NOT EXISTS galaxies_sky ON galaxies(healpix, split);
        CREATE INDEX IF NOT EXISTS galaxies_z ON galaxies(split, z);
        CREATE INDEX IF NOT EXISTS development_images_status ON development_images(split, status);
        CREATE INDEX IF NOT EXISTS external_matches_id ON external_matches(targetid);
        CREATE VIEW IF NOT EXISTS development_coverage AS
        SELECT g.split, count(*) AS candidates,
               sum(CASE WHEN i.status = 'ok' THEN 1 ELSE 0 END) AS fits_ready,
               sum(CASE WHEN i.status IS NOT NULL AND i.status <> 'ok' THEN 1 ELSE 0 END) AS needs_retry,
               sum(CASE WHEN i.targetid IS NULL THEN 1 ELSE 0 END) AS not_attempted,
               count(g.group_logmstar) AS group_mass_labels,
               sum(CASE WHEN i.status = 'ok' AND g.group_logmstar IS NOT NULL THEN 1 ELSE 0 END) AS fits_and_group_mass,
               sum(CASE WHEN i.status = 'ok' THEN i.bytes ELSE 0 END) AS fits_bytes
        FROM galaxies AS g LEFT JOIN development_images AS i USING(targetid) GROUP BY g.split;
        CREATE VIEW IF NOT EXISTS ready_development AS
        SELECT g.*, i.fits_path, i.sha256, i.aperture_r_mag, i.r50_px, i.axis_ratio,
               i.cnn32, i.cnn32_mask, f.targetid IS NOT NULL AS fixed_validation
        FROM galaxies AS g JOIN development_images AS i USING(targetid)
        LEFT JOIN fixed_image_validation AS f USING(targetid) WHERE i.status = 'ok';
    """)


def validate(db):
    if db.execute("SELECT count(*) FROM galaxies WHERE split NOT IN ('train','validation')").fetchone()[0]:
        raise ValueError("Unexpected split in development")
    if db.execute("""SELECT count(*) FROM development_images i LEFT JOIN galaxies g USING(targetid)
                     WHERE g.targetid IS NULL OR i.split <> g.split""").fetchone()[0]:
        raise ValueError("Image TARGETID or split disagrees with registry")
    if db.execute("""SELECT count(*) FROM fixed_image_validation f LEFT JOIN ready_development r USING(targetid)
                     WHERE r.targetid IS NULL OR r.split <> 'validation'""").fetchone()[0]:
        raise ValueError("Frozen validation IDs must be available")
    if db.execute("SELECT count(*) FROM manga_labels JOIN galaxies USING(targetid)").fetchone()[0]:
        raise ValueError("External MaNGA targets overlap development")


def build(cfg, run, raw):
    output = run / "galaxy_database.sqlite3"
    with sqlite3.connect(output, timeout=45) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sources (name TEXT PRIMARY KEY, digest TEXT, rows INTEGER) STRICT;
            CREATE TABLE IF NOT EXISTS image_shards (path TEXT PRIMARY KEY, sha256 TEXT, rows INTEGER) STRICT;
        """)
        with db:
            associations(db, cfg, run)
        fresh = ingest_images(db, run)
        views(db)
        validate(db)
        db.row_factory = sqlite3.Row
        coverage = [dict(row) for row in db.execute("SELECT * FROM development_coverage ORDER BY split")]
        verified = {k: db.execute(f"SELECT count(*) FROM {k}").fetchone()[0]
                    for k in ("fixed_image_validation", "manga_labels", "manga_images", "fastspecfit", "spectral_diagnostics")}
        estimate = db.execute("SELECT avg(bytes) FROM development_images WHERE status = 'ok'").fetchone()[0]
        remaining = sum(r["candidates"] - r["fits_ready"] for r in coverage)
        disk = min(shutil.disk_usage(raw).free, shutil.disk_usage(run).free)
        # Include the approximate SQLite pixel payload, record overhead and FITS bytes.
        additional = int(remaining * ((estimate or 198720) + 8192))
        summary = {"updated": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "development": coverage, "catalog_counts": verified, "new_shards": fresh,
                   "image_storage": str(raw), "disk_available_bytes": disk,
                   "estimated_additional_image_and_index_bytes": additional,
                   "remaining_space_sufficient": disk >= additional + cfg["scale"]["min_free_gib"] * 1024**3}
        record(run / "database_coverage.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    _, cfg, run, raw = context()
    with (run / "database.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(cfg, run, raw)


if __name__ == "__main__":
    main()
