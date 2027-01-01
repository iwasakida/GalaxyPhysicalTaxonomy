"""Extend the MaNGA cross-match beyond the balanced DESI training parent."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests
from common import ROOT, atomic_parquet, context

maps = import_module("10_manga_labels")
manifest = import_module("01_manifest")


def zpix(out, sky, cfg):
    # DRPall positive NSA redshifts end below .150. Keep the redshift tolerance.
    def fetch(i):
        path = out / f"zpix-{i:02}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        query = f"""SELECT targetid,healpix,mean_fiber_ra AS ra_deg,mean_fiber_dec AS dec_deg,
                       z,survey AS desi_survey,program,zwarn,deltachi2
                    FROM desi_dr1.zpix WHERE zcat_primary AND spectype='GALAXY'
                    AND z>0 AND z<0.151 AND zwarn=0
                    AND healpix >= {i * 4096} AND healpix < {(i + 1) * 4096}"""
        response = requests.get(
            "https://datalab.noirlab.edu/query/query",
            params={"sql": query, "ofmt": "csv", "async": "False"},
            headers={"X-DL-AuthToken": "anonymous.0.0.anon_access"},
            timeout=240,
        )
        response.raise_for_status()
        cat = pd.read_csv(BytesIO(response.content), dtype={"targetid": "int64"})
        if not cat.targetid.is_unique or len(cat) >= 1000000:
            raise ValueError("Inspect zpix chunk for truncation or duplicates")
        cat["split"] = "external"
        hits = manifest.match_external(
            cat, sky, cfg["external_arcsec"], cfg["external_dz"]
        )
        hits = hits.merge(
            cat.drop(columns=["healpix", "split", "z"]).rename(
                columns={"ra_deg": "desi_ra", "dec_deg": "desi_dec"}
            ),
            on="targetid",
            validate="many_to_one",
        )
        atomic_parquet(hits, path)
        print(i, len(cat), len(hits), flush=True)
        return hits

    with ThreadPoolExecutor(3) as pool:
        matched = pd.concat(pool.map(fetch, range(12)), ignore_index=True)
    good = matched.loc[matched.delta_z.le(cfg["external_dz"])].copy()
    good["match_status"] = np.where(
        good.external_id.duplicated(False) | good.targetid.duplicated(False),
        "ambiguous",
        "unique",
    )
    return good


def measure(out, plan, run, workers):
    path = out / "observations.parquet"
    data = pd.read_parquet(path if path.exists() else run / "manga_maps_audit.parquet")
    done = data.loc[data.status.ne("failed"), "plateifu"]
    todo = plan.loc[~plan.plateifu.isin(done)]

    def task(row):
        # MAPS are public and reproducible from the recorded URL and SHA-256.
        with TemporaryDirectory(dir=out) as tmp:
            result = maps.measurement(row, Path(tmp), {})
            result.pop("map_path", None)
            return result

    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(task, row) for row in todo.itertuples(index=False)]
        rows = []
        for i, future in enumerate(as_completed(pending), 1):
            rows.append(future.result())
            if len(rows) < 16 and i < len(pending):
                continue
            data = pd.concat(
                [data, pd.DataFrame(rows)], ignore_index=True
            ).drop_duplicates("plateifu", keep="last")
            rows.clear()
            assert data.targetid.dtype == np.int64
            atomic_parquet(data, path)
            print(len(data), data.status.value_counts().to_dict(), flush=True)


def make_plan(run, raw, out, cfg):
    # Keep the original reservation intact, including targets reserved before final DESI sampling.
    old = pd.read_parquet(run / "external_matches.parquet")
    old = old.loc[old.survey.eq("MaNGA") & old.match_status.eq("unique")].copy()
    objects = pd.read_parquet(
        ROOT / cfg["sources"]["objects"], columns=["targetid", "ra_deg", "dec_deg"]
    )
    old = old.drop(columns=["ra_deg", "dec_deg"]).merge(
        objects, on="targetid", validate="one_to_one"
    )
    old["desi_survey"] = "main"
    old["program"] = "bright"
    old["split"] = old.split.replace({"test": "reserved_test"})
    new = pd.read_parquet(out / "zpix.parquet")
    new = new.loc[
        new.match_status.eq("unique")
        & ~new.external_id.isin(old.external_id)
        & ~new.targetid.isin(objects.targetid)
    ].copy()
    new["ra_deg"] = new.desi_ra
    new["dec_deg"] = new.desi_dec
    cols = [
        "external_id",
        "targetid",
        "split",
        "healpix",
        "sep_arcsec",
        "delta_z",
        "survey",
        "match_status",
        "ra_deg",
        "dec_deg",
        "z",
        "desi_survey",
        "program",
    ]
    full = pd.concat([old[cols], new[cols]], ignore_index=True)
    assert (
        full.targetid.dtype == np.int64
        and full.targetid.is_unique
        and full.external_id.is_unique
    )
    for path in [
        run / "manifest.parquet",
        run / "final_test/test_manifest_1024.parquet",
    ]:
        other = pd.read_parquet(path, columns=["targetid", "ra_deg", "dec_deg"])
        assert not full.targetid.isin(other.targetid).any()
        ca = manifest.SkyCoord(full.ra_deg, full.dec_deg, unit="deg")
        cb = manifest.SkyCoord(other.ra_deg, other.dec_deg, unit="deg")
        _, sep, _ = ca.match_to_catalog_sky(cb)
        full = full.loc[sep.arcsec > cfg["external_arcsec"]].copy()
    plan = maps.candidates(full, raw / "drpall-v3_1_1.fits")
    plan = plan.merge(
        full[["targetid", "ra_deg", "dec_deg", "z", "desi_survey", "program"]],
        on="targetid",
        validate="many_to_one",
    )
    print(full.groupby(["split", "desi_survey", "program"]).size(), len(plan))
    atomic_parquet(plan, out / "plan.parquet")


def main():
    args, cfg, run, raw = context(
        lambda p: p.add_argument(
            "action", choices=["catalog", "plan", "maps", "images"]
        )
    )
    out = run / "manga_expanded"
    out.mkdir(exist_ok=True)
    if args.action == "catalog":
        survey = pd.read_parquet(run / "external_catalog_audit.parquet")
        sky = survey.loc[
            survey.survey.eq("MaNGA"),
            ["external_id", "external_z", "survey", "ra_deg", "dec_deg"],
        ]
        assert sky.external_z.max() + cfg["external_dz"] < 0.151
        hit = zpix(
            out,
            sky.rename(columns={"ra_deg": "manga_ra", "dec_deg": "manga_dec"}).assign(
                ra_deg=sky.ra_deg, dec_deg=sky.dec_deg
            ),
            cfg,
        )
        atomic_parquet(hit, out / "zpix.parquet")
        return
    if args.action == "plan":
        return make_plan(run, raw, out, cfg)
    plan = pd.read_parquet(out / "plan.parquet")
    if args.action == "maps":
        measure(out, plan, run, cfg["scale"]["manga_workers"])
    else:
        pixels = import_module("13_manga_pixel_validation")
        existing = pd.read_parquet(run / "manga_validation_cutouts.parquet")
        path = out / "manga_validation_cutouts.parquet"
        if not path.exists():
            atomic_parquet(existing, path)
        pixels.download(
            plan.drop_duplicates("targetid"),
            cfg,
            out,
            raw,
            True,
        )


if __name__ == "__main__":
    main()
