"""Match DESI input rows and freeze a stratified development manifest."""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.io import fits
from scipy.spatial import cKDTree

from common import (
    ROOT, SPLITS, atomic_parquet, checked_read, context, environment, pcs, record,
    source_inventory,
)

SHARED = ["z", "healpix", "bgs_class", "shard", "shard_row", "continuum_scale", "continuum_snr"]
POSITION = ["ra_deg", "dec_deg"]


def stratified(frame, count, seed):
    """Allocate proportional stratum quotas by largest remainder and shuffle deterministically."""
    if count > len(frame):
        raise ValueError(f"Requested {count}, eligible {len(frame)}")
    rng = np.random.default_rng(seed)
    groups = list(frame.sort_values("targetid").groupby(["bgs_class", "z_band"], observed=True))
    exact = np.array([len(group) * count / len(frame) for _, group in groups])
    quota = exact.astype(int)
    extra = np.argsort(-(exact - quota), kind="stable")[: count - quota.sum()]
    quota[extra] += 1
    sample = pd.concat([group.iloc[rng.permutation(len(group))[:n]] for (_, group), n in zip(groups, quota)])
    return sample.iloc[rng.permutation(len(sample))]


def close_pairs(objects, arcsec):
    coords = SkyCoord(objects.ra_deg.to_numpy() * u.deg, objects.dec_deg.to_numpy() * u.deg)
    xyz = coords.cartesian.xyz.value.T
    return cKDTree(xyz).query_pairs(2 * np.sin((arcsec * u.arcsec).to_value(u.rad) / 2), output_type="ndarray")


def match_external(ref, external, arcsec, dz):
    sky = SkyCoord(ref.ra_deg.to_numpy() * u.deg, ref.dec_deg.to_numpy() * u.deg)
    ext = SkyCoord(external.ra_deg.to_numpy() * u.deg, external.dec_deg.to_numpy() * u.deg)
    a, b, sep, _ = search_around_sky(ext, sky, arcsec * u.arcsec)
    joined = external.iloc[a].reset_index(drop=True).join(
        ref.iloc[b][["targetid", "z", "split", "healpix"]].reset_index(drop=True)
    )
    joined["sep_arcsec"] = sep.arcsec
    joined["delta_z"] = (joined.external_z - joined.z).abs()
    good = joined.delta_z <= dz
    ambiguous = (joined.loc[good, "external_id"].duplicated(keep=False) |
                 joined.loc[good, "targetid"].duplicated(keep=False))
    joined["match_status"] = "redshift_disagrees"
    joined.loc[good, "match_status"] = np.where(ambiguous, "ambiguous", "unique")
    return joined


def group_labels(path, sample_z):
    with fits.open(path, memmap=True) as handle:
        tab = handle["GALAXIES"].data
        rows = tab[np.isin(tab["TARGETID"], sample_z.index.to_numpy())]
        frame = pd.DataFrame({c.lower(): np.array(rows[c], dtype=rows[c].dtype.newbyteorder("="))
                              for c in ("TARGETID", "Z", "Z_ASSIGNED_FLAG", "LOGMSTAR", "APP_MAG_R", "IGRP", "RA", "DEC")})
    duplicate = frame.targetid.duplicated(keep=False)
    observed = frame.z_assigned_flag.eq(0)
    agreement = (frame.z - frame.targetid.map(sample_z)).abs() <= 1e-4
    kept = frame.loc[~duplicate & observed & agreement].set_index("targetid")
    return kept, {"id_candidates": len(frame), "ambiguous_rows": int(duplicate.sum()),
                  "not_desi_redshift": int((~observed).sum()), "accepted": len(kept)}


def main():
    _, cfg, run, raw = context()
    paths = {name: (ROOT / path).resolve() for name, path in cfg["sources"].items()}
    coord = pcs(cfg["spectral_seed"]) + pcs(20261219 if cfg["spectral_seed"] != 20261219 else 20261218)
    membership = checked_read(paths["splits"], ["targetid", "split", "healpix"])
    if set(membership.split) != {*SPLITS, "test"} or membership.groupby("healpix").split.nunique().max() != 1:
        raise ValueError("Unexpected split labels or HEALPix overlap")
    objects = checked_read(paths["objects"], ["targetid", *SHARED, *POSITION, "selected", "normalized", "sparcl_id"])
    latent = checked_read(paths["latent"], ["targetid", "split", *SHARED, *coord], split=True)
    physical = checked_read(paths["physical"], ["targetid", "split", "z", "healpix", "group_match",
                                                        "group_logmstar", "group_app_mag_r"], split=True)
    if set(latent.targetid) != set(membership.loc[membership.split.isin(SPLITS), "targetid"]):
        raise ValueError("Development ID membership mismatch")
    ref = objects.merge(membership, on=["targetid", "healpix"], validate="one_to_one")
    if len(ref) != len(objects) or len(ref) != len(membership):
        raise ValueError("Objects and split roster disagree")
    external = pd.read_csv(paths["xgass"], sep=r"\s+", names=paths["xgass"].open().readline().split()[1:], skiprows=1)
    external = external[["GASS", "RA", "DEC", "zSDSS", "HIsrc", "HI_FLAG", "lgGF", "HIconf_flag", "group_id_B", "env_code_B"]]
    external = external.rename(columns={"GASS": "external_id", "RA": "ra_deg", "DEC": "dec_deg", "zSDSS": "external_z"})
    external["external_id"] = external.external_id.astype(str)
    external["survey"] = "xGASS"
    manga_path = raw / "drpall-v3_1_1.fits"
    if manga_path.exists():
        with fits.open(manga_path) as h:
            tab = h["MANGA"].data
            manga = pd.DataFrame({"external_id": np.char.strip(tab["mangaid"]), "ra_deg": tab["objra"].astype(float),
                                  "dec_deg": tab["objdec"].astype(float), "external_z": tab["nsa_z"].astype(float),
                                  "survey": "MaNGA"})
        manga = manga.loc[manga.external_z.gt(0) & manga.ra_deg.between(0, 360, inclusive="left") &
                          manga.dec_deg.between(-90, 90)].drop_duplicates("external_id")
        external = pd.concat([external, manga], ignore_index=True)
        paths["manga_drpall"] = manga_path
    sky_ok = ref.ra_deg.between(0, 360, inclusive="left") & ref.dec_deg.between(-90, 90)
    valid_ref = ref.loc[sky_ok]
    ext = pd.concat([match_external(valid_ref, group, cfg["external_arcsec"], cfg["external_dz"])
                     for _, group in external.groupby("survey")], ignore_index=True)
    atomic_parquet(ext, run / "external_matches.parquet")
    prioritized = ext.assign(_priority=ext.match_status.map({"unique": 0, "ambiguous": 1, "redshift_disagrees": 2}))
    status = prioritized.sort_values(["_priority", "sep_arcsec"]).drop_duplicates(["survey", "external_id"])
    external_audit = external.merge(status[["survey", "external_id", "targetid", "split", "sep_arcsec",
                                           "delta_z", "match_status"]].assign(targetid=lambda x: x.targetid.astype("Int64")),
                                    on=["survey", "external_id"], how="left", validate="one_to_one")
    external_audit["match_status"] = external_audit.match_status.fillna("no_positional_match")
    atomic_parquet(external_audit, run / "external_catalog_audit.parquet")
    pairs = close_pairs(valid_ref, cfg["duplicate_arcsec"])
    dup_a, dup_b = (valid_ref.iloc[pairs[:, n]][["targetid", "split"]].reset_index(drop=True) for n in (0, 1))
    duplicates = dup_a.join(dup_b.add_suffix("_other"))
    duplicates.to_csv(run / "close_pairs.csv", index=False)
    dup_ids = set(duplicates.targetid) | set(duplicates.targetid_other)

    check = latent.merge(ref, on="targetid", how="left", validate="one_to_one", suffixes=("", "_objects"), indicator=True)
    reasons = {}
    reasons["object_unmatched"] = check._merge.ne("both")
    shared_mismatch = np.logical_or.reduce([check[c].ne(check[f"{c}_objects"]).to_numpy() for c in [*SHARED, "split"]])
    reasons["object_metadata_disagreement"] = ~reasons["object_unmatched"] & shared_mismatch
    reasons["invalid_source"] = (~check.selected.eq(True) | ~check.normalized.eq(True) |
                                 ~check.ra_deg.between(0, 360, inclusive="left") |
                                 ~check.dec_deg.between(-90, 90) | ~np.isfinite(check[coord]).all(axis=1) |
                                 ~check.z.between(cfg["z_edges"][0], cfg["z_edges"][-1], inclusive="left") |
                                 check.shard.isna() | check.shard_row.lt(0) | check.sparcl_id.isna())
    reasons["repeated_shard_row"] = check.duplicated(["shard", "shard_row"], keep=False)
    reasons["repeated_sparcl_id"] = check.sparcl_id.isin(ref.loc[ref.sparcl_id.duplicated(keep=False), "sparcl_id"])
    reasons["close_sky_duplicate"] = check.targetid.isin(dup_ids)
    reasons["external_reserve"] = check.targetid.isin(ext.loc[ext.match_status.ne("redshift_disagrees"), "targetid"])
    phys = physical.set_index("targetid").reindex(check.targetid).reset_index()
    phys_present = phys.split.notna()
    reasons["physical_metadata_disagreement"] = phys_present & (
        phys.split.ne(check.split) | phys.healpix.ne(check.healpix) | phys.z.ne(check.z))
    report = pd.DataFrame(reasons)
    excluded = report.any(axis=1)
    rows = check[["targetid", "split"]].join(report)
    rows.loc[excluded].to_csv(run / "exclusions.csv", index=False)
    frame = check.loc[~excluded, [*latent.columns, *POSITION, "sparcl_id"]].copy()
    frame["z_band"] = pd.cut(frame.z, bins=cfg["z_edges"], right=False).astype(str)
    parts = []
    for i, split in enumerate(SPLITS):
        rows = frame.loc[frame.split.eq(split)]
        count = cfg["sample"][split]
        parts.append(stratified(rows, len(rows) if count == "all" else count, cfg["seed"] + i))
    sample = pd.concat(parts, ignore_index=True)
    sample["sample_order"] = sample.groupby("split").cumcount() + 1

    physical_overlap = sample.set_index("targetid").join(physical.set_index("targetid")[
        ["group_match", "group_logmstar", "group_app_mag_r"]])
    group_path = raw / "bgs-groups-dr1-v1.0.fits"
    group_audit = {"status": "local_original_unavailable"}
    if group_path.exists():
        supplement, group_audit = group_labels(group_path, physical_overlap.z)
        paths["official_bgs_groups"] = group_path
        group_sky = SkyCoord(supplement.ra.to_numpy() * u.deg, supplement.dec.to_numpy() * u.deg)
        joined = physical_overlap.loc[supplement.index]
        desi_sky = SkyCoord(joined.ra_deg.to_numpy() * u.deg, joined.dec_deg.to_numpy() * u.deg)
        sep = group_sky.separation(desi_sky).arcsec
        # Coordinate outliers are audited. Historical validation labels use the original ID/z criteria.
        group_audit["coordinate_delta_gt_1_arcsec"] = int((sep > 1).sum())
        supplement["sep_arcsec"] = sep
        physical_overlap["group_igrp"] = supplement.igrp.astype("Int64")
        physical_overlap["group_sep_arcsec"] = supplement.sep_arcsec
        val = physical_overlap.split.eq("validation")
        same_match = physical_overlap.loc[val, "group_match"].eq(True).eq(physical_overlap.loc[val].index.isin(supplement.index))
        if not same_match.all():
            raise ValueError("Official group catalog changed validation matches")
        mass = supplement.logmstar.where(supplement.logmstar.between(5, 14))
        if not np.allclose(physical_overlap.loc[val, "group_logmstar"], mass.reindex(physical_overlap.index[val]),
                           rtol=0, atol=1e-8, equal_nan=True):
            raise ValueError("Official group catalog changed validation masses")
        train = ~val
        ids = physical_overlap.index[train]
        train_match = ids.isin(supplement.index[supplement.sep_arcsec <= 1])
        physical_overlap.loc[train, "group_match"] = train_match
        eligible_ids = ids[train_match]
        physical_overlap.loc[eligible_ids, "group_logmstar"] = mass.reindex(eligible_ids)
        physical_overlap.loc[eligible_ids, "group_app_mag_r"] = supplement.app_mag_r.reindex(eligible_ids)
    sample = physical_overlap.reset_index()
    if "group_igrp" in sample:
        group_audit["group_ids_crossing_sample_splits"] = int(
            sample.dropna(subset=["group_igrp"]).groupby("group_igrp").split.nunique().gt(1).sum())
    sample["group_match"] = sample.group_match.astype("boolean")
    frozen = run / "manifest.parquet"
    if frozen.exists() and not sample.targetid.equals(pd.read_parquet(frozen, columns=["targetid"]).targetid):
        raise ValueError("Frozen manifest IDs differ. Use a new run directory.")
    atomic_parquet(sample, frozen)
    audit = {
        "sources": source_inventory(paths), "environment": environment(),
        "group_url": cfg["group_url"], "group_audit": group_audit,
        "latent_split": {str(k): int(v) for k, v in latent.split.value_counts().items()},
        "objects": len(objects), "physical_rows_development": len(physical),
        "physical_rows_missing": {s: int((check.split.eq(s) & ~phys_present).sum()) for s in SPLITS},
        "close_pairs": len(duplicates),
        "cross_split_close_pairs": int(duplicates.split.ne(duplicates.split_other).sum()),
        "external_catalog_counts": {str(k): int(v) for k, v in external.survey.value_counts().items()},
        "external_match_counts": ext.groupby(["survey", "split", "match_status"]).size().rename("n").reset_index().to_dict("records"),
        "exclusions": {s: {k: int(v) for k, v in report.loc[check.split.eq(s)].sum().items()} for s in SPLITS},
        "eligible": {s: int(frame.split.eq(s).sum()) for s in SPLITS},
        "sample": {s: int(sample.split.eq(s).sum()) for s in SPLITS},
        "labels": {s: int(sample.loc[sample.split.eq(s), "group_logmstar"].notna().sum()) for s in SPLITS},
        "test_latent_read": False,
    }
    record(run / "audit.json", audit)
    print({k: audit[k] for k in ("eligible", "sample", "labels", "external_match_counts")})


if __name__ == "__main__":
    main()
