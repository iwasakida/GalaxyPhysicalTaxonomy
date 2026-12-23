from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from imaging import read_image
from modeling import RegularizedCCA, readout, shuffled_pairs

manifest = import_module("01_manifest")
features = import_module("03_features")
evaluate = import_module("08_evaluate")


def test_angular_matches_include_wrap_and_ambiguity():
    ref = pd.DataFrame(dict(ra_deg=[359.9999, 0.0001, 2], dec_deg=[0] * 3, targetid=[1, 2, 3],
                            z=[0.04] * 3, split=["train", "validation", "test"], healpix=[1, 2, 3]))
    ext = pd.DataFrame(dict(ra_deg=[0., 2.], dec_deg=[0., 0.], external_id=[50, 51], external_z=[.04, .06]))
    got = manifest.match_external(ref, ext, 3, .001)
    assert got.match_status.tolist() == ["ambiguous", "ambiguous", "redshift_disagrees"]
    assert manifest.close_pairs(ref, 1).tolist() == [[0, 1]]


def test_stratification_is_deterministic_and_preserves_large_ids():
    frame = pd.DataFrame({"targetid": np.arange(2**54, 2**54 + 40), "bgs_class": ["bright"] * 30 + ["faint"] * 10,
                          "z_band": ["low", "high"] * 20})
    a = manifest.stratified(frame, 16, 42)
    b = manifest.stratified(frame.iloc[::-1], 16, 42)
    assert a.targetid.tolist() == b.targetid.tolist()
    assert a.bgs_class.value_counts().to_dict() == {"bright": 12, "faint": 4}
    assert a.targetid.dtype == np.int64


def test_wcs_rejects_wrong_centers_and_missing_band(tmp_path):
    header = fits.Header({"BAND0": "g", "BAND1": "r", "BAND2": "z", "VERSION": "DR9",
                          "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 8.5, "CRPIX2": 8.5,
                          "CRVAL1": 123., "CRVAL2": 12., "CD1_1": -.262 / 3600, "CD2_2": .262 / 3600})
    settings = {"size": 16, "bands": "grz", "pixscale": .262, "max_bad_fraction": .03,
                "max_center_offset_px": .25, "layer": "ls-dr9"}
    row = pd.Series({"ra_deg": 123., "dec_deg": 12.})
    image = np.ones((3, 16, 16), np.float32)
    file = tmp_path / "mock.fits"
    fits.writeto(file, image, header)
    _, _, quality = read_image(file, row, settings)
    assert quality["wcs_offset_px"] < 1e-5
    with pytest.raises(ValueError, match="center"):
        read_image(file, pd.Series({"ra_deg": 123.0002, "dec_deg": 12.}), settings)
    image[0] = 0
    fits.writeto(file, image, header, overwrite=True)
    with pytest.raises(ValueError, match="Missing"):
        read_image(file, row, settings)


def test_mask_pooling_preserves_constants():
    image = np.ones((1, 3, 8, 8)) * np.arange(1, 4)[None, :, None, None]
    valid = np.ones_like(image, dtype=bool)
    valid[:, :, :2, :2] = False
    pooled, pooled_mask = features.block_pool(image, valid, 2)
    np.testing.assert_allclose(pooled[0, :, 1, 1], [1, 2, 3])
    assert not pooled_mask[0, :, 0, 0].any()


def test_cca_retrieves_paired_signal_and_permutation_preserves_strata():
    rng = np.random.default_rng(42)
    signal = rng.normal(size=(100, 2))
    x, y = signal @ rng.normal(size=(2, 6)), signal @ rng.normal(size=(2, 4))
    model = RegularizedCCA(2, .1, 1).fit(x[:70], y[:70])
    cx, cy = model.project(x[70:], y[70:])
    assert np.mean((cx - cy) ** 2) < .02
    frame = pd.DataFrame({"z_band": ["low"] * 50 + ["high"] * 50, "aperture_r_mag": [17.] * 100})
    order = shuffled_pairs(frame, 43)
    assert np.all(order != np.arange(100))
    assert np.array_equal(frame.z_band.to_numpy()[order], frame.z_band.to_numpy())


def test_readout_uses_identical_held_out_ids():
    frame = pd.DataFrame(dict(targetid=np.arange(18), split=["train"] * 12 + ["validation"] * 6,
                              group_logmstar=np.linspace(9, 11, 18), group_match=True, healpix=2))
    frame.loc[14, "group_match"] = False
    features = np.arange(len(frame))[:, None]
    predictions, metrics, _ = readout(frame, {"a": features, "b": -features},
                                      {"minimum_train_labels": 4, "minimum_validation_labels": 4, "ridge_alpha": 1})
    assert predictions[0].targetid.tolist() == predictions[1].targetid.tolist() == [12, 13, 15, 16, 17]
    assert metrics[0]["mae"] == pytest.approx(metrics[1]["mae"])


def test_hi_limit_and_paired_loss():
    frame = pd.DataFrame(dict(HIsrc=[4, 4, 1, 1], HI_FLAG=[99, 99, 1, 1], lgGF=[-2, -1, -1, -1],
                              HIconf_flag=[-99, -99, 0, 1]))
    assert evaluate.hi_labels(frame, .05).tolist() == ["negative", "censored", "positive", "bad"]
    low, high = evaluate.paired_brier_bounds(np.array([0, np.nan]), np.array([.7, .7]), np.array([.2, .2]))
    np.testing.assert_allclose(low, [.45, -.55])
    np.testing.assert_allclose(high, [.45, .45])


def test_annular_identity_and_color_ratio():
    ablation = import_module("07_ablation")
    rng = np.random.default_rng(11)
    flux = rng.uniform(1, 2, size=(20, 20))
    linear = flux[None] * np.array([1, 2, 3])[:, None, None]
    valid = np.ones_like(linear, dtype=bool)
    reconstructed, mask, ring = ablation.warp(linear, valid, 9.5, 9.5, .7, .4, [0, 0, 0], [4, 8])
    np.testing.assert_allclose(reconstructed[mask], linear[mask], atol=1e-12)
    changed, mask, ring = ablation.warp(linear, valid, 9.5, 9.5, .7, .4, [.5, -.5, 0], [4, 8])
    quality = ablation.diagnostic(linear, valid, changed, mask, ring)
    np.testing.assert_allclose([m["delta_gr_mag"] for m in quality], 0, atol=1e-12)


def test_cca_single_column_residual_cannot_broadcast():
    x = np.arange(40, dtype=float).reshape(-1, 1)
    y = np.column_stack([x[:, 0], x[:, 0] ** .5])
    model = RegularizedCCA(1, .2, 10).fit(x, y)
    common, image, spectrum = model.transform(x, y)
    assert common.shape == image.shape == x.shape
    assert spectrum.shape == y.shape


def test_scale_queue_fixes_validation_ids_and_grows_training_prefix():
    scale = import_module("09_acquire_scale")
    roster = pd.DataFrame({"targetid": np.arange(2**54, 2**54 + 12, dtype=np.int64),
                           "split": ["train"] * 8 + ["validation"] * 4,
                           "sample_order": [*range(1, 9), *range(1, 5)]}).iloc[::-1]
    small = scale.queue(roster, 2, 3, False)
    large = scale.queue(roster, 2, 7, False)
    assert small.targetid.tolist() == large.targetid.iloc[:len(small)].tolist()
    assert small.split.tolist() == ["validation", "validation", "train", "train", "train"]
    assert large.targetid.dtype == np.int64


def test_manga_spatial_blocks_join_groups_across_sky_cells():
    manga = import_module("12_manga_comparison")
    frame = pd.DataFrame({"parent_healpix": [1, 1, 2, 3, 4],
                          "igrp": pd.array([10, 20, 20, None, None], dtype="Int64")})
    blocks = manga.merge_sky_group(frame)
    assert blocks[0] == blocks[1] == blocks[2]
    assert len(set(blocks)) == 3


def test_cca_size_gain_is_paired_by_id_and_block():
    compare = import_module("15_cca_size_comparison")
    base = pd.DataFrame({
        "targetid": np.array([2**54 + 1, 2**54 + 3] * 2, dtype=np.int64),
        "healpix": [4, 5, 4, 5],
        "y": [1., 2., 1., 2.],
        "method": ["D_concat", "D_concat", "E_cca_residual", "E_cca_residual"],
        "prediction": [1.4, 2.6, 1.2, 2.3],
    })
    gains = compare.get_gains(base.iloc[::-1], "healpix", "y")
    np.testing.assert_allclose(gains.gain, [.2, .3])
    incomplete = base.iloc[:-1]
    with pytest.raises(ValueError, match="Incomplete"):
        compare.get_gains(incomplete, "healpix", "y")
    changed = base.assign(healpix=[4, 6, 4, 6])
    with pytest.raises(ValueError, match="blocks"):
        compare.summarize([("test", "healpix", "y", {1024: base, 2048: changed})],
                          {"seed": 42, "evaluation": {"bootstrap": 5}})


def test_database_image_retries_preserve_valid_rows_and_exact_ids():
    import sqlite3
    import pyarrow as pa

    database = import_module("16_database")
    target = 2**54 + 3
    schema = pa.schema([("targetid", pa.int64()), ("status", pa.string()), ("sha256", pa.string())])
    with sqlite3.connect(":memory:") as db:
        database.make_table(db, "images", schema, ("targetid",))
        for status, sha in (("failed", None), ("ok", "verified"), ("failed", None)):
            row = pa.RecordBatch.from_pylist([{"targetid": target, "status": status, "sha256": sha}], schema)
            database.install_rows(db, "images", schema, [row], images=True)
        assert db.execute("SELECT targetid, status, sha256 FROM images").fetchall() == [(target, "ok", "verified")]


def test_shared_private_v2_shapes_and_loss():
    import torch

    v2 = import_module("18_improved_multimodal")
    torch.manual_seed(0)
    model = v2.SharedPrivateNetV2(img_feat_dim=38, spec_dim=6, common_dim=4, private_dim=4, use_cnn=True)
    img_f = torch.randn(16, 38)
    spec = torch.randn(16, 6)
    pix = torch.randn(16, 3, 32, 32)
    msk = torch.ones(16, 3, 32, 32, dtype=torch.bool)
    ci, ui, cs, us = model(img_f, spec, pix, msk)
    assert ci.shape == cs.shape == (16, 4)
    assert ui.shape == us.shape == (16, 4)
    total, terms = v2.compute_losses(model, img_f, spec, pix, msk)
    assert torch.isfinite(total) and torch.isfinite(terms).all()
