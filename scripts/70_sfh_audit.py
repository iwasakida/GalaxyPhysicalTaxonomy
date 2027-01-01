"""Robustness and internal consistency checks for the paper."""

import ast
import json
from importlib import import_module

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

s = import_module("68_sfh_scores")
out = s.out


def main():
    d = pd.read_csv(out / "predictions.csv")
    v = pd.read_csv(out / "sample.csv",float_precision="round_trip")
    assert v.mangaid.is_unique and set(v.mangaid) == set(d.mangaid)
    warnings = (out / "run.log").read_text().splitlines()
    assert not any(a.startswith("bounded") for a in warnings)
    flagged = {
        ast.literal_eval(a[6 : a.index(")") + 1])[0]
        for a in warnings
        if a.startswith("limit ")
    }
    d = d.merge(
        v[["mangaid", "snr_outer", "sigma", "ba", "z"]], on="mangaid", validate="m:1"
    )
    assert (abs(d.dispersion - d.sigma) <= 5).all()
    ref = pd.read_csv(out / "reference.csv")
    rec = pd.read_csv(out / "recovered.csv")
    keys = ["mangaid", "source", "side"]
    a = rec.set_index(keys).loc[ref.set_index(keys).index]
    diff = (a.iloc[:, -8:] - ref.set_index(keys).iloc[:, -8:]).abs().max().max()
    print("max abs difference", diff)
    rows = []
    for name, g in [
        ("all", d),
        ("no_limits", d[~d.mangaid.isin(flagged)]),
        ("high_sn", d[d.snr_outer >= 15]),
        ("low_sn", d[d.snr_outer < 10]),
        ("fsps", d[d.source == "fsps"]),
        ("galaxev", d[d.source == "galaxev"]),
    ]:
        for mode in ["free", "known"]:
            x, y = g["miles_" + mode], g["mastar_" + mode]
            keep = (x * y > 0) & g.truth.ne(0)
            for key, mask, arr in [
                ("accepted", g.truth.ne(0), x * y > 0),
                ("accuracy", keep, x * g.truth > 0),
                ("null_accepted", g.truth.eq(0), x * y > 0),
                ("opposite", g.truth.ne(0), x * y < 0),
            ]:
                rows.append(
                    [
                        name,
                        mode,
                        key,
                        mask.sum(),
                        arr[mask].sum(),
                        *s.interval(g[mask], arr[mask]),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=["subset", "mode", "measure", "n", "count", "estimate", "lo", "hi"],
    ).to_csv(out / "checks.csv", index=False)
    # Both groups are resampled with the same block draws.
    g = d[d.truth.ne(0)].copy()
    g["flip"] = g.miles_free * g.mastar_free < 0
    a = g.groupby(["block", "group"]).flip.agg(["sum", "size"]).unstack(fill_value=0)
    n = len(a)
    w = np.random.default_rng(921).multinomial(n, np.full(n, 1 / n), 2000)

    def rate(label):
        return w @ a["sum", label].values / (w @ a["size", label].values)

    ci = np.quantile(rate("reversal") - rate("agreement"), [0.025, 0.975])
    gaps = g.groupby("group").flip.mean()
    gap = gaps.reversal - gaps.agreement
    for fold in range(5):
        train = d[d.fold != fold]
        assert not set(train.block) & set(d[d.fold == fold].block)
        for mode in ["free", "known"]:
            assert np.isinf(s.choose(train, mode)) and np.isinf(d["cut_" + mode]).all()
    result = {
        "galaxies": len(v),
        "blocks": v.block.nunique(),
        "flagged": sorted(flagged),
        "reference_spectra": len(ref),
        "max_abs_difference": float(diff),
        "gap": float(gap),
        "lo": float(ci[0]),
        "hi": float(ci[1]),
    }
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
