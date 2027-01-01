"""Independent count, sign, closure and manifest checks on the frozen outputs."""

import ast
import hashlib
import json
import platform
from pathlib import Path

import astropy
import numpy as np
import pandas as pd
import scipy

out = Path(__file__).resolve().parents[1] / "runs/scale-v1/ff_uv_ir"


def read(name):
    return pd.read_csv(out / (name + ".csv"))


def main():
    images = read("downloads")
    assert len(images) == 1068 and images.status.eq("ok").all()
    assert images.groupby("mangaid").layer.nunique().eq(3).all()
    for row in images.itertuples():
        p = out / "images" / f"{row.plateifu}_{row.layer}.fits"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row.sha256
    d = read("cases_356")
    assert set(images.mangaid) == set(d.mangaid) and len(d) == 356
    assert (d.miles_equal * d.mastar_equal < 0).all()
    assert set(d.query("effective_radius_arcsec>=8").plateifu) <= set(
        read("balmer").plateifu
    )
    assert d.joint.sum() == 28 and d.sf.sum() == 188
    assert (d.joint_flag == "both").sum() == 12
    for (sample, target), t in read("predictions").groupby(["sample", "target"]):
        for r in (
            read("prediction_scores")
            .query("sample==@sample and target==@target")
            .itertuples()
        ):
            assert r.n == len(t)
            np.testing.assert_allclose(abs(t[r.inputs] - t.truth).mean(), r.mae)
    log = (out / "expanded.log").read_text().splitlines()
    retry = {
        ast.literal_eval(line[8 : line.index(")") + 1])[:3]
        for line in log
        if line.startswith("bounded ")
    }
    actual = set(
        read("retry")[["mangaid", "source", "true"]].itertuples(index=False, name=None)
    )
    assert actual == retry and not any(
        line.startswith("bounded ")
        for line in (out / "serial.log").read_text().splitlines()
    )
    result = {
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "astropy": astropy.__version__,
        },
        "images": len(images),
        "cases": len(d),
        "serial_pairs": len(retry),
        "iteration_limits": sum(line.startswith("limit ") for line in log),
    }
    for prefix, source in [("", "paired"), ("expanded_", "expanded_final")]:
        t = read(source)
        assert set(t.mangaid) == set(d.mangaid) and len(t) == 7120
        assert t.groupby(["mangaid", "source", "true"]).side.nunique().eq(2).all()
        m = read(prefix + "metrics")
        u = t.pivot(
            index=["mangaid", "source", "true"],
            columns="side",
            values=["miles_free", "miles_known", "mastar_free", "mastar_known"],
        )
        delta = (
            u.xs("outer", level=1, axis=1) - u.xs("inner", level=1, axis=1)
        ).reset_index()
        summary = {}
        for mode in ["free", "known"]:
            for c in [-1, 0.03, 0.1, 0]:
                g = delta[delta.true.ne(0) if c == -1 else delta.true.abs().eq(c)]
                a = g["miles_" + mode]
                b = g["mastar_" + mode]
                values = {"opposite": a * b < 0}
                for label, v in [("miles", a), ("mastar", b)]:
                    values[label + "_mae"] = abs(v - g.true)
                    if c == 0:
                        values[label + "_false"] = v.abs() > 0.03
                    else:
                        values[label + "_correct"] = v * g.true > 0
                for key, array in values.items():
                    k = key + "_" + mode
                    entry = m[
                        (m.source == "both")
                        & (m.metric == k)
                        & (m.abs_true_minus1_pooled == c)
                    ]
                    assert len(entry) == 1 and entry.pairs.iloc[0] == len(g)
                    np.testing.assert_allclose(entry["mean"].iloc[0], array.mean())
                    if c == -1:
                        summary[k] = float(array.mean())
        result[source] = summary
    flagged = {
        ast.literal_eval(line[6 : line.index(")") + 1])[0]
        for line in log
        if line.startswith("limit ")
    }
    eligible = delta[(delta.true != 0) & ~delta.mangaid.isin(flagged)]
    result["exclude_limit_galaxies"] = {
        "n": len(eligible),
        "galaxies": eligible.mangaid.nunique(),
    }
    for mode in ["free", "known"]:
        a, b = eligible["miles_" + mode], eligible["mastar_" + mode]
        result["exclude_limit_galaxies"][mode] = {
            "miles": float((a * eligible.true > 0).mean()),
            "mastar": float((b * eligible.true > 0).mean()),
            "opposite": float((a * b < 0).mean()),
        }
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print("All checks passed")


if __name__ == "__main__":
    main()
