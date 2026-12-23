"""Same-ID A–E ridge comparison and a stratified pairing negative control."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from common import atomic_parquet, context, pcs, record
from modeling import OBS, RegularizedCCA, readout, retrieval, shuffled_pairs, standardizer


def options(parser):
    parser.add_argument("--spectral-seed", type=int, choices=(20261218, 20261219))


def main():
    args, cfg, run, _ = context(options)
    seed = args.spectral_seed or cfg["spectral_seed"]
    out = run if seed == cfg["spectral_seed"] else run / f"spectral-{seed}"
    out.mkdir(exist_ok=True)
    data = pd.read_parquet(run / "features.parquet")
    tr = data.split.eq("train").to_numpy()
    va = data.split.eq("validation").to_numpy()
    image_columns = [c for c in data if c.startswith(("ann_", "color_", "c_", "asym_", "img_pc"))]
    img = data[image_columns].to_numpy()
    spec = data[pcs(seed)].to_numpy()
    obs = data[OBS].to_numpy()
    b = cfg["baseline"]
    model = RegularizedCCA(b["cca_components"], b["cca_regularization"], b["ridge_alpha"]).fit(img[tr], spec[tr])
    cx, cy = model.project(img, spec)
    common, rx, ry = model.transform(img, spec)
    joint = np.column_stack([img, spec])
    joint_scale = standardizer().fit(joint[tr])
    joint_scaled = joint_scale.transform(joint)
    compressed = PCA(n_components=b["cca_components"], random_state=cfg["seed"]).fit(joint_scaled[tr])
    representations = {
        "A_observing": obs,
        "B_image": np.column_stack([obs, img]),
        "C_spectrum": np.column_stack([obs, spec]),
        "D_concat": np.column_stack([obs, img, spec]),
        "E_cca_residual": np.column_stack([obs, common, rx, ry]),
        "D_pca2": np.column_stack([obs, compressed.transform(joint_scaled)]),
        "E_common": np.column_stack([obs, common]),
    }
    predictions, metrics, models = readout(data, representations, b)
    coordinates = data[["targetid", "split"]].copy()
    for prefix, values in (("common", common), ("img_common", cx), ("spec_common", cy),
                           ("img_residual", rx), ("spec_residual", ry)):
        for i, vec in enumerate(values.T, start=1):
            coordinates[f"{prefix}_{i}"] = vec
    atomic_parquet(coordinates, out / "cca_coordinates.parquet")
    negative = []
    for j in range(b["permutations"]):
        order = shuffled_pairs(data.loc[tr], cfg["seed"] + j)
        shuffled = RegularizedCCA(b["cca_components"], b["cca_regularization"], b["ridge_alpha"]).fit(img[tr], spec[tr][order])
        nx, ny = shuffled.project(img[va], spec[va])
        negative.append({"permutation_seed": cfg["seed"] + j,
                         "fraction_swapped": float((order != np.arange(len(order))).mean()),
                         **retrieval(data.loc[va], nx, ny, b)})
    record(out / "baseline_summary.json", {
        "image_columns": image_columns, "spectral_seed": seed, "condition_columns": OBS,
        "paired_retrieval": retrieval(data.loc[va], cx[va], cy[va], b), "shuffled_retrieval": negative,
        "status": "ok" if metrics else "insufficient_group_mass_labels",
    })
    joblib.dump({"cca": model, "joint_scaler": joint_scale, "joint_pca": compressed,
                 "readouts": models, "image_columns": image_columns, "spectral_seed": seed}, out / "baseline_models.joblib")
    if not metrics:
        print("CCA fitted; insufficient matched mass labels for readout")
        return
    table = pd.concat(predictions, ignore_index=True)
    identifiers = table.groupby("method").targetid.apply(tuple)
    if identifiers.nunique() != 1:
        raise ValueError("Readout evaluation IDs differ")
    atomic_parquet(table, out / "predictions.parquet")
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(representations)
    ax.boxplot([table.loc[table.method.eq(name), "residual"] for name in labels], tick_labels=labels)
    ax.axhline(0, color="0.5", lw=1)
    ax.set(ylabel="Predicted − catalog log stellar mass (dex)", title="DESI development validation")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out / "residuals.png", dpi=160)
    plt.close(fig)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
