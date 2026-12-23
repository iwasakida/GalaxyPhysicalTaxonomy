import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OBS = ["z", "aperture_r_mag", "r50_px", "continuum_snr"]


def standardizer():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())


def inverse_root(cov):
    eigen, basis = eigh(cov)
    return (basis * (np.maximum(eigen, 1e-12) ** -0.5)) @ basis.T


class RegularizedCCA:
    def __init__(self, dimensions, regularization, ridge):
        self.dimensions = dimensions
        self.regularization = regularization
        self.ridge = ridge

    def fit(self, image, spectrum):
        self.image_scale = standardizer().fit(image)
        self.spec_scale = standardizer().fit(spectrum)
        x, y = self.image_scale.transform(image), self.spec_scale.transform(spectrum)
        n = len(x) - 1
        w_x = inverse_root(x.T @ x / n + self.regularization * np.eye(x.shape[1]))
        w_y = inverse_root(y.T @ y / n + self.regularization * np.eye(y.shape[1]))
        u, _, v = np.linalg.svd(w_x @ (x.T @ y / n) @ w_y, full_matrices=False)
        self.u = w_x @ u[:, :self.dimensions]
        self.v = w_y @ v.T[:, :self.dimensions]
        self.cx_scale = StandardScaler().fit(x @ self.u)
        self.cy_scale = StandardScaler().fit(y @ self.v)
        cx, cy = self.project(image, spectrum)
        common = (cx + cy) / 2
        self.x_reconstruction = Ridge(alpha=self.ridge).fit(common, x)
        self.y_reconstruction = Ridge(alpha=self.ridge).fit(common, y)
        return self

    def project(self, image, spectrum):
        x = self.image_scale.transform(image) @ self.u
        y = self.spec_scale.transform(spectrum) @ self.v
        return self.cx_scale.transform(x), self.cy_scale.transform(y)

    def transform(self, image, spectrum):
        cx, cy = self.project(image, spectrum)
        common = (cx + cy) / 2
        x = self.image_scale.transform(image)
        y = self.spec_scale.transform(spectrum)
        reconstructed_x = self.x_reconstruction.predict(common).reshape(x.shape)
        reconstructed_y = self.y_reconstruction.predict(common).reshape(y.shape)
        return common, x - reconstructed_x, y - reconstructed_y


def readout(frame, representations, cfg):
    target = frame.group_logmstar.to_numpy(float)
    use = frame.group_match.fillna(False).to_numpy(bool) & np.isfinite(target) & (target >= 5) & (target <= 14)
    tr = frame.split.eq("train").to_numpy() & use
    val = frame.split.eq("validation").to_numpy() & use
    if tr.sum() < cfg["minimum_train_labels"] or val.sum() < cfg["minimum_validation_labels"]:
        return [], [], {}
    predictions, metrics, models = [], [], {}
    for name, features in representations.items():
        pipeline = make_pipeline(standardizer(), Ridge(alpha=cfg["ridge_alpha"]))
        pipeline.fit(features[tr], target[tr])
        pred = pipeline.predict(features[val])
        err = pred - target[val]
        predictions.append(frame.loc[val, ["targetid", "healpix", "split", "group_logmstar"]]
                           .assign(method=name, prediction=pred, residual=err))
        metrics.append(dict(method=name, n_train=int(tr.sum()), n_validation=int(val.sum()),
                            mae=float(np.abs(err).mean()), rmse=float(np.sqrt(np.mean(err ** 2)))))
        models[name] = pipeline
    return predictions, metrics, models


def retrieval(frame, image, spectrum, cfg):
    z, mag = frame.z.to_numpy(), frame.aperture_r_mag.to_numpy()
    candidates = ((np.abs(z[:, None] - z) <= cfg["retrieval_delta_z"]) &
                  (np.abs(mag[:, None] - mag) <= cfg["retrieval_delta_mag"]))
    sizes = candidates.sum(axis=1)
    eligible = sizes > 10
    if not eligible.any():
        return {"n_queries": 0, "recall_img_to_spec": None, "recall_spec_to_img": None, "chance": None}
    distance = np.sum((image[:, None, :] - spectrum[None, :, :]) ** 2, axis=-1)
    results = {}
    for name, d in (("img_to_spec", distance), ("spec_to_img", distance.T)):
        indices = np.argsort(np.where(candidates, d, np.inf), axis=1, kind="stable")[:, :10]
        hits = (indices == np.arange(len(frame))[:, None]).any(axis=1)
        results[f"recall_{name}"] = float(hits[eligible].mean())
    return dict(results, n_queries=int(eligible.sum()), chance=float(np.mean(10 / sizes[eligible])),
                median_candidates=float(np.median(sizes[eligible])))


def shuffled_pairs(frame, seed):
    mag_bin = np.floor(frame.aperture_r_mag.fillna(np.inf) / 0.8)
    groups = frame.reset_index(drop=True).groupby([frame.z_band.to_numpy(), mag_bin.to_numpy()])
    order = np.arange(len(frame))
    rng = np.random.default_rng(seed)
    for positions in groups.indices.values():
        permuted = rng.permutation(positions)
        order[permuted] = np.roll(permuted, 1)
    return order
