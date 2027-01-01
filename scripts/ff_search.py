"""FIREFLY 1.0.1 search, vectorized for the minimum only. No posterior."""

import numpy as np


def clip(r):
    mask = np.ones_like(r, dtype=bool)
    for _ in range(r.shape[1]):
        mean = np.mean(r, axis=1, where=mask, keepdims=True)
        radius = 3 * np.std(r, axis=1, where=mask, keepdims=True)
        m = mask & (r >= mean - radius) & (r <= mean + radius)
        if np.array_equal(mask, m):
            break
        mask = m
    return np.sum(r * r, axis=1, where=mask), (r > mean - radius) & (r < mean + radius)


def search(wave, y, err, models, s):
    r = (models - y) / err
    n = len(r)
    chi, masks = clip(r)
    good = r[:, masks[chi.argmin()]]
    gram = good @ good.T
    w = np.eye(n)
    b = np.zeros(n, dtype=int)
    wg = gram
    ss = np.diag(gram)
    for k in range(1, 11):
        test = (k * k * ss[:, None] + 2 * k * wg + np.diag(gram)) / (k + 1) ** 2
        i, j = np.nonzero(test < chi.min() - np.log(len(y)))
        if not len(i):
            break
        if len(i) > getattr(s, "branch_limit", 50000):
            # Bound memory on extreme branches. Log the exact affected pairs.
            print("bounded", s.case, n, k, len(i), flush=True)
            keep = np.argsort(test[i, j], kind="stable")[:5000]
            i, j = i[keep], j[keep]
        new = w[i] * k
        new[np.arange(len(i)), j] += 1
        new /= k + 1
        w = np.vstack((w, new))
        wg = np.vstack((wg, new @ gram))
        chi = np.r_[chi, test[i, j]]
        ss = np.r_[ss, test[i, j]]
        b = np.r_[b, np.full(len(i), k)]
    else:
        print("limit", s.case, n, flush=True)
    idx = chi.argmin()
    best, score, branch = w[idx], chi[idx], b[idx]
    q = np.array([1e-7, 1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0])
    mixed_ss = ss
    mixed_wg = wg
    for i in np.argsort(chi)[:10]:
        test = (
            mixed_ss[i] + 2 * (mixed_wg @ w[i])[:, None] * q + mixed_ss[:, None] * q * q
        ) / (1 + q) ** 2
        if b[i] == 0:
            # 1.0.1 re-clips mixtures of two branch-zero fits.
            for start in range(0, n, 40):
                rows = slice(start, min(start + 40, n))
                mix = (r[i] + r[rows, None, :] * q[:, None]) / (1 + q[:, None])
                val, last_masks = clip(mix.reshape(-1, len(y)))
                test[rows] = val.reshape(-1, len(q))
            # The original global clipped_arr persists after branch-zero mixtures.
            newgood = r[:, last_masks[-1]]
            mixed_wg = w @ (newgood @ newgood.T)
            mixed_ss = np.einsum("ij,ij->i", w, mixed_wg)
            test[n:] = (
                mixed_ss[i]
                + 2 * (mixed_wg[n:] @ w[i])[:, None] * q
                + mixed_ss[n:, None] * q * q
            ) / (1 + q) ** 2
        j, l = np.unravel_index(test.argmin(), test.shape)
        if test[j, l] < score:
            best = (w[i] + q[l] * w[j]) / (1 + q[l])
            score = test[j, l]
            branch = b[i] + b[j]
    return best[None, :], np.array([score]), np.array([branch])
