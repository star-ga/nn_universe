"""Independent second implementation of three 2026-11-28 results (2026-11-28 research notes, §3.1, §4, §6).

Written without importing or reading the 2026-11-28 implementations' code paths.
Reads only the recorded observation rows. Writes one JSON result file.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROWS = Path(__file__).resolve().parents[2] / "experiments/v5_0_dichotomy_stats/v5_observed_thresholds.json"


def panel_statistics():
    rows = json.loads(ROWS.read_text())["rows"]
    deep = [r["stored_ratio"] for r in rows if r["group"] == "deep"]
    ctrl = [r["stored_ratio"] for r in rows if r["group"] == "control"]
    u = sum((x > y) + 0.5 * (x == y) for x in deep for y in ctrl)
    return dict(n_deep=len(deep), n_control=len(ctrl), U=u, auc=u / (len(deep) * len(ctrl)),
                deep_above_100=sum(x > 100 for x in deep), control_above_100=sum(y > 100 for y in ctrl),
                deep_min=min(deep), control_max=max(ctrl))


def chain(L, b):
    """Binary chain, X_0 = 0, P(X_i = 1 | x) = sigmoid(logit(1/4 + x/2) + b_i); exact enumeration."""
    base = math.log(1 / 3)
    out = []
    for xs in itertools.product([0, 1], repeat=L):
        prev, p, g = 0, 1.0, np.zeros(L)
        for i, x in enumerate(xs):
            q = 1 / (1 + math.exp(-((base if prev == 0 else -base) + b[i])))
            p *= q if x else 1 - q
            g[i] = x - q
            prev = x
        out.append((xs, p, g))
    return out


def boundary_model(max_len=6, h=1e-6):
    res = {}
    for L in range(1, max_len + 1):
        full = sum(p * np.outer(g, g) for _, p, g in chain(L, np.zeros(L)))
        end = lambda b: sum(p for xs, p, _ in chain(L, b) if xs[-1] == 1)
        grad = np.array([(end(np.eye(L)[i] * h) - end(-np.eye(L)[i] * h)) / (2 * h) for i in range(L)])
        m = end(np.zeros(L))
        obs = np.outer(grad, grad) / (m * (1 - m))
        res[L] = dict(full_equals_3_16_identity=bool(np.allclose(full, 3 / 16 * np.eye(L))),
                      endpoint_rank=int(np.linalg.matrix_rank(obs, tol=1e-9)),
                      full_minus_observed_psd=bool(np.linalg.eigvalsh(full - obs).min() > -1e-9),
                      control_wrong_constant_rejected=not np.allclose(full, 1 / 4 * np.eye(L)))
    return res


def lognormal_scaling(q=0.01):
    """T = mean of top q / mean of bottom q for X = exp(sigma Z); exact: log T = logPhi(s-a) - logPhi(-a-s)."""
    a = norm.ppf(1 - q)
    out = []
    for s in [0.1, 0.2, 1, 4, 16, 64, 256]:
        lt = float(norm.logcdf(s - a) - norm.logcdf(-a - s))
        out.append(dict(sigma=s, log_T=lt, log_T_over_sqrt_v=lt / s, log_T_over_half_v=lt / (s * s / 2)))
    return dict(definition="top-q mean over bottom-q mean, q=0.01, X lognormal", rows=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    result = dict(scope="independent second implementation; not a proof",
                  panel=panel_statistics(), boundary=boundary_model(), lognormal=lognormal_scaling())
    with ap.parse_args().out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
