"""Fixed-coordinate summaries of a declared nonnegative per-parameter observable."""
import hashlib
import json
from pathlib import Path

import numpy as np


def measure(values, top_pct=1.0, bottom_pct=50.0):
    """Use floor counts (minimum one), including all zeros. Require disjoint tiers."""
    x = np.asarray(values)
    fields = dict(tier_status="invalid_numerical_result", t1_t3=None,
                  tier1_mean=None, tier3_mean=None, n_params=int(x.size),
                  n_zero=None, gini=None, effective_rank_n=None, top_1pct_mass=None)
    if (x.ndim != 1 or x.size < 2 or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or np.any(x < 0)
            or not 0 < top_pct <= 100 or not 0 < bottom_pct <= 100):
        return fields
    k = max(1, int(x.size * top_pct / 100))
    b = max(1, int(x.size * bottom_pct / 100))
    if k + b > x.size:
        return fields
    a = np.sort(x.astype(np.float64))
    fields.update(n_zero=int(np.count_nonzero(a == 0)), top_count=k, bottom_count=b)
    if a[-1] == 0:
        fields.update(tier_status="all_zero", tier1_mean=0.0, tier3_mean=0.0)
        return fields
    # Use a separate scale in each tail. Scaling the whole vector can erase
    # small, positive denominators. Keep intermediate means in extended precision.
    hi = np.mean(a[-k:], dtype=np.longdouble)
    lo = np.mean(a[:b], dtype=np.longdouble)
    scaled = a / a[-1]
    total = scaled.sum()
    fields.update(tier1_mean=float(hi), tier3_mean=float(lo),
                  gini=float((len(a) + 1 - 2 * np.cumsum(scaled).sum() / total) / len(a)),
                  effective_rank_n=float(total ** 2 / np.dot(scaled, scaled) / len(a)),
                  top_1pct_mass=float(scaled[-max(1, len(a)//100):].sum()/total))
    if lo == 0:
        fields["tier_status"] = "positive_over_zero"
    elif float(lo) > 0 and hi / lo <= np.finfo(np.float64).max:
        fields.update(tier_status="finite", t1_t3=float(hi / lo))
    return fields


def finite_tiers(values, top_pct=1., bottom_pct=50.):
    """Adapter for legacy scripts whose scalar/aggregate schema requires finite ratios."""
    row = measure(values, top_pct, bottom_pct)
    if row["tier_status"] != "finite":
        raise ValueError("legacy finite-ratio schema cannot encode " + row["tier_status"])
    return row["tier1_mean"], row["tier3_mean"], row["t1_t3"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest_stream(stream)


def _digest_stream(stream):
    sha = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(chunk)
    return sha.hexdigest()


def save_measurement(path, raw_path, values, metadata):
    """Publish a summary only after writing the raw array; refuse to overwrite evidence."""
    path, raw_path = Path(path), Path(raw_path)
    if path.exists() or raw_path.exists() or path.resolve() == raw_path.resolve():
        raise FileExistsError("use fresh distinct output paths")
    for p in (path, raw_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    result = {**metadata, **measure(values), "raw_dtype": str(values.dtype),
              "raw_fim_path": str(raw_path.resolve()), "schema_version": "cpu-audit-v1"}
    with raw_path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)
    result["raw_sha256"] = digest(raw_path)
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result
