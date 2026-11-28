#!/usr/bin/env python3
"""CPU-only mathematical reference controls; not a physics proof."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr, ndtri
from scipy.optimize import brentq
from scipy.linalg import eigvalsh

def log_tier(v, a=.99, b=.5):
    if not (math.isfinite(v) and v >= 0 and 0 < b < a < 1):
        raise ValueError("invalid variance or quantiles")
    s = math.sqrt(v)
    return float(math.log(b/(1-a)) + log_ndtr(s-ndtri(a)) - log_ndtr(ndtri(b)-s))

def mixture_ratio(m, v=1.0):
    # Equal mixture of two log-means; equivalent to four equal components.
    s = math.sqrt(v)
    means = np.array([0., m])
    from scipy.special import ndtr, logsumexp
    def quantile(p):
        return brentq(lambda x: np.mean(ndtr((x-means)/s))-p, -40*s, m+40*s)
    lo, hi = quantile(.5), quantile(.99)
    upper = logsumexp(means+v/2+log_ndtr((means+v-hi)/s))-math.log(2)-math.log(.01)
    lower = logsumexp(means+v/2+log_ndtr((lo-means-v)/s))-math.log(2)-math.log(.5)
    return float(upper-lower)

def run():
    vs=[.01,1.,4.,16.,64.,256.]
    expected=[.34502119569944956,3.371007695984172,6.7065625184556055,14.223879710501663,38.92546015835346,135.60741907918788]
    actual=[log_tier(v) for v in vs]
    z=ndtri(.99)
    slope=math.exp(-z*z/2)/math.sqrt(2*math.pi)/.01+math.sqrt(2/math.pi)
    small=log_tier(1e-8)/1e-4
    large=log_tier(1e6)/1e6
    mixture=[mixture_ratio(m) for m in [0.,10.,30.]]
    # Gaussian location model in two coordinate systems.
    f=np.eye(100)
    d=np.diag([1.]*99+[100.])
    f2=d.T@f@d
    g2=d.T@f@d
    checks={
      "reference_values":bool(np.allclose(actual,expected,rtol=1e-12,atol=1e-12)),
      "small_variance":abs(small-slope)<.001,
      "large_variance":abs(large-.5)<.001,
      "mixture_counterexample":mixture[2]-mixture[0]>20,
      "coordinate_counterexample":float(f2[-1,-1]/f2[0,0])==10000.,
      "generalized_spectrum":bool(np.allclose(eigvalsh(f2,g2),np.ones(100)))
    }
    return {"scope":"mathematical_reference_controls_only","variance":vs,"log_tier":actual,"small_variance_slope":small,"large_variance_ratio":large,"mixture_log_ratios":mixture,"checks":checks}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    result=run()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(result,indent=2))
    return 0 if all(result["checks"].values()) else 1
if __name__=="__main__":
    raise SystemExit(main())
