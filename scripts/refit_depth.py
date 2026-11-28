"""Retrospective V6 depth fits and preregistered finite-population diagnostics."""
import argparse
import json
import math
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.special import ndtri, log_ndtr

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.information_measurement import digest


def exact(v):
    s=np.sqrt(v)
    return np.log(50.)+log_ndtr(s-ndtri(.99))-log_ndtr(-s)


def fit(x,y,xt,model):
    if model=="exact_v=cL":
        def residual(a):
            return exact(np.exp(a[0])*x)-y
        c=np.exp(least_squares(residual,[0.],bounds=(-30,15)).x[0])
        return exact(c*xt),[float(c)]
    tf={"linear":lambda d:d,"square_root":np.sqrt,"log_depth":np.log,
        "constant":lambda d:np.zeros_like(d)}[model]
    def design(d):
        return np.column_stack([np.ones(len(d)),tf(d)]) if model!="constant" else np.ones((len(d),1))
    coef=np.linalg.lstsq(design(x),y,rcond=None)[0]
    return design(xt)@coef,coef.tolist()


def refits():
    result={}
    for path in sorted((ROOT/"experiments/v6_0_depth_mechanism").glob("*.json")):
        data=json.loads(path.read_text())
        if "depths" not in data["config"]:
            continue
        groups=defaultdict(list)
        for i,r in enumerate(data["per_run"]):
            for mode in (["trained","untrained"] if "trained" in r else [r.get("activation","original")]):
                sub=r[mode] if mode in ("trained","untrained") else r
                nz=sub.get("fim_nonzero_count")
                status="zero_count_unknown" if nz is None else (
                    "positive_over_zero" if r["n_params"]-nz>=max(1,r["n_params"]//2) else "finite")
                groups[mode].append((r["depth"],math.log(sub["tier_ratio"]),sub["log_var"],status,i))
        for mode,rows in groups.items():
            for scope in ("stored","exclude_known_zero_bottom"):
                usable=[r for r in rows if scope=="stored" or r[3]!="positive_over_zero"]
                depths=sorted({r[0] for r in usable})
                x=np.array(depths,dtype=float)
                means=lambda index: np.array([np.mean([r[index] for r in usable if r[0]==d]) for d in depths])
                y=means(1)
                models={}
                for name in ("constant","square_root","linear","log_depth","exact_v=cL"):
                    pred,coef=fit(x,y,x,name)
                    held=[]
                    for i in range(len(x)):
                        keep=np.arange(len(x))!=i
                        held.append(float(fit(x[keep],y[keep],x[i:i+1],name)[0][0]))
                    models[name]=dict(coef=coef,rmse=float(np.mean((pred-y)**2)**.5),
                                      leave_depth_out_rmse=float(np.mean((held-y)**2)**.5))
                plugin=[np.mean([exact(r[2]) for r in usable if r[0]==d]) for d in depths]
                result[f"{path.stem}/{mode}/{scope}"]=dict(source_sha256=digest(path),depths=depths,
                    depth_mean_log_ratio=y.tolist(),n=len(usable),models=models,
                    known_zero_bottom_indices=[r[4] for r in rows if r[3]=="positive_over_zero"],
                    unknown_zero_count=sum(r[3]=="zero_count_unknown" for r in usable),
                    plugin_measured_positive_variance_rmse=float(np.mean((plugin-y)**2)**.5))
    return result


def diagnostics():
    quadrature={}
    for v in (.01,1.,4.,16.):
        # Integrate exp(s*z) against the standard normal directly; truncate at
        # 40 sd where the omitted tails are negligible for s <= 4.
        def integrand(z):
            return math.exp(math.sqrt(v)*z-z*z/2)/math.sqrt(2*math.pi)
        val=math.log(50*quad(integrand,ndtri(.99),40,epsabs=1e-14)[0]/quad(integrand,-40,0,epsabs=1e-14)[0])
        assert abs(val-exact(v))<1e-10
        quadrature[v]=val
    finite={}
    for n in (100,1000,10000):
        for v in (.01,1,4,16,64):
            errors=[]
            for seed in range(32):
                a=np.sort(np.exp(np.sqrt(v)*np.random.default_rng(seed).standard_normal(n)))
                errors.append(float(np.log(a[-(n//100):].mean()/a[:n//2].mean())-exact(v)))
            finite[f"n={n},v={v}"]=dict(median=float(np.median(errors)),range=[min(errors),max(errors)],errors=errors)
    return dict(quadrature=quadrature,finite_iid=finite,depth_fits=refits())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    with p.parse_args().out.open("x") as f:
        json.dump(diagnostics(),f,indent=2,allow_nan=False)
        f.write("\n")
