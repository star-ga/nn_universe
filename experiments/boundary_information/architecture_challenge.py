"""Prospective Gaussian-regression Fisher challenge, integrated exactly over labels."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.information_measurement import measure


def haar(rng, n):
    q,r = np.linalg.qr(rng.normal(size=(n,n)))
    return q*np.sign(np.diag(r))


def conditional_diagonal(x, weights):
    # For coefficient (a,b) of W_i, J[:,a,b]=post[:,a]*hidden[b].
    activations = []
    for w in weights:
        activations.append(np.mean(x*x,axis=0))
        x = x @ w.T
    post = np.eye(weights[-1].shape[0])
    result = []
    for w,activation in zip(reversed(weights), reversed(activations)):
        result.append(np.outer(np.sum(post*post,axis=0),activation).ravel())
        post = post @ w
    return np.concatenate(result[::-1])


def run():
    rows=[]
    for seed in range(4301,4306):
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(256,16))
        for family,inputs,weights in (
                ("deep_orthogonal", x,[haar(rng,16) for _ in range(4)]),
                ("shallow_anisotropic",x*np.array([20]+[1]*15),[np.eye(16)])):
            m=measure(conditional_diagonal(inputs,weights))
            rows.append(dict(seed=seed,family=family,classified_deep=m["t1_t3"]>100,**m))
    return rows


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    with p.parse_args().out.open("x") as f:
        json.dump(run(),f,indent=2,allow_nan=False)
        f.write("\n")
