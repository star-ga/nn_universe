"""Exact arm A, key derivatives per layer, for two real-valued carry formulas.
Both equal the hardware carry on every bit pattern that occurs, because the two
terms are never 1 together. Their derivatives differ. Separate NumPy reverse pass:
the first formula must reproduce the MIND values in side_by_side.csv."""
import csv
from math import exp, log
from statistics import mean
import numpy as np
from run import DEPTH, SEEDS
from soft_check import stats

FORMULAS = {'made+kept-made*kept': 1., 'made+kept': 0.}


def scores(inputs, depth, product):
    """Mean over probes of (y dy/dkey)^2, one row per layer, hard bits throughout."""
    word = (inputs[:, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)
    key, x = word[0].astype(float), word[1:].astype(float)
    saved = []
    for j in range(depth):
        r, s = (7*j+7) % 63+1, (13+11*j) % 63+1
        a, b = np.roll(key, r), np.roll(key, s)
        v = x+a-2*x*a
        o = v+b-2*v*b
        carry = np.zeros((len(x), 65))
        for i in range(64):
            made, kept = v[:, i]*b[i], o[:, i]*carry[:, i]
            if (made*kept).any():
                raise ValueError('both carry terms set')
            carry[:, i+1] = made+kept
        saved.append((x, v, o, carry, a, b, r, s))
        x = o+carry[:, :64]-2*o*carry[:, :64]
    y = x.mean(axis=1)
    adj = np.full_like(x, 1/64)
    rows = []
    for x, v, o, carry, a, b, r, s in reversed(saved):
        va, ba = np.empty_like(x), np.empty_like(x)
        back = np.zeros(len(x))
        for i in reversed(range(64)):
            c = carry[:, i]
            through = back*(1-product*v[:, i]*b[i])
            fresh = back*(1-product*o[:, i]*c)
            oa = adj[:, i]*(1-2*c)+through*c
            back = adj[:, i]*(1-2*o[:, i])+through*o[:, i]
            va[:, i] = oa*(1-2*b[i])+fresh*b[i]
            ba[:, i] = oa*(1-2*v[:, i])+fresh*v[:, i]
        grad = np.roll(va*(1-2*x), -r, axis=1)+np.roll(ba, -s, axis=1)
        rows.append(((y[:, None]*grad)**2).mean(axis=0))
        adj = va*(1-2*a)
    return np.array(rows[::-1])


def main():
    raw = np.loadtxt('raw.txt', dtype=np.int64, max_rows=5005).view(np.uint64).reshape(5, 1001)
    with open('side_by_side.csv') as f:
        mind = {(int(r['depth']), int(r['seed_index'])): float(r['t1_t3']) for r in csv.DictReader(f)
                if (r['arm'], r['parameters'], r['hardness'], r['sharing'])
                == ('A', 'key_derivative', 'exact', 'local')}
    with open('carry_choice.csv', 'w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['carry', 'depth', 'seed_index', 't1_t3'])
        for formula, product in FORMULAS.items():
            for d in DEPTH:
                found = [stats(scores(raw[i], d, product))[0] for i in range(len(SEEDS))]
                if product:
                    np.testing.assert_allclose(found, [mind[d, i] for i in range(5)], rtol=1e-8)
                out.writerows([formula, d, i, f'{t:.9g}'] for i, t in enumerate(found))
                print(formula, d, f'{exp(mean(map(log, found))):.4g}', f'{min(found):.3g} {max(found):.3g}')
    print('PASS: the product formula reproduces all 40 MIND ratios')


if __name__ == '__main__':
    main()
