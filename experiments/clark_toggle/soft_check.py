"""Check soft.mind by complex-step differentiation, then tabulate both parameterizations.
Usage: soft_check.py RAW_DIR. Needs raw.txt from run.py. The checker shares no
derivative code with MIND: it only runs the circuit forward on complex numbers."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import numpy as np
from derive import columns
from local_toggle import bits, layer
from run import DEPTH, SEEDS
from soft_run import PARTS, digest, name

STEP = 1e-20
# Values near .5 cancel in 1-2x. For entries 1e22 and more below the largest one,
# extended precision puts the double precision error itself at up to 2e-5.
LIMIT = 1e-4
PIN = '3a01ef26cee3596e2a452ddd7e556c3d1ba5c0f1ae8172b69de09ab1082ff564'
M64 = 2**64-1
ROWS = [[j for j, c in enumerate(columns()) if c >> i & 1] for i in range(64)]


def mix(x):
    z = (x+0x9E3779B97F4A7C15) & M64
    z = (z ^ z >> 30)*0xBF58476D1CE4E5B9 & M64
    z = (z ^ z >> 27)*0x94D049BB133111EB & M64
    return z ^ z >> 31


def logits(seed, arm, hardness, depth, fresh):
    def normal(n):
        return sum(mix(seed ^ 0x5555555555555555 ^ (12*n+u)*0x9E3779B97F4A7C15 & M64) >> 32
                   for u in range(1, 13))/2**32-6
    draws = depth if fresh else 1
    w = np.array([.3*normal(n) for n in range(384*draws)]).reshape(draws, 2, 64, 3)
    for g, own in enumerate((2 if arm == 0 else 0, 2)):
        w[:, g, :, own] += hardness
    return np.broadcast_to(w, (depth, 2, 64, 3))


def gate(p, u, k):
    return p[..., 0]*u*k + p[..., 1]*(u+k-u*k) + p[..., 2]*(u+k-2*u*k)


def forward(x, key, p, arm):
    """x: probes x 64. key: cases x layers x 64. p: cases x layers x 2 x 64 x 3."""
    x = np.broadcast_to(x, (len(key), *x.shape)).astype(complex)
    for j in range(key.shape[1]):
        r, s = (7*j+7) % 63+1, (13+11*j) % 63+1
        a, b = np.roll(key[:, j], r, axis=1)[:, None], np.roll(key[:, j], s, axis=1)[:, None]
        first, second = p[:, None, j, 0], p[:, None, j, 1]
        if arm == 2:
            h = np.stack([(1-np.prod(1-2*x[..., m], axis=-1))/2 for m in ROWS], axis=-1)
            v = gate(first, np.roll(h, r, axis=2), a)
            x = gate(second, h+v-2*h*v, b)
            continue
        v = gate(first, x, a)
        o = gate(second, v, b)
        if arm == 0:
            carry, out = 0, []
            for i in range(64):
                s_i = o[..., i]
                out.append(s_i+carry-2*s_i*carry)
                made, kept = v[..., i]*b[..., i], s_i*carry
                carry = made+kept-made*kept
            o = np.stack(out, axis=-1)
        x = o
    return x.mean(axis=2)


def load(folder, setting):
    words = np.loadtxt(folder/name(setting), dtype=np.int64).view(np.float64)
    out, at = {}, 0
    for d in DEPTH:
        for i in range(5):
            block = words[at+1:at+1+448*(d+1)].reshape(d+1, 448)
            out[d, i] = words[at], block
            at += 1+448*(d+1)
    if at != len(words) or not np.isfinite(words).all():
        raise ValueError('stream size')
    return out


def compare(x, theta, seed, d, arm, hardness, fresh, mean, block, scale=1.):
    """Largest relative error over the biggest and a small entry of each vector."""
    w = logits(seed, arm, max(hardness, 0), d, fresh)
    if hardness < 0:
        p = np.zeros((2, 64, 3))
        p[0, :, 2 if arm == 0 else 0] = p[1, :, 2] = 1
    cases, want = [], []
    for tied in (True, False):
        for kind, part in (('logit', slice(0, 384)), ('key', slice(384, 448))):
            v = (block[:1] if tied else block[1:])[:, part]
            order = np.argsort(v, axis=None)
            if v.max() == 0:
                continue
            for at in (order[-1], order[len(order)//4]):
                j, n = np.unravel_index(at, v.shape)
                cases.append((slice(None) if tied else slice(j, j+1), kind, n))
                want.append(v[j, n])
    key = np.tile(theta.astype(complex), (len(cases), d, 1))
    ws = np.tile(w.astype(complex), (len(cases), 1, 1, 1, 1))
    for c, (where, kind, n) in enumerate(cases):
        if kind == 'key':
            key[c, where, n] += 1j*STEP
        else:
            ws[c, where, n//192, n//3 % 64, n % 3] += 1j*STEP
    if hardness < 0:
        ps = np.broadcast_to(p, ws.shape)
    else:
        e = np.exp(ws)
        ps = e/e.sum(axis=-1, keepdims=True)
    y = forward(x, key, ps, arm)
    got = ((y.real*y.imag/STEP)**2).sum(axis=1)
    want = np.array(want)*scale
    np.testing.assert_allclose(y[0].real.sum(), mean, rtol=1e-12)
    error = np.where(got == want, 0., np.inf)  # a zero entry must be exactly zero
    np.divide(np.abs(got-want), want, out=error, where=want > 0)
    return float(error.max())


def verify(job):
    folder, (arm, hardness, fresh) = job
    raw = np.loadtxt('raw.txt', dtype=np.int64).view(np.uint64)
    inputs = raw[:5005].reshape(5, 1001)
    hard = raw[5005:].reshape(2, 3, 8, 5, 1064)[0, arm, :, :, :1000]
    data = load(folder, job[1])
    unpack = ((inputs[:, :, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(float)
    worst = 0.
    for di, d in enumerate(DEPTH):
        if hardness < 0:
            for i in range(5):
                if data[d, i][0] != np.bitwise_count(hard[di, i]).sum()/64:
                    raise ValueError('hard circuit differs from the integer program')
        i = (di+arm+hardness) % 5
        args = unpack[i, 1:], unpack[i, 0], SEEDS[i], d, arm, hardness, fresh, *data[d, i]
        worst = max(worst, compare(*args))
        if d == 2 and compare(*args, scale=1+2*LIMIT) < LIMIT:
            raise RuntimeError('a wrong value was accepted')
    return job[1], worst


def stats(v):
    v = np.sort(v, axis=None)
    n = len(v)
    low = v[:n//2].mean()
    ratio = v[-max(1, n//100):].mean()/low if low else np.nan
    return ratio, ((2*np.arange(n)+1-n) @ v)/(n*v.sum()), int((v == 0).sum())


def views(tied, local):
    """Tied vector, all local entries, one layer per parameter (same size as tied),
    and all local entries after dividing each layer by its mean."""
    n = np.arange(local.shape[1])
    yield 'tied', tied
    yield 'local', local
    yield 'local_same_size', local[(n*7+n//64) % len(local), n]
    size = local.mean(axis=1, keepdims=True)
    if size.all():
        yield 'local_layer_scaled', local/size


def toggles(inputs, arm, d):
    """Exact one-bit key changes, scored as in the replication and with the soft readout."""
    x, t = inputs[1:], inputs[0]
    base = [x]
    for j in range(d):
        base.append(layer(base[-1], t, j, 'ABC'[arm]))
    size = np.bitwise_count(base[-1]).astype(float)/64
    found = []
    for start in range(-1, d):
        y = base[max(start, 0)]
        for j in range(max(0, start), d):
            y = layer(y, (t ^ bits[:, None]) if start in (-1, j) else t, j, 'ABC'[arm])
        change = np.bitwise_count(y).astype(float)/64-size
        found.append([(np.bitwise_count(y ^ base[-1]).astype(float)**2).sum(axis=1),
                      ((size*change)**2).sum(axis=1)])
    found = np.array(found)
    yield 'toggle_distance', found[0, 0], found[1:, 0]
    yield 'toggle_readout', found[0, 1], found[1:, 1]


def layer_rows(folder):
    """Mean score of each layer at the largest depth, and the share of the variance
    of log F that lies between layers (undefined when an entry is zero)."""
    d = DEPTH[-1]
    for kind, setting, part in (('gate_logits', (0, 0), slice(0, 384)),
                                ('key_derivative', (-1, 0), slice(384, 448))):
        for arm in range(3):
            data = load(folder, (arm, *setting))
            for i in range(5):
                local = data[d, i][1][1:, part]
                share = 'undefined'
                if local.all():
                    logs = np.log(local)
                    share = f'{logs.mean(axis=1).var()/logs.var():.6g}'
                for j, value in enumerate(local.mean(axis=1)):
                    yield 'ABC'[arm], kind, d, i, j+1, f'{value/1000:.9g}', share


def main():
    folder = Path(sys.argv[1])
    if digest(folder) != PIN:
        raise ValueError('raw output differs from the published run')
    with ProcessPoolExecutor(4) as pool:
        for setting, worst in pool.map(verify, [(folder, p) for p in PARTS]):
            print(*setting, f'largest relative error {worst:.1e}')
            if not worst < LIMIT:
                raise ValueError('derivative mismatch')
    raw = np.loadtxt('raw.txt', dtype=np.int64).view(np.uint64)[:5005].reshape(5, 1001)
    with open('side_by_side.csv', 'w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['arm', 'parameters', 'hardness', 'fresh_logits', 'sharing', 'depth', 'seed_index',
                      'entries', 't1_t3', 'gini', 'zero_entries'])

        def write(arm, kind, hardness, fresh, d, i, tied, local):
            for sharing, v in views(tied, local):
                ratio, gini, zero = stats(v)
                out.writerow(['ABC'[arm], kind, 'exact' if hardness < 0 else hardness, fresh, sharing,
                              d, i, v.size, 'undefined' if np.isnan(ratio) else f'{ratio:.9g}',
                              f'{gini:.9g}', zero])
        for arm in range(3):
            for d in DEPTH:
                for i in range(5):
                    for kind, tied, local in toggles(raw[i], arm, d):
                        write(arm, kind, -1, 0, d, i, tied, local)
        for arm, *setting in PARTS:
            for (d, i), (_, block) in load(folder, (arm, *setting)).items():
                write(arm, 'key_derivative', *setting, d, i, block[0, 384:], block[1:, 384:])
                if setting[0] >= 0:
                    write(arm, 'gate_logits', *setting, d, i, block[0, :384], block[1:, :384])
    with open('layers.csv', 'w') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['arm', 'parameters', 'depth', 'seed_index', 'layer', 'mean_score',
                      'variance_share_between_layers'])
        out.writerows(layer_rows(folder))
    print('PASS', len(PARTS), 'settings, raw SHA256', digest(folder))


if __name__ == '__main__':
    main()
