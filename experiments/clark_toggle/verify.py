"""Offline comparison. Reference files never participate in simulation."""
import csv
import hashlib
import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
from run import SEEDS, CASES, DEPTH, BUDGET

PIN = '0d040340495b2905d9ca0a88d9780424b0fda2d31beb6f68d1e36f14468710d6'
Q = 1 << 120
MASK = (1 << 64)-1
ARMS = ['armA_reversible','armB_irreversible','armC_happy_gf2']
CONTROLS = ['matched_depth','matched_emitted_gate_count']


def require(ok, context):
    if not ok:
        raise ValueError(context)


def enclosed(value, box, context):
    lo,hi = value if isinstance(value,tuple) else (value,value)
    require(F(box['lo']) <= lo <= hi <= F(box['hi']), context)


def scale_bounds():
    # ln 3 = 2 atanh(1/2). Bound the omitted terms by a geometric tail.
    x = sum(F(1, (2*i+1)*4**i) for i in range(80))
    upper = x + F(4,3*161*4**80)
    return ((1+x*x)*Q//1000, math.ceil((1+upper*upper)*Q/1000))


def check(folder, raw):
    manifest = (folder/'SHA256SUMS').read_bytes()
    require(hashlib.sha256(manifest).hexdigest()==PIN, 'wrong manifest')
    hashes = {line.split()[1]:line.split()[0] for line in manifest.decode().splitlines()}
    def read(name):
        data = (folder/name).read_bytes()
        require(hashlib.sha256(data).hexdigest()==hashes[name], name)
        return data.decode()
    probes = list(csv.DictReader(read('probes.tsv').splitlines(), delimiter='\t'))
    rows = json.loads(read('diagonals.json'))['configs']
    groups = json.loads(read('summary.json'))['by_arm_control']
    require((len(probes),len(rows),len(groups))==(5000,240,6),'reference sizes')
    stream = iter(map(int,raw.splitlines()))
    theta = []
    for i,s in enumerate(SEEDS):
        theta.append(next(stream)&MASK)
        for j in range(1000):
            r = probes[i*1000+j]
            require((int(r['seed_index']),int(r['seed_hex'],16),int(r['probe_index']),
                     int(r['probe_hex'],16))==(i,s,j,next(stream)&MASK),('probe',i,j))
    lo,hi = scale_bounds()
    results = {}
    index = {(r['control'],r['arm'],r['depth'],r['seed_index']):r for r in rows}
    for c,a,d,i in CASES:
        key = CONTROLS[c],ARMS[a],d,i
        r = index[key]
        steps = BUDGET[DEPTH.index(d)] if c and a else d
        require((int(r['theta'],16),int(r['seed'],16),r['effective_steps'])==
                (theta[i],SEEDS[i],steps),key)
        distinct = len({next(stream)&MASK for _ in range(1000)})
        require((distinct,1000-distinct)==(r['distinct_outputs'],r['collision_count']),key)
        entries = sorted(r['diagonal_sorted'],key=lambda e:e['parameter'])
        require(len(entries)==64,key)
        values = []
        for k,e in enumerate(entries):
            x = next(stream)
            require((k,x)==(e['parameter'],e['delta_sq_sum']),(key,k,x,e['delta_sq_sum']))
            enclosed((F(x*lo,Q),F(x*hi,Q)),e['value'],(key,k,'interval'))
            values.append(x)
        v = sorted(values)
        total = sum(v)
        metrics = dict(t1_t3=F(32*v[-1],sum(v[:32])),
                       gini=F(sum((2*j-63)*x for j,x in enumerate(v)),64*total),
                       effective_rank=F(total**2,sum(x*x for x in v)),
                       top1_mass=F(v[-1],total))
        for name,val in metrics.items():
            enclosed(val,r['summary'][name],(key,name))
        results[key] = dict(**metrics,collisions=1000-distinct)
    require(next(stream,None) is None,'extra data')
    for g in groups:
        prefix = g['control'],g['arm']
        ys = []
        for d in DEPTH:
            ref = next(r for r in g['depths'] if r['depth']==d)
            five = [results[(*prefix,d,i)] for i in range(5)]
            ys.append(mean(math.log(r['t1_t3']) for r in five))
            for name in metrics:
                suffix = '_mean_over_seeds' if name=='t1_t3' else '_mean'
                enclosed(mean(r[name] for r in five),ref[name+suffix],(prefix,d,name))
        xs = list(map(math.sqrt,DEPTH))
        xx = sum((x-mean(xs))**2 for x in xs)
        xy = sum((x-mean(xs))*(y-mean(ys)) for x,y in zip(xs,ys))
        yy = sum((y-mean(ys))**2 for y in ys)
        slope,r2 = xy/xx,xy*xy/(xx*yy)
        for name,x in [('slope',slope),('r2',r2)]:
            require(abs(x-float(g['sqrt_L_scaling'][name]['lo']))<1e-10,(prefix,name))
        print(*prefix,round(slope,6),round(r2,6))
    return results


if __name__ == '__main__':
    data = Path('raw.txt').read_bytes()
    results = check(Path(sys.argv[1]),data)
    print('PASS',len(results),'rows, raw SHA256',hashlib.sha256(data).hexdigest())
    with open('results.csv','w') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['control','arm','depth','seed_index',*next(iter(results.values()))])
        for key,row in results.items():
            writer.writerow([*key,*(format(float(x),'.12g') for x in row.values())])
