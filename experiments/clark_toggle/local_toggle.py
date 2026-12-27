"""Exploratory layer-local toggles. Separate NumPy implementation, matched depth."""
import csv
import numpy as np
from derive import columns
from run import DEPTH, SEEDS

U = np.uint64
bits = U(1) << np.arange(64,dtype=U)
table = np.zeros((8,256),dtype=U)
for j,col in enumerate(columns()):
    table[j//8,(np.arange(256) & (1 << (j%8)))!=0] ^= U(col)


def rot(x,n):
    return (x << n) | (x >> (64-n))


def layer(x,t,j,a):
    r = (7*j+7)%63+1
    left,right = rot(t,r),rot(t,(13+11*j)%63+1)
    if a=='A':
        return (x ^ left) + right
    if a=='B':
        return (x & left) ^ right
    h = x.copy()
    # Table stores full transformed bytes, including the identity term.
    h.fill(0)
    for k in range(8):
        h ^= table[k,(x >> (8*k)) & 255]
    return h ^ (rot(h,r) & left) ^ right


def measure(x,t,d,a):
    # The same initial theta in every layer. Tied vs separate perturbations.
    base = [x]
    for j in range(d):
        base.append(layer(base[-1],t,j,a))
    for start in range(-1,d):
        y = base[max(start,0)]
        for j in range(max(0,start),d):
            y = layer(y,(t ^ bits[:,None]) if start in (-1,j) else t,j,a)
        yield (np.bitwise_count(y ^ base[-1]).astype('int64')**2).sum(axis=1)


def main():
    raw = np.loadtxt('raw.txt',dtype=np.int64).view(U)
    inputs = raw[:5005].reshape(5,1001)
    expected = raw[5005:].reshape(2,3,8,5,1064)
    with open('local.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['arm','depth','seed_index','zero_entries','parameters','max_over_bottom_half','gini'])
        for ai,a in enumerate('ABC'):
            for di,d in enumerate(DEPTH):
                for i in range(len(SEEDS)):
                    tied,*local = measure(inputs[i,1:],inputs[i,0],d,a)
                    np.testing.assert_array_equal(tied,expected[0,ai,di,i,-64:])
                    v = np.sort(np.concatenate(local))
                    n = len(v)
                    lower = v[:n//2].mean()
                    gini = ((2*np.arange(n)+1-n) @ v)/(n*v.sum())
                    w.writerow([a,d,i,int((v==0).sum()),n,
                                format(v[-1]/lower,'.9g') if lower else 'undefined',
                                format(gini,'.9g')])


if __name__=='__main__':
    main()
