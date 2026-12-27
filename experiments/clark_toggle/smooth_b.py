"""Exploratory Arm B relaxation, sigmoid logits, analytic reverse sweep."""
import csv
import numpy as np
from run import DEPTH


def evaluate(x, t):
    saved = []
    for j,key in enumerate(t):
        r,s = (7*j+7)%63+1,(13+11*j)%63+1
        a,b = np.roll(key,r),np.roll(key,s)
        u = x*a
        saved.append((x,u,a,b,r,s))
        x = b+u*(1-2*b)
    y = x.mean(axis=1)
    adj = y[:,None]/64
    grads = []
    for x,u,a,b,r,s in reversed(saved):
        du = adj*(1-2*b)
        grads.append(np.roll(du*x,-r,axis=1)+np.roll(adj*(1-2*u),-s,axis=1))
        adj = du*a
    return y*y/2,np.stack(grads[::-1],axis=1)*t*(1-t)


def validate(x,t):
    logits = np.log(t/(1-t))
    _,g = evaluate(x,t)
    for j,k in [(0,3),(1,4),(-1,8)]:
        move = np.zeros_like(t)
        move[j,k] = 1e-5
        pos,neg = [evaluate(x,1/(1+np.exp(-v)))[0] for v in (logits+move,logits-move)]
        np.testing.assert_allclose((pos-neg)/2e-5,g[:,j,k],atol=1e-10,rtol=1e-5)


def main():
    raw = np.loadtxt('raw.txt',dtype=np.int64).view(np.uint64)
    seeds = raw[:5005].reshape(5,1001)
    hard = raw[5005:].reshape(2,3,8,5,1064)[0,1,:,:,:1000]
    with open('smooth_b.csv','w') as out:
        w = csv.writer(out,lineterminator='\n')
        w.writerow(['depth','seed_index','epsilon','coordinates','gini','zero_entries','total_sensitivity'])
        for i,row in enumerate(seeds):
            z = ((row[:,None] >> np.arange(64,dtype=np.uint64)) & 1).astype(float)
            for di,d in enumerate(DEPTH):
                keys = np.tile(z[0],(d,1))
                x = z[1:]
                loss,_ = evaluate(x,keys)
                np.testing.assert_array_equal(loss,(np.bitwise_count(hard[di,i])/64.)**2/2)
                for eps in (.01,.1):
                    t = eps+(1-2*eps)*keys
                    validate(x[:10],t)
                    _,g = evaluate(x,t)
                    for kind,grad in [('shared',g.sum(axis=1)),('local',g.reshape(len(x),-1))]:
                        v = np.sort((grad**2).mean(axis=0))
                        n = len(v)
                        gini = ((2*np.arange(n)+1-n) @ v)/(n*v.sum())
                        w.writerow([d,i,eps,kind,format(gini,'.9g'),int((v==0).sum()),format(v.sum(),'.9g')])


if __name__=='__main__':
    main()
