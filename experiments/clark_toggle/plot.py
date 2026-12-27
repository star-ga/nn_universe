"""Generate a deterministic SVG for the matched-depth experiment."""
import csv
from statistics import mean
from math import log10
from run import DEPTH

with open('results.csv') as src:
    data = [r for r in csv.DictReader(src) if r['control']=='matched_depth']
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 390">',
       '<rect width="940" height="390" fill="#f7f9fc"/>',
       '<g font-family="sans-serif" fill="#163149" font-size="12">']


def label(x,y,text,size=12,align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}">{text}</text>')


label(22,32,'NN_Universe   /   Matched depth · discrete parameter toggles',20)
colors = ['#0065ab','#ce5100','#007968']
for i,name in enumerate(['A   Reversible','B   Irreversible','C   HaPPY-derived']):
    x = 23+i*180
    svg.append(f'<rect x="{x}" y="53" width="14" height="5" fill="{colors[i]}"/>')
    label(x+22,60,name)
for p,(field,name,grid) in enumerate([
        ('t1_t3','T1/T3 · log scale',[1,3,10,30,100]),
        ('gini','Gini',[0,.2,.4,.6,.8]),
        ('effective_rank','Diagonal participation ratio',[0,16,32,48,64])]):
    x = 48+308*p
    label(x,103,name,15)
    def point(d,v):
        return x+(d-2)*13,315-190*(log10(v)/2 if p==0 else v/grid[-1])
    for value in grid:
        y = point(2,value)[1]
        svg.append(f'<path d="M{x} {y}h234" stroke="#c8d5df"/>')
        label(x-6,y+4,value,11,'end')
    for d in DEPTH:
        label(point(d,1)[0],336,d,11,'middle')
    for a,color in zip('ABC',colors):
        points=[]
        for d in DEPTH:
            vals=[float(r[field]) for r in data if r['arm'][3]==a and int(r['depth'])==d]
            u,v=point(d,mean(vals))
            points.append(f'{u},{v:.3f}')
            svg.append(f'<circle cx="{u}" cy="{v:.3f}" r="3" fill="{color}"/>')
        svg.append('<polyline stroke="'+color+'" fill="none" stroke-width="2" points="'+' '.join(points)+'"/>')
label(22,372,'Horizontal axis: depth L. Each point averages five seed-level statistics. 64 shared parameters, 1,000 probes per seed.')
print('\n'.join(svg+['</g></svg>']))
