"""Draw side_by_side.svg from side_by_side.csv: bit flips and softmax gates per arm."""
import csv
from math import log10
from statistics import mean
from run import DEPTH

INK, SOFT, GRID, SURFACE = '#163149', '#51677a', '#d5dee6', '#f7f9fc'
SERIES = [('gate_logits', 'local', '#0065ab', '', 'Softmax gates, own parameters per layer'),
          ('gate_logits', 'tied', '#0065ab', '5 4', 'Softmax gates, shared by all layers'),
          ('toggle_distance', 'local', '#ce5100', '', 'Exact bit flips, own parameters per layer'),
          ('toggle_distance', 'tied', '#ce5100', '5 4', 'Exact bit flips, shared by all layers')]
TOP = 34  # powers of ten on the vertical axis

data = {}
with open('side_by_side.csv') as f:
    for r in csv.DictReader(f):
        if r['fresh_logits'] == '0' and r['hardness'] in ('0', 'exact'):
            key = r['parameters'], r['sharing'], r['arm'], int(r['depth'])
            data.setdefault(key, []).append(r['t1_t3'])

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 440" role="img" '
       'aria-label="T1/T3 by depth for three circuits and two parameterizations">',
       f'<rect width="940" height="440" fill="{SURFACE}"/>',
       '<g font-family="sans-serif" font-size="12">']


def text(x, y, words, size=12, anchor='start', fill=INK, weight='normal'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
               f'fill="{fill}" font-weight="{weight}">{words}</text>')


def dot(x, y, color, hollow):
    svg.append(f'<circle cx="{x}" cy="{y:.1f}" r="3.5" fill="{SURFACE if hollow else color}" '
               f'stroke="{color}" stroke-width="1.5"/>')


def line(path, color, dash='', width=2):
    extra = f' stroke-dasharray="{dash}"' if dash else ''
    svg.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{extra}/>')


text(22, 32, 'Same wiring: exact flips stay small, softmax gates with own parameters per layer grow', 18, weight='bold')
for i, (_, _, color, dash, label) in enumerate(SERIES):
    x, y = 22+300*(i//2), 58+20*(i % 2)
    line(f'M{x} {y-4}h30', color, dash)
    dot(x+15, y-4, color, dash)
    text(x+38, y, label)
for p, (arm, title) in enumerate([('A', 'A wiring (reversible)'), ('B', 'B wiring (irreversible)'), ('C', 'C wiring (HaPPY-derived)')]):
    left = 62+300*p

    def point(depth, power):
        return left+(depth-2)*13, 360-power*7

    text(left, 112, title, 14, weight='bold')
    for power in range(0, TOP+1, 10):
        y = point(2, power)[1]
        line(f'M{left} {y}h234', GRID, width=1)
        text(left-8, y+4, f'10<tspan dy="-5" font-size="9">{power}</tspan>' if power else '1', 11, 'end', SOFT)
    for depth in DEPTH:
        if depth != 3:
            text(point(depth, 0)[0], 380, depth, 11, 'middle', SOFT)
    for kind, sharing, color, dash, _ in SERIES:
        path, dots = [], []
        for depth in DEPTH:
            values = data[kind, sharing, arm, depth]
            if 'undefined' in values:
                continue
            x, y = point(depth, mean(log10(float(v)) for v in values))
            path.append(f'{x} {y:.1f}')
            dots.append((x, y))
        line('M'+'L'.join(path), color, dash)
        for x, y in dots:
            dot(x, y, color, dash)
text(22, 406, 'Horizontal: number of layers. Vertical: T1/T3, log scale. Geometric mean of five seeds, 1,000 probes each.', 12, fill=SOFT)
text(22, 424, 'Names describe the exact circuits. B, bit flips per layer: not drawn from 6 layers on, because more than half of the entries are zero in most or all seeds.', 12, fill=SOFT)
print('\n'.join([*svg, '</g></svg>']))
