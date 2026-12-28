"""Build and run soft.mind: three arms, six gate settings, eight depths, five seeds.
Usage: soft_run.py OUTPUT_DIR [native|mlir]. Expected values are never read here."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from run import DEPTH, ROOT, SEEDS

# (logit added to the arm's own gate, new random logits in every layer).
# Hardness -1 is the exact circuit.
SETTINGS = ((0, 0), (0, 1), (2, 0), (4, 0), (8, 0), (-1, 0))
PARTS = [(arm, *s) for arm in range(3) for s in SETTINGS]


def name(part):
    return '_'.join(map(str, part))+'.txt'


def source(arm, hardness, fresh):
    seeds = [s if s < 2**63 else s-2**64 for s in SEEDS]
    calls = [f'    soft({s}, {d}, {arm}, {hardness}, {fresh});' for d in DEPTH for s in seeds]
    files = [(ROOT/f).read_text() for f in ('patch.mind', 'sweep.mind', 'soft.mind')]
    return '\n'.join([*files, 'fn main() -> i64 {', *calls, '    0\n}\n'])


def part(out, backend, setting):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        shutil.copy(ROOT/'Mind.toml', p)
        (p/'main.mind').write_text(source(*setting))
        subprocess.run(['mindc', 'build', 'main.mind', '--backend', backend, '--out', 'soft'],
                       cwd=p, check=True, capture_output=True)
        with open(out/name(setting), 'wb') as f:
            subprocess.run([p/'soft'], stdout=f, check=True)


def digest(out):
    h = hashlib.sha256()
    for setting in PARTS:
        h.update((out/name(setting)).read_bytes())
    return h.hexdigest()


if __name__ == '__main__':
    out = Path(sys.argv[1])
    backend = sys.argv[2] if len(sys.argv) > 2 else 'native'
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda a: part(out, backend, a), PARTS))
    print(backend, 'raw SHA256', digest(out))
