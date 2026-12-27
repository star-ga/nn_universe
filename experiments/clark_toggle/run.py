"""Build and execute MIND without reading any expected sensitivity values."""
import itertools
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SEEDS = (0x123456789abcdef0, 0x0fedcba987654321, 0xdeadbeefcafebabe,
         0x1111222233334444, 0x5555aaaacccc9999)
DEPTH = (2,3,4,6,8,12,16,20)
BUDGET = (23,35,46,69,92,138,183,229)
CASES = list(itertools.product(range(2), range(3), DEPTH, range(5)))


def program():
    yield (ROOT/'patch.mind').read_text()
    yield (ROOT/'sweep.mind').read_text()
    yield 'fn main() -> i64 {'
    seeds = [s if s < 2**63 else s-2**64 for s in SEEDS]
    for s in seeds:
        yield f'    inputs({s});'
    for control,arm,depth,index in CASES:
        steps = BUDGET[DEPTH.index(depth)] if control and arm else depth
        yield f'    baseline({seeds[index]}, {steps}, {arm});'
    yield '    0\n}'


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        shutil.copy(ROOT/'Mind.toml', p)
        (p/'main.mind').write_text('\n'.join(program())+'\n')
        subprocess.run(['mindc','build','main.mind','--backend','native','--out','toggle'],
                       cwd=p, check=True)
        result = subprocess.check_output([p/'toggle'],cwd=p)
    Path('raw.txt').write_bytes(result)
