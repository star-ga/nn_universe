"""One-unit corruption of the first sum must fail at that coordinate."""
import sys
from pathlib import Path
from verify import check

words = Path('raw.txt').read_bytes().splitlines()
words[6005] = str(int(words[6005])+1).encode()
try:
    check(Path(sys.argv[1]), b'\n'.join(words))
except ValueError as error:
    if error.args[0] != (('matched_depth','armA_reversible',2,0),0,49772,49771):
        raise
    print('PASS: corrupted sum rejected at parameter 0')
else:
    raise RuntimeError('corruption accepted')
