"""Reconstruct the 64 GF(2) columns for Clark's six-tensor patch.
Only X/Z masks enter this embedding. No claim about stabilizer phases.
"""
def project(word, sites):
    return sum(((word >> k) & 1) << i for i, k in enumerate(sites))


def columns():
    rows = []
    for base in range(0, 36, 6):
        for pattern in ('XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ', 'XXXXXX', 'ZZZZZZ'):
            rows.append(tuple(sum(1 << (base+i) for i, c in enumerate(pattern)
                                  if c == op) for op in 'XZ'))
    # Keep original site indices throughout Bell contractions.
    for j in range(5):
        pair = (1 << j) | (1 << (6*j+6))
        for side in (1, 0):
            def odd(r):
                return (r[side] & pair).bit_count() % 2
            x, z = rows.pop(next(i for i, r in enumerate(rows) if odd(r)))
            rows = [(a ^ x, b ^ z) if odd((a,b)) else (a,b) for a,b in rows]
            rows.append((pair,0) if side else (0,pair))
        rows = [(x & ~pair, z & ~pair) for x,z in rows[:-2]]
    bulk = list(range(5,36,6))
    edge = [i for i in range(6,36) if i % 6 in (1,2,3,4)]
    basis = {}
    def reduce_row(v, q):
        while v and v.bit_length() in basis:
            a,b = basis[v.bit_length()]
            v,q = v^a,q^b
        return v,q
    for x,z in rows:
        v,q = reduce_row(project(x,bulk) | project(z,bulk)<<6, project(x,edge))
        if v:
            basis[v.bit_length()] = v,q
    cols = [1 << i for i in range(64)]
    for i in range(6):
        v,q = reduce_row(1 << i,0)
        if v:
            raise ValueError('missing bulk generator')
        cols[20+i] ^= q
    for i,site in enumerate(sorted(edge+bulk)):
        cols[i] ^= (1 << (52+i%12)) | sum(((x>>site)&1)<<(26+k)
                                          for k,(x,_) in enumerate(rows))
    return cols


if __name__ == '__main__':
    print('fn patch(x: i64) -> i64 {')
    print('    let mut y = x;')
    for i,c in enumerate(columns()[:26]):
        delta = c ^ (1 << i)
        if delta >= 2**63:
            delta -= 2**64
        print(f'    y = y ^ (((x >> {i}) & 1) * ({delta}));')
    print('    y\n}')
