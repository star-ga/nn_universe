"""Exact finite Bernoulli DAG at an operating point, with additive local logit biases."""
import argparse
import itertools
import json
from fractions import Fraction as Q
from pathlib import Path

from sympy import Matrix


def trajectories(tables, parameter_ids):
    """Each table maps parent assignments to P(bit=1). Root tuples are empty."""
    if len(tables) != len(parameter_ids) or sorted(set(parameter_ids)) != list(range(max(parameter_ids)+1)):
        raise ValueError("parameter ids must cover contiguous coordinates")
    records = []
    for bits in itertools.product((0, 1), repeat=len(tables)):
        prob = Q(1)
        score = [Q(0)] * (max(parameter_ids)+1)
        for i, (parents, table) in enumerate(tables):
            if any(j < 0 or j >= i for j in parents):
                raise ValueError("use topological order")
            p = table[tuple(bits[j] for j in parents)]
            if not isinstance(p, Q) or not 0 < p < 1:
                raise ValueError("regular rational probabilities required")
            prob *= p if bits[i] else 1-p
            score[parameter_ids[i]] += bits[i]-p
        records.append((bits, prob, Matrix(score)))
    assert sum(p for _, p, _ in records) == 1
    return records


def observed(records, nodes):
    from sympy import zeros
    n = records[0][2].rows
    masses, derivatives = {}, {}
    full = zeros(n)
    for bits, p, s in records:
        y = tuple(bits[i] for i in nodes)
        masses[y] = masses.get(y, 0) + p
        derivatives[y] = derivatives.get(y, zeros(n, 1)) + p*s
        full += p*s*s.T
    assert sum(derivatives.values(), zeros(n, 1)) == zeros(n, 1)
    marginal = sum((d*d.T/masses[y] for y,d in derivatives.items()), zeros(n))
    missing = zeros(n)
    for bits,p,s in records:
        y = tuple(bits[i] for i in nodes)
        residual = s-derivatives[y]/masses[y]
        missing += p*residual*residual.T
    assert full == marginal + missing
    return full, marginal, masses, derivatives


def encode(matrix):
    return [[str(x) for x in row] for row in matrix.tolist()]


def references():
    from sympy import eye
    rows = []
    for L in range(1,9):
        tables = [((), {():Q(1,4)})] + [((i-1,), {(0,):Q(1,4),(1,):Q(3,4)}) for i in range(1,L)]
        q = (1-Q(1,2)**L)/2
        g = Matrix([Q(3,16)*Q(1,2)**(L-i-1) for i in range(L)])
        for tied in (False, True):
            ids = [0]*L if tied else list(range(L))
            full,boundary,mass,deriv = observed(trajectories(tables,ids),[L-1])
            expect = Matrix([sum(g)]) if tied else g
            assert mass[(1,)] == q and deriv[(1,)] == expect
            assert full == (Matrix([[L]]) if tied else eye(L))*Q(3,16)
            assert boundary == expect*expect.T/(q*(1-q)) and boundary.rank() == 1
            rows.append(dict(length=L,tied=tied,endpoint_p=str(q),gradient=encode(expect),
                             full_rank=full.rank(),boundary_rank=boundary.rank(),
                             relative_trace=str((full.inv()*boundary).trace()),
                             mean_retention=str((full.inv()*boundary).trace()/full.rank()),
                             loss_identity=True))
    fork = [((),{():Q(1,2)}),((0,),{(0,):Q(1,4),(1,):Q(3,4)}),
            ((0,),{(0,):Q(1,3),(1,):Q(2,3)}),
            ((1,2),{(0,0):Q(1,10),(0,1):Q(1,2),(1,0):Q(1,2),(1,1):Q(9,10)})]
    diamond = {}
    for nodes in ([],[1,2],[3],[0,1,2,3]):
        full, observed_f, _, _ = observed(trajectories(fork,range(4)),nodes)
        diamond[str(nodes)] = dict(full=encode(full),observed=encode(observed_f),
                                    rank=observed_f.rank(),loss_identity=True)
    return dict(chain=rows,diamond=diamond)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    with parser.parse_args().out.open("x") as stream:
        json.dump(references(),stream,indent=2)
        stream.write("\n")
