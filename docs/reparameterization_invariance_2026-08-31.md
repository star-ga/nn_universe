# Reparameterization invariance of the FIM tier hierarchy — open falsifier

**Status:** research watch, not scheduled. Stage 3 reading item.
**Date:** 2026-08-31.
**Bearing on:** the headline claim (`README.md:14-21`), §5.3 Limitations.

## The objection

The FIM is the unique invariant Riemannian metric on the statistical manifold
(Chentsov) — the paper opens with this, at
`docs/fim_tier_hierarchy_neurips2026.md:58`. But Chentsov's theorem is about the
metric *tensor*, which transforms as `F → JᵀFJ` under `θ → φ(θ)`. Individual
diagonal entries `F_ii` are components in a chosen basis. They are not
invariants.

Every FIM estimator in the repo computes raw `p.grad**2` in native parameter
coordinates and applies no normalization
(`experiments/v4_3_statistics/partition_invariant_dichotomy.py:101` and eight
sibling call sites). `T1/T3`, Gini, effective rank, and top-1% mass are all
global-scale-invariant but per-coordinate-reparameterization-sensitive.

So the question is live: **is the three-tier hierarchy a property of deep
sequential computation, or of the standard neural-network parameterization it is
measured in?**

Note "partition-invariant" (`:267`) answers a *different* objection — that the
1%/49%/50% tier cut was tuned. All three partition-free statistics are still
computed on the diagonal and inherit its coordinate dependence.

Repo-wide grep for `reparam|coordinate.invarian|fisher.rao|pushforward|
congruence` finds nothing on this topic, and §5.3's six limitations
(`:514-522`) do not include it.

## Why this is sharper than it first appears

`experiments/v4_2_fim_spectrum_validation/` already ran the full `P×P`
eigendecomposition at `P=1368`, 5 seeds, and pre-registered a decision rule
(`diag_vs_spectrum.py:19-21`):

> If (a) and (b) agree within 20–30% across tier boundaries, the diagonal proxy
> is validated for our claims. If they disagree by an order of magnitude, all
> FIM-diagonal language in the repo must be corrected.

They disagreed. The paper's disposition (`:64`) is that the full spectrum is
rank-deficient and produces an unbounded `T1/T3` artefact, so the diagonal is
the load-bearing observable.

**That disposition is correct for `T1/T3`, and it is worth stating why.** With
400 probes the empirical FIM cannot have rank 1368, so the bottom-50%
eigenvalues are numerical zeros. The committed `tier3_mean` values confirm it
directly — they range from `2.6e-40` to `1.2e-29` across five seeds, an
11-order spread for a quantity that should be identical. Dividing by that is
meaningless, and rejecting it is right.

**But `T1/T2` never touches the null space, and it disagrees too:**

| seed | diag `T1/T2` | eig `T1/T2` | factor |
|---|---|---|---|
| 0 | 155.4 | 4737.5 | 30× |
| 1 | 241.8 | 12824.1 | 53× |
| 2 | 346.0 | 23736.0 | 69× |
| 3 | 170.4 | 9091.2 | 53× |
| 4 | 366.7 | 6519.3 | 18× |

Both tiers sit in the well-conditioned top half of the spectrum. The
rank-deficiency defense does not reach this comparison, the disagreement is
one-to-two orders of magnitude, consistent in sign across all five seeds, and it
is 18–69× — inside the pre-registered "order of magnitude" trigger.

This does not refute the result. Diagonal and spectral tier ratios measure
different things and need not agree; a large gap is expected when off-diagonal
mass is significant, which is itself the interesting fact. What it does mean is
that the estimator-validation experiment has **not** been discharged by the
`T1/T3` rank-deficiency argument alone, and the repo currently has no
rank-truncated spectral comparison, no larger-probe run, and no spectral
measurement on any substrate other than this one 5-layer MLP.

## The decisive experiment, and why it is cheap

ReLU per-layer scale symmetry is *exactly* function-preserving:
`W_l → cW_l`, `W_{l+1} → W_{l+1}/c` leaves the network's function identical
while scaling `F_ii` by `c^∓2` per layer. Because the tier partition sorts all
layers into one array, a rescale that concentrates gradient mass in one layer
inflates `T1/T3` and one that flattens it deflates it — with the represented
function untouched.

The transformation must include the bias. `init_family_ablation.py:41-57`
initializes `L.bias` on every layer, so the exact function-preserving gauge is:

```
W_l     → c · W_l
b_l     → c · b_l          # required — omitting it is NOT function-preserving
W_{l+1} → W_{l+1} / c
```

**Use powers of two for `c`** — `{1/4, 1/2, 2, 4}`, not `{0.1, 10}`. Binary
scaling is exact in binary floating point, so the transformation introduces no
rounding of its own and "same function, different parameterization" cannot be
disputed as a numerical artifact. With `c = 0.1` a skeptic can argue the moved
statistic reflects accumulated rounding rather than gauge dependence.

**Gate the comparison on output equality.** Assert `max|y_before - y_after|`
is at or near machine epsilon *first*; only then compare Fisher statistics. A
reparameterization that silently changed the function would produce a moved
statistic for the wrong reason — and would look exactly like a positive result.

Minimal decisive form: 5-layer MLP, `c ∈ {1/4, 1/2, 2, 4}`, recompute diag
`T1/T3`, Gini, top-1% mass, plus rank-truncated spectral ratios; 5 seeds.
Roughly 150 lines reusing `diag_vs_spectrum.py:57-74,142` (full FIM + eigvalsh,
~1 s/seed on CPU) and `v10_baselines/init_family_ablation.py:66-80`
(`fim_diagonal`). No checkpoints needed — every synthetic substrate is generated
from seed in-script. Estimated 4–6 hours, pure CPU.

**Preregister the verdict before running,** per `docs/preregistration_v3.md`
convention. Note the two outcomes are **not symmetric in strength**:

- If the separation **does not survive** → decisive against the current broad
  wording. The claim narrows to "under the standard parameterization," which is
  defensible and publishable but must be stated. §5.3 makes no such
  qualification today.
- If it **survives** → the claim survives *this specific preregistered
  function-preserving ReLU gauge transformation, on the tested models*. That is
  strong evidence and worth reporting as such. It is **not** a demonstration of
  intrinsic or general Fisher–Rao coordinate invariance: positive layer
  rescaling is one subgroup of the reparameterization group, and passing one
  falsifier does not establish invariance under the rest (neuron permutation,
  general invertible maps, BatchNorm γ/W redundancy). Do not upgrade a passed
  falsifier into a theorem.

Either outcome is worth having, which is what makes this a falsifier rather
than a defense — but only the failure branch is decisive.

## Scope limits

- **The boolean-circuit substrate has no FIM.** It uses `sensitivity_analog`
  (`experiments/v12_partition_invariant/run.py:108-109`). The "no learning, no
  gradients" data point is a different statistic, so no Fisher-Rao
  reformulation can cover it. Any invariant restatement of the claim must carve
  it out explicitly.
- **V10b already shows sensitivity to weight-space structure**
  (`experiments/v10_baselines/init_family_ablation.py`): identity+ε init gives
  `T1/T3 ≈ 42` where Kaiming gives ≫100, at identical architecture and depth.
  That cuts both ways — it supports the Hanin–Nica mechanism *and* shows the
  observable is not a pure function of the represented function class.
- **`experiments/v12_partition_invariant/run.py:108` imports
  `experiments.v4_0_uniqueness.boolean_circuit`, which does not exist in the
  tree.** The V12 panel is unrunnable as committed. Unrelated to this note, but
  it blocks anything that reuses that harness.

