# Matched discrete toggles in native MIND

Independent replication of the sensitivity calculation in [Adam Clark's experiment](https://github.com/savageAZfck/fisher-bijection-vs-degeneracy/tree/4951896f44793dcda08bd616b35a53571857bb6c), followed by two exploratory controls. The original NN_Universe paper and its reported panel are unchanged.

**Result.** All 5,000 probe words, five parameter words, 15,360 integer sensitivity sums and 240 collision counts agreed exactly with the public reference. The 240 rows comprise two controls × three arms × eight depths × five seeds. Arm A repeats between controls. These are paired configurations, not 240 independent replicates.

![Mean statistics by depth](matched.svg)

| Matched depth | Mean T1/T3 at L=2 → 20 | Mean Gini at L=2 → 20 | Slope of mean log ratio vs √L | R² |
|---|---:|---:|---:|---:|
| A, reversible | 1.599 → 1.117 | .100 → .024 | −.121696 | .974370 |
| B, irreversible | 3.379 → 7.039 | .271 → .364 | +.165910 | .338115 |
| C, HaPPY-derived | 38.847 → 1.051 | .602 → .006 | −.945789 | .652358 |

B has a positive fitted slope with weak fit. Its matched-budget slope is −.005136 (R² .002395). Its 71,540 repeated outputs split into 31,580 for matched depth and 39,960 for matched budget. No five-seed mean exceeded 100. See [all seed rows](results.csv).

## What was replicated

The native MIND program generates inputs, applies the 64-bit transformations with wrapping x86-64 arithmetic, toggles each shared bit and accumulates squared Hamming distances across 1,000 probes. The two controls follow the published depths and effective iteration counts. A uses XOR and modular addition, B uses AND and XOR. C applies a GF(2) map and keyed mixing. The static MIND map can be reconstructed with derive.py from the six-tensor geometry. That derivation tracks X/Z masks only. We did not replay Coyote proofs, verify stabilizer phases, independently certify the gate budgets or run the upstream binaries.

Python assembles the driver, counts repeated outputs, and checks the results offline. Each published scaled diagonal interval contains the independent enclosure obtained by bounding (1 + ln²3)/1000 with a rational series and rounding that factor outwards to 120 fractional bits before integer multiplication. The factor cancels in ratios. The checker uses exact fractions for T1/T3, Gini, top mass and diagonal participation ratio and checks the published enclosures. Regression slopes and R² use floating point with absolute tolerance 1e-10. This does not replicate the full upstream interval arithmetic pipeline.

The statistic is a finite toggle score. The reported effective rank is the participation ratio of diagonal entries, not the rank of a full Fisher matrix. At 64 coordinates the top tier contains one entry and the denominator averages the smallest 32. Our [earlier soft-gate sweep](../v6_0_depth_mechanism/bc_depth_sweep.py) uses squared local loss gradients. Agreement on the discrete score alone cannot establish a mechanism for the continuous result.

## Exploratory controls

1. [Layer-local toggles](local.csv). An independent NumPy evaluator first checks all 7,680 matched-depth shared sums against MIND. It then perturbs one bit in one layer at a time, keeping the unperturbed forward computation fixed. At L=20 the mean Gini changes from .024 to .390 for A, .364 to .914 for B and .006 to .358 for C. The number of coordinates increases from 64 to 1,280. This is sensitivity to the choice of perturbation, not evidence of a causal effect of training. B has 1,064–1,140 zero entries per seed at L=20. The bottom-half mean is zero, so its ratio is undefined. The CSV labels the maximum-to-bottom-half statistic explicitly. It is not a fixed-percentile comparison.
2. [Continuous B](smooth_b.csv). Relax AND to product and XOR to a+b−2ab. Move key bits to ε or 1−ε, differentiate half the squared mean output with respect to sigmoid logits, and compare shared gradients (sum before squaring) to local gradients. Check hard endpoint losses against MIND, plus three centered finite differences per setting on ten probes. At L=20 shared/local mean Gini is .604/.925 at ε=.01 and .582/.953 at ε=.1. This changes the observable and readout. It is a diagnostic, not a direct test of the original scaling law.

## Both parameterizations side by side

The replication compares three circuits under exact bit flips. Our earlier Boolean result used something else: continuous softmax gates with separate logits in every layer. Here both run on the same wiring, with the same seeds, probes and depths.

**Result.** T1/T3 depends on how sensitivity is defined, not on depth alone. Exact flips give small ratios at 20 layers, or an undefined one where most entries are zero. Softmax gates with separate logits per layer give 1.7e22 to 1.2e32. The same gates with logits shared between layers stay flat from 3 layers on. This narrows our reading of the earlier sweep, which attributed the growth to sequential depth.

![T1/T3 by depth for both parameterizations](side_by_side.svg)

T1/T3 at 20 layers, geometric mean of five seeds, with the lowest and highest seed in brackets:

| Parameters | Sharing | A wiring | B wiring | C wiring |
|---|---|---:|---:|---:|
| Exact circuit, key bits flipped (the replication) | shared | 1.12 [1.10, 1.13] | 6.72 [4.97, 10.2] | 1.05 [1.02, 1.07] |
| Exact circuit, key bits flipped | per layer | 6.21 [5.88, 6.61] | undefined | 4.96 [3.95, 6.75] |
| Softmax gates, derivative in the logits | shared | 178 [120, 246] | 78.8 [56.8, 153] | 1,410 [1,150, 1,820] |
| Softmax gates, derivative in the logits | per layer | 1.7e22 [4.7e20, 4.3e24] | 6.5e27 [4.2e25, 2.9e32] | 1.2e32 [2.7e30, 2.1e36] |

The softmax rows use the random start of our earlier sweep, a nearly even mixture of AND, OR and XOR. The arms then differ only in wiring: soft A no longer maps bit words to bit words, so it is not the exact bijection, and soft B is soft A without the carry chain. These rows say nothing about reversibility.

**The exact circuits.** For that question the circuit has to stay exact. The next table keeps the exact circuit and its key bits and scores (y Δy)² for a flip and (y ∂y/∂k)² for a derivative, again at 20 layers:

| Key bits of the exact circuit | Sharing | A, reversible | B, irreversible | C, HaPPY-derived |
|---|---|---:|---:|---:|
| Flip | shared | 1.16 | 27.0 | 1.13 |
| Derivative | shared | 9.81 | 31.3 | 153 |
| Flip | per layer | 2.82 | undefined | 3.21 |
| Derivative | per layer | 4.8e9 [1.8e9, 2.75e10] | undefined | 2.8e15 [1.0e15, 6.0e15] |

So the state map of A is a bijection at every depth, and a derivative score can still spread over many powers of ten. The size of that spread is not a property of the Boolean circuit. A derivative needs a formula for bits between 0 and 1, and several formulas agree on all bits. With carry = made + kept − made·kept, used above, A goes from 7.8 at 2 layers to 4.8e9 at 20. With carry = made + kept, equally exact because the two terms are never 1 together, it goes from 5.4 to 2.0e7 [5.6e6, 6.0e7], see [carry_choice.csv](carry_choice.csv). If the whole circuit output were linear in each key bit, the derivative would return the flip value. Flips have no such freedom.

With the first formula the [mean score per layer](layers.csv) of the exact arm A grows about 6.6 times per layer away from the output, and the layer index accounts for 98 to 99% of the variance of log F. Dividing each layer by its mean brings 4.8e9 down to 5.6. With softmax gates the score shrinks away from the output, by a factor of about 60 (A), 38 (B) and 85 (C) per layer. There the layer means explain only part of the ratio: after the same division A keeps 4.3e5, B 1.2e12 and C 3.8e12.

In arm B, more than half of the per-layer key scores are zero in every seed from 8 layers on. T3 is then zero and the ratio has no value. AND gates cut the early layers off from the output.

**Definitions.** Each keyed gate becomes p₀·AND + p₁·OR + p₂·XOR with p = softmax(w), the gate of our [soft-gate sweep](../v6_0_depth_mechanism/bc_depth_sweep.py). That is 384 logits per layer. The logits are 0.3 times an approximately normal variable, the sum of twelve uniforms minus 6. The carry chain of A and the parity map of C carry no parameters and use product forms. The score is the mean over probes of (y ∂y/∂w)², where y is the mean output bit. Both flip rows of the first table use the squared Hamming distance of the replication. T1 is the mean of the top 1% of entries and T3 the mean of the bottom half.

**Controls.** Geometric means at 20 layers for A, B and C, from [side_by_side.csv](side_by_side.csv).

- *Number of parameters.* Taking one layer per logit gives a per-layer vector as short as the shared one, 384 entries. The ratios are 1.9e22, 3.5e27 and 9.8e31.
- *Random draw.* The table repeats one set of logits in every layer. New logits in each layer, as in our earlier sweep, give 3.9e22, 3.3e29 and 8.6e32.
- *Gate hardness.* Adding 2, 4 or 8 to the logit of the arm's own gate moves the soft circuit towards the exact one. The per-layer logit ratios stay above 1e12. The shared ones become largest at hardness 8 in A (2.4e7) and C (7.9e9), not in B (618). In C they already grow at hardness 2, from 158 at 2 layers to 1.8e4 at 20. So sharing keeps the ratio flat for the nearly even mixture, not in general.
- *Shape of the growth.* For soft per-layer logits, log T1/T3 is fitted better by L than by √L in A (R² .998 against .990) and B (1.000 against .984), and by √L in C (.999 against .987). Eight depths do not support one common law.

**Checks.** The MIND program computes every derivative with its own reverse pass. The pure-MIND native backend and the MLIR backend print the same 64-bit patterns for all 18 settings, and the checker compares their SHA-256 with the value below. An independent NumPy checker runs the circuits forward on complex numbers and compares the largest and a lower-quartile entry of each vector, for one seed per depth. In 16 of 18 settings the largest relative error is below 1e-11. The largest is 1e-5, in C at hardness 8, on entries at least 1e22 times below the largest one, where double precision itself is that inexact. In the exact setting the total number of output ones must equal that of the integer program for every depth and seed. A changed value must be rejected. A second NumPy reverse pass reproduces all 40 exact arm A ratios.

This is exploratory. No prediction was registered before the run. T1/T3 also depends on the units of the parameters. Larger widths and depths, the full spectrum, and a score free of these choices remain open.

## Reproduce

Run from this directory on x86-64 Linux with mindc 0.10.8 (ff76af6e38fa734fe0ec1737d1cfda2be17dc557), Python 3.12 and NumPy 2.3.5 for the exploratory controls. The compiler binary used here had SHA-256 96af368e53b89aadeb808ea3a87afe504cb4942fbdcf364fb95c7325364eceeb.

```sh
set -eu
python derive.py | diff - patch.mind
python run.py
ref=$(mktemp -d)
base=https://raw.githubusercontent.com/savageAZfck/fisher-bijection-vs-degeneracy/4951896f44793dcda08bd616b35a53571857bb6c/artifacts/fisher_bijection_vs_degeneracy
for file in SHA256SUMS probes.tsv diagonals.json summary.json; do
    curl -fsSL "$base/$file" -o "$ref/$file"
done
python verify.py "$ref"
python negative.py "$ref"
python plot.py > matched.svg
python local_toggle.py
python smooth_b.py
python soft_run.py soft_native native
python soft_run.py soft_mlir mlir
python soft_check.py soft_native
python side_plot.py > side_by_side.svg
python carry_choice.py
```

The native run of the softmax sweep takes about two minutes. The MLIR run needs mlir-opt, mlir-translate and clang. Both print SHA-256 3a01ef26cee3596e2a452ddd7e556c3d1ba5c0f1ae8172b69de09ab1082ff564 over their 18 files.

Raw stream SHA-256 ef585043c459f400ed2838ab515ba9e68bde514c6e9c787680039c2b0989102c. It contains five blocks of theta and 1,000 probes, then 240 blocks of 1,000 baseline outputs and 64 sums in run.CASES order. Input and output words are printed as signed decimal i64. The pinned 85-entry SHA256SUMS hashes to 0d040340495b2905d9ca0a88d9780424b0fda2d31beb6f68d1e36f14468710d6. Only the three referenced data files are consumed and checked.
