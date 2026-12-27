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

Next, hold dimension fixed with equally sized groups of perturbations, vary parameter reuse, and compare matched readouts before fitting mechanistic claims. Continuous A/C, larger widths and depths, and spectrum measurements remain open.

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
```

Raw stream SHA-256 ef585043c459f400ed2838ab515ba9e68bde514c6e9c787680039c2b0989102c. It contains five blocks of theta and 1,000 probes, then 240 blocks of 1,000 baseline outputs and 64 sums in run.CASES order. Input and output words are printed as signed decimal i64. The pinned 85-entry SHA256SUMS hashes to 0d040340495b2905d9ca0a88d9780424b0fda2d31beb6f68d1e36f14468710d6. Only the three referenced data files are consumed and checked.
