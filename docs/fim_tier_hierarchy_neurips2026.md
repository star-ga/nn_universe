# Fisher information hierarchy in deep sequential computation

Paper I. Corrected research draft, 28 November 2026. No arXiv submission. The full historical manuscript, figures, predictions and section numbering are preserved in [the audited revision](https://github.com/star-ga/nn_universe/blob/382a0379725d335c43443fc7a72b071016f69209/docs/fim_tier_hierarchy_neurips2026.md). This revision narrows its claims after reanalysis.

## Abstract

The stored V5 panel exhibits complete rank separation across 46 deep-system and 50 control observations. Some underlying measurements used a substituted denominator. The cutoff of 100 misses a deep observation, and a prospective two-family challenge reverses both class predictions. Raw parameter-diagonal tiers depend on coordinates. For a population log-normal model the log tier grows linearly in the log variance at large variance. At fixed sample size it instead grows linearly in the log standard deviation. Neither limit alone specifies scaling with neural depth. For a causal-chain likelihood, complete-trajectory Fisher can be isotropic at every depth.

## 1. Measurement

For a regular model the Fisher tensor is the model expectation of the score outer product. A loss-gradient square evaluated against observed targets is an empirical statistic. A squared derivative of an eigenvalue or action is a sensitivity with an observable-specific definition. V5 pools their recorded scalar summaries. Its labels describe the historical analysis. Comparing neural and non-neural physics requires a justified common statistical experiment.

For an array of at least two nonnegative finite values, sort the entire vector. Average the largest max(1,floor(n/100)) and the smallest floor(n/2). Record a finite ratio, positive-over-zero, all-zero or invalid numerical result. The latter three carry a null numeric ratio. Never replace a bottom tier with a nonzero subset. The normalized participation ratio divides by the total coordinate count. It is a statistic of the diagonal weights. Effective rank of a full Fisher spectrum is a different measurement. Positive ReLU unit scalings, compensated by inverse outgoing scalings, preserve the network function and alter its parameter-gradient coordinates.

## 2. Original measurements and independence

Five source JSONs supply all 96 observations. The row ledger includes seed, width and training state where applicable, JSON pointers, source hashes, and tier-mean checks. In the stored ranking every deep observation exceeds every control (minimum 88.814812, maximum 85.982551). Thus U = 2300 and AUC = 1.000. At a strict cutoff of 100, sensitivity is 45/46 and specificity 50/50. At 10, six controls cross; at 1000, just 28 deep observations cross. Six of six soft-gate observations report a zero bottom mean and a positive numerator. All six historical finite ratios are invalid under the current definition. For another 60 observations the source lacks the two means needed for this audit. The results reproduce rankings of stored values, rather than a uniform remeasurement. A separate stored larger-size random-matrix sweep already records six control ratios above 100.

Pooling 40 MLP rows across training states, widths and repeated seeds creates pseudoreplication. Collapsing the two MLP conditions to one family leaves two deep and ten control families. Complete family-median separation gives a one-sided permutation tail of 1/66 **conditional on exchangeable family labels**. The selected families do not constitute a random population. Equal-family balanced accuracy at 100 is 0.99375. Resampling whole seed blocks within these fixed families gives a conditional percentile interval of [0.98125,1.000]. Generalization uncertainty for arbitrary architectures is unidentified. In retrospective leave-one-family-out evaluation, we learned a geometric midpoint between the closest training groups and evaluated the excluded family. It missed all six random-matrix rows and eight of 40 MLP rows, or 82/96 correct overall. The old threshold and bootstrap JSONs used artificial per-seed draws; their confidence and significance claims are withdrawn.

## 3. Prospective challenge

A separate registration froze two new Gaussian-output regression families, seeds, inputs, estimator and threshold before execution. The deep four-layer orthogonal linear model had ratios 1.239–1.299 across five draws. The shallow anisotropic model gave 395.23–420.63. The classifier assigned the wrong class in all ten draws. Analytically, for orthogonal weights and isotropic population input, each conditional Fisher diagonal entry averaged over inputs is one. With one input axis scaled by 20 the shallow population diagonal contains repeated entries of 400 on that axis and one on the others. Coordinates, input law and observed outputs determine the result. These designed adversarial families test necessity and sufficiency. They do not estimate a generalization rate over naturally occurring architectures.

## 4. Depth reanalysis

The historical V6 depth data contain atom-at-zero and finite-probe effects. At 1,000 probes, counts alone prove a zero bottom tier in eight of 35 MLP runs, including every run at depth 20. The 4,000-probe sweep has the same eight cases. Both finite and zero-bottom cases occur at depth 12. We retain all stored rows and flag them individually. Finite-fit summaries condition on a finite denominator and cannot describe the unconditional depth response.

At the remaining six depths the leave-one-depth-out root-mean-square errors on the natural log ratio are 2.94 (linear), 4.77 (square root), 6.50 (log depth), 6.99 (exact population formula with fitted v=cL) and 10.76 (constant) at 1,000 probes. At 4,000 probes they are 2.30, 4.11, 5.82, 6.37 and 10.18 respectively. The plug-in population law using recorded positive-entry log variance has RMSE 3.78 and 2.85 respectively. The plug-in uses variance observed at each depth and is a calibration check. Source-specific trained, activation, soft-gate and transformer panels and the full as-stored sensitivity analysis are in the same receipt. Where zero counts are absent there is no certified finite-protocol classification. With few depths, correlated seeds, different parameter counts and tail censoring, fit rankings do not establish an asymptotic neural law.

Historical residual, recurrent, transformer, isometric, tensor-network and production training trajectories remain in the claim ledger with their original sources. They include negative and nonmonotone examples. The stored ViT epoch-zero value of 0.3725 violates top-mean >= bottom-mean for every nonnegative vector and is withdrawn as a tier ratio. Production-scale comparisons require the same parameter scope, statistic and dtype. Original IDs, source revisions and numerical issues remain traceable in claim_manifest.json.

## 5. Limits of the random-matrix argument

Hanin–Nica Theorem 1 studies a fixed unit vector propagated through independent rectangular matrices with independent Bernoulli diagonal masks, unit-variance symmetric atomless iid entries with all moments finite, and specified width-dependent normalization. Its variance parameter is (3/p−1) times the sum of inverse layer widths, plus a first-layer fourth-moment correction depending on the input vector. Its distributional error bound depends on the sum of inverse squared widths and has a stated uniformity regime for p and beta. A product applied to a fixed vector does not give the empirical distribution across weights of squared, probe-averaged loss gradients. Proving such a law would require control of forward activations, reverse signals, sharing, dependence, training, atoms and extremes. [Hanin and Nica, Theorem 1](https://arxiv.org/pdf/1812.05994)

Neural tangent kernel convergence controls an output-space Gram matrix. Even for the scalar network f(x)=abx and x=1, at a=0,b=1 the kernel is 1 while the first weight is zero. A smallest-singular-value lower bound for trained weight matrices requires additional assumptions, initialization tail bounds and perturbations smaller than the relevant smallest singular values with specified probability. The proposed NTK gap closure remains open. [Jacot, Gabriel and Hongler](https://arxiv.org/abs/1806.07572)

## 6. Interpretation

A useful invariant in a specified observation experiment is the spectrum of boundary Fisher relative to complete-data Fisher on identifiable tangent directions. Paper II gives definitions, proofs and a counterexample to a depth-only internal hierarchy. These results do not identify physical geometry. An external simulator that reproduces every accessible distribution is observationally indistinguishable from an intrinsic universe with those distributions.

## Appendix B — Corrected log-normal tier ratio and its limits

Let \(F=\exp(m+sZ)\), \(Z\sim N(0,1)\), \(s>0\), \(v=s^2\), and let \(z_a=\Phi^{-1}(a)\), \(z_b=\Phi^{-1}(b)\) for fixed \(0<b<a<1\). Define \(T\) as the upper conditional mean above quantile \(a\), divided by the lower conditional mean below quantile \(b\).

**Theorem 1 (exact identity, formerly Theorem 1').**
Completing the square in the Gaussian integrals gives
\[
 E[F\mid Z>z_a]=e^{m+s^2/2}\frac{\Phi(s-z_a)}{1-a},
 \qquad E[F\mid Z<z_b]=e^{m+s^2/2}\frac{\Phi(z_b-s)}{b}.
\]
Consequently
\[
 T=\frac{b}{1-a}\frac{\Phi(s-z_a)}{\Phi(z_b-s)}.
\]
The expression extends continuously to \(s=0\); the strict quantile conditioning of a degenerate random variable itself is undefined.

**Corollary 1 (two regimes).** Taylor expansion at \(s=0\), using the derivative of \(\log\Phi\), yields
\[
 \log T=s\left(\frac{\phi(z_a)}{1-a}+\frac{\phi(z_b)}{b}\right)+O(s^2).
\]
This is a SMALL-variance expansion. For \(s\to\infty\), the numerator tends to 1 and Mills' ratio gives
\[
 \log T=\frac{(s-z_b)^2}{2}+\log(s-z_b)+\frac12\log(2\pi)+\log\frac{b}{1-a}+o(1).
\]
Thus \(\log T\sim v/2\). If \(v\sim cL\), \(c>0\), this population model predicts asymptotically linear depth, not square-root depth. The earlier large-depth square-root corollary is withdrawn. Finite samples, atoms at zero, layer mixtures, and correlated parameter gradients need separate analysis. Hanin–Nica's matrix-product result does not establish the population model for the parameter-level Fisher observable.

**Proposition 2 (withdrawn in its unrestricted form).** Consider four equally weighted log-normal populations with common positive variance \(v\), two log-means 0 and two log-means \(M\). For the top 1% and bottom 50% mean ratio, the upper conditional mean grows at least proportionally to \(e^M\). The bottom-half mean is bounded above by the mean of the low-mean half of the mixture: the bottom-half quantile selection minimizes the integral over events of probability one half (allow a random tie break). Thus the ratio diverges, despite zero between-layer variance spread. A bound depending only on the variance spread cannot hold uniformly in layer means. Existing numerical checks on a few mixtures do not prove the bound. Any replacement requires explicit hypotheses controlling means, weights and tails.

**Coordinate counterexample.** In the Gaussian location family with unit covariance, \(F_\theta=I\). Under \(\theta=D\eta\), for positive diagonal invertible \(D\), \(F_\eta=D^2\). Arbitrarily large diagonal tiers can therefore appear in a shallow model without changing its distributions. Conversely, an SPD Fisher tensor can be whitened at a point by a change of coordinates. Coordinate-dependent summary metrics are not intrinsic observables. An independently specified positive reference metric \(G\) transforming by the same congruence gives invariant generalized eigenvalues of \((F,G)\), but no canonical \(G\) is established here.

### A finite-sample limit with different scaling

Condition on n fixed normal draws with ascending order statistics z[1],...,z[n], disjoint top k and bottom b, and log standard deviation s. Finite sums of exponentials are dominated by their largest term as s grows. With distinct draws (probability one), the sample log ratio is s(z[n]−z[b])+log(b/k)+o(1). For a fixed coupled sample, large variance thus gives order sqrt(v), while the population ratio has log of order v. At v=64, n=100, 1000 and 10000, the median sampled log ratios underestimated the population value by 17.23, 13.05 and 10.10 respectively across 32 seeds. This gives a mechanism for an apparent square root in a finite sample. It establishes no crossover location for neural networks.

### A conditional replacement for the pooling bound

Let X be a positive mixture with fixed weights w_j >= 0 summing to one. Couple component j to a common reference positive variable R, and assume finite first moments with sum_j w_j E|X_j−R| <= delta. For upper and lower tail masses t=1−a and b, denote the corresponding tail means U and B, using fractional allocation of ties. Their quantile integrals are suprema and infima of E[Xh] over selectors 0<=h<=1 of mass t or b, divided by that mass. On the coupled space, every such unnormalized objective changes by at most E|X−R|. Hence |U_X−U_R|<=delta/t and |B_X−B_R|<=delta/b. If delta < min(t U_R,b B_R), then

$$
|\log T_X-\log T_R| \le -\log(1-\delta/(tU_R))-\log(1-\delta/(bB_R)).
$$

For log-normal layers use the same normal Z with X_j=exp(m_j+s_j Z), R=exp(m+sZ), and bound delta by the weighted sum of the square roots of E[(X_j−R)^2]. Each squared expectation is exp(2m_j+2s_j²)+exp(2m+2s²)−2exp(m_j+m+(s_j+s)²/2). This explicitly controls the means, variances, weights and tails; the smallness test can fail. The old unrestricted proposition stays retracted. This replacement is a mathematical candidate with a direct proof, awaiting external review.
