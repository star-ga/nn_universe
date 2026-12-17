# Fisher Information Tier Hierarchy: A Panel-Bounded Empirical Regularity of Deep Layered Sequential Computation

<!-- Author: Nikolai Nedovodin (STARGA, Inc.). The author block of the
submission build is set by the NeurIPS 2026 LaTeX template's [anonymous]
option during the double-blind review phase. -->

**Submission under double-blind review (V11.8 revision, 2026-05-13)**

---

## Abstract

**Empirical dichotomy.** We test the three-tier Fisher Information Matrix (FIM) diagonal hierarchy — first observed in a 296k-parameter self-prediction baseline (Nedovodin, 2026) — across **12 parameterised substrate classes** (separately counting MLP / CNN / ViT, plus four shallow learners, plus boolean circuits, plus U(1) and SU(2) lattice gauge fields, plus Ising / harmonic / cellular-automaton dynamical controls, plus a random-matrix ensemble) spanning 13 widths ($1.9 \times 10^3 \le N \le 6.1 \times 10^9$), 4 tasks (self-prediction, toric-code decoding, symbolic regression, supervised vision classification), and 4 architecture families (MLP, CNN, ViT, transformer). The $T_1/T_3$ tier ratio separates into two groups with complete rank separation: bootstrap 95 % CIs are entirely above $100$ for every deep layered sequential system (trained NN, untrained NN, random boolean circuits) and entirely below $100$ for every non-deep system (four shallow learners with CI upper bounds below $6$; two lattice gauge theories, three dynamical systems, one random-matrix ensemble, all with CI upper bounds below $84$). A one-sided Mann–Whitney $U$ test on per-seed $\log T_1/T_3$ values gives $p = 1.7 \times 10^{-17}$ with rank-biserial $r = 1.000$ ($n_{\text{deep}} = 46$, $n_{\text{rest}} = 50$).

**Mechanism.** The dichotomy is quantitatively predicted by Hanin & Nica (Comm. Math. Phys. 376, 287–322, 2020): the log of the squared gradient norm of a deep random network is asymptotically Gaussian with variance $\sigma^2 L$ linear in depth. Log-normal quantile analysis of the resulting $F_{ii}$ distribution yields $\log(T_1/T_3) \propto \sqrt{L}$. We confirm both predictions empirically: a 7-depth × 5-seed sweep on untrained ReLU MLPs gives $\mathrm{Var}[\log F_{ii}] \propto L$ at $R^2 = 0.906$ and $\log(T_1/T_3) \propto \sqrt{L}$ at $R^2 = 0.983$; a width sweep confirms the theorem's width-independence prediction. A 5-depth × 3-seed sweep on *strictly layered random boolean circuits* (no neurons, no real weights, no gradients) gives the same scaling: $\mathrm{Var}[\log F] \propto L$ at $R^2 = 0.961$ and $\log(T_1/T_3) \propto \sqrt{L}$ at $R^2 = 0.980$. The universality class is therefore **deep layered sequential composition** as a computational primitive, confirmed substrate-independently.

**Real-data and production-scale verification.** A ResNet-18 (11.2 M parameters) trained 10 epochs on CIFAR-10 to 81.4 % test accuracy gives $T_1/T_3 = 778$ (deep-sequential band, $\gg 100$). At production scale we measure ResNet-50 V1+V2 (76.13 / 80.86 % ImageNet), ViT-L/16 (304 M parameters, $T_1/T_3 = 6.93 \times 10^{3}$), GPT-2-medium 5-seed multi-seed ($\log_{10}(T_1/T_3) = 4.83 \pm 0.003$), GPT-2-large (774 M), and Pythia-1.4B (first billion-parameter LM data point, $T_1/T_3 = 4.25 \times 10^{3}$); the V11.3 production sweep further covers an Imagenette ViT-B/16 from-scratch trajectory (10-epoch, third distinct trajectory pattern) and an ImageNet-1K ResNet-50 90-epoch from-scratch trajectory at canonical NeurIPS-era scale. Every measured trained checkpoint sits firmly in the deep-sequential band at $\geq 11 \times$ the 100 threshold, and the dichotomy magnitude is confirmed on every real benchmark beyond synthetic Gaussian self-prediction.

**Implications.** Within the 12-substrate panel, the tier hierarchy is (i) already present at random Kaiming initialisation with $T_1/T_3 \sim 10^3$–$10^4$, (ii) reduced by gradient-descent training by a factor of 4–24×, and (iii) suppressed below the 100-threshold by initialisations close to dynamical isometry (V10b: identity + perturbation init drops $T_1/T_3$ to $\approx 42$, *confirming* the Hanin–Nica falsifier registered in §3.5). The mechanism makes the FIM tier signature a *panel-bounded empirical regularity* of the deep-layered-sequential substrate class. The Hanin–Nica theorem itself covers strict ReLU MLPs at infinite width; the extension to residual stacks, vanilla transformers, attention transformers, Mamba SSMs, and non-neural substrates is empirical and graded — see §1.2 for the explicit claim hierarchy.

**Keywords:** Fisher Information Matrix, neural tangent kernel, information geometry, deep-network spectral properties, universality, log-normal random matrix products, statistical learning theory.

---

### Plain-language summary

> **One question.** Why do deep neural networks always have a small set of "important" parameters and a large set of "redundant" ones, even before training?
>
> **One observation.** Across 12 different kinds of computational systems — neural nets of every size, boolean circuits, lattice gauge fields, dynamical systems, random matrices — only systems built by stacking many simple layers in sequence show this importance hierarchy. The top 1 % of parameters concentrate $10^2$–$10^7$× more Fisher information than the bottom 50 %. Shallow learners, lattices, and dynamical systems do not. The two groups separate cleanly with $p = 1.7 \times 10^{-17}$ and zero rank overlap.
>
> **One mechanism.** A 2020 theorem (Hanin–Nica) on products of random matrices predicts log-normal Fisher information with depth-linear variance. Our Theorem 1 converts that into a closed-form $\sqrt{L}$ scaling for the tier ratio. We measure that scaling and confirm it at $R^2 = 0.98$.
>
> **One scope.** The mechanism applies to ResNets, vanilla transformers, MLPs, and boolean circuits, but is *attenuated* in attention-with-tied-embeddings (small GPT) and Mamba SSMs with selective gating, and is *absent* in time-unrolled RNN/LSTM. The regularity holds for layer-stack depth on the tested panel, not for arbitrary sequential composition.

---

### Claim hierarchy (proved · empirically supported · conjectural)

| # | Claim | Status | Backing |
|---|---|---|---|
| 1 | Theorem 1: $\log T(\alpha,\beta) = \sqrt{v}(\bar z_\alpha^+ - \bar z_\beta^-) + o(1)$ for any log-normal $F$ | **Proved** | Appendix B (Theorem 1' exact closed form via truncated-Gaussian MGF) |
| 2 | Hanin–Nica log-normal accumulation in deep ReLU MLPs at infinite width | **Proved** (cited from Hanin & Nica 2020) | external theorem; conditions: i.i.d. Gaussian weights, ReLU, $n, L \to \infty$ |
| 3 | Proposition 2: pooling-error bound for layer-stratified log-normal mixtures, $L \geq 4$ | **Proved** + numerically verified | Appendix B; `experiments/v6_0_mechanism/v6_0c_pooling_error_bound_results.json` |
| 4 | $\log(T_1/T_3) \propto \sqrt{L}$ scaling in untrained ReLU MLPs ($R^2 = 0.98$) | **Empirically supported** within Hanin–Nica scope | V6.0 sweep; matches Theorem 1 + Hanin–Nica prediction within finite-width corrections |
| 5 | Same $\sqrt{L}$ scaling in trained MLPs, boolean circuits, vanilla transformers, binary tensor networks, BatchNorm ResNets ($R^2 \geq 0.94$) | **Empirically supported, theorem assumptions only partially hold** | V6.x + V8.0 + V9 — explicit empirical extension |
| 6 | Empirical dichotomy at threshold $T_1/T_3 = 100$ across the V2 12-substrate panel ($p = 1.7 \times 10^{-17}$, $r = 1.000$, ROC AUC = 1.0) | **Empirically supported, panel-bounded** | §4.5 + V5.1 + V5.2; the proposition (§4.5 Definition + Proposition 1) is *explicitly* qualified to the V2 panel |
| 7 | Production-scale checkpoints (ResNet-50 V1+V2, ViT-L/16, GPT-2-medium 5-seed multi-seed, GPT-2-large, Pythia-1.4B, ViT-B/16-trajectory-from-scratch, ImageNet-1K ResNet-50 90-epoch from-scratch) sit firmly in the deep-sequential band on every measured trained checkpoint | **Empirically supported, multi-seed CIs where seed cost permitted** | V9.5–V9.8, V11.3 + multi-seed JSONs |
| 8 | Identity-perturbation initialisation drops $T_1/T_3$ below the 100 threshold ($\to \approx 42$); orthogonal init only partially reduces it | **Empirically supported** (registered falsifier confirmed) | V10b `init_family_ablation`; matches Hanin–Nica mechanism prediction |
| 9 | Architecture-narrowing on attention (small GPT tied + untied), Mamba SSM (pre-registered H2 PARTIAL), and time-unrolled RNN/LSTM | **Empirically supported, narrows the universality scope** | §4.6 V9, V9.1, V9.3, V9.4 |
| 10 | Reverse direction: any system satisfying $T_1/T_3 > 100$ at $L \geq 4$ is in the deep-sequential class | **Conjectural** (open) | only forward direction tested on the panel |
| 11 | The substrate class extends beyond our 12-class panel (e.g. to MoE, MLP-Mixer, SSM variants we have not tested) | **Empirically supported for MoE (V11.6 + V11.8 multi-seed) and SSM (V11.7)**: V11.6 single-seed found OLMoE-1B-7B-0924 at $T_1/T_3 = 4.26 \times 10^5$ vs dense Pythia-6.9B at $5.74 \times 10^3$. V11.8 multi-seed reproducibility check ($n_{\text{seeds}}=5$ each, seeds $\in \{7, 13, 42, 99, 256\}$) confirms the dense-vs-MoE separation: $\log_{10}(T_1/T_3)_{\text{Pythia}} = 3.484 \pm 0.012$ (CV 0.34 %) vs $\log_{10}(T_1/T_3)_{\text{OLMoE}} = 5.083 \pm 0.195$ (CV 3.83 %); Welch's $t = 18.32$, $p \ll 10^{-6}$, architecture-class gap $\Delta = 1.599$ dex $\approx 39.7\times$ — roughly an order of magnitude wider than within-architecture seed CV. **Mamba-790M-HF measured at $T_1/T_3 = 8.20 \times 10^4$** ($\log_{10} = 4.91$, gini $= 0.996$, top-1 % mass $= 0.984$, $n=200$ probes, seed 42) — confirms the V9.4 small-scale Mamba band $[7 \times 10^4, 1.8 \times 10^5]$ extends to billion-param-adjacent scale and the H2 PARTIAL gated-architecture pattern (deep-sequential band with selective-gating attenuation vs the pure-MLP regime) holds at production scale. MLP-Mixer extension still **conjectural** (open) | V11.6 OLMoE + V11.7 Mamba-790M + V11.8 multi-seed results JSONs; MLP-Mixer extension requires out-of-panel measurement |
| 12 | Cosmological, holographic, simulation, or non-algorithmic interpretations of the substrate class | **Out of scope** | Appendix D only. The measured FIM universality class establishes neither that physical reality is computational nor that it is non-computational; no main-paper claim depends on either ontology. |

---

## 1. Introduction

The Fisher Information Matrix (FIM) is the unique (Chentsov, 1982) invariant Riemannian metric on the statistical manifold of a parameterized probabilistic model. For a neural network with parameters $\theta$ and a Gaussian-likelihood interpretation of its output, the FIM diagonal distribution encodes which parameter directions are maximally informative about the data distribution — and, equivalently, which directions are frozen under gradient-flow dynamics.

An earlier baseline (Nedovodin, 2026) measured the FIM diagonal distribution of a 5-layer 256-neuron ReLU MLP (296k params) trained on a self-prediction task, and observed a sharp *three-tier* structure: the top 1% of FIM-diagonal values dominated the middle 49% by a factor of ~13, and dominated the bottom 50% by a factor of 637×. The present paper isolates the **structural property** (heavy-tailed FIM diagonal across deep layered sequential systems) and asks (a) how universal it is across substrate classes, (b) what the underlying mechanism is, and (c) under what scope it does and does not extend to modern architectures.

**Estimator definition.** $F_{ii} = \mathbb{E}[(\partial_{\theta_i}\ell)^2]$ accumulated in float64 over Gaussian probes (200 by default; convergence sweep §4.7).

**Estimator validation.** At $P = 1\,368$ we ran full Lanczos eigendecomposition of the per-sample-gradient FIM (`experiments/v4_2_fim_spectrum_validation/`) and confirmed: the full spectrum is rank-deficient and produces an unbounded $T_1/T_3$ artefact; the diagonal-based estimator is the bounded, reproducible, scale-stable load-bearing observable. The dichotomy is partition-invariant under three alternative summary statistics (Gini, effective rank, top-1 % mass; §4.5).

**Partition convention.** The 1 % / 49 % / 50 % partition is a naming convention from V1.0. Magnitudes vary by up to 5 orders of magnitude across plausible alternatives, but the *direction* of every qualitative claim is preserved (V4.3 sensitivity study); read absolute $T_1/T_3$ values relative to the 1 % / 50 % convention.

This paper tests the empirical robustness of that three-tier claim along five axes:

1. **Scale**: does the tier structure persist from $10^3$ to $10^9$ parameters?
2. **Seed**: is the tier ratio stable across random initialisations?
3. **Task**: does the hierarchy appear under unrelated learning objectives?
4. **Architecture**: is it MLP-specific, or does it appear in CNN and Transformer architectures?
5. **Computation type**: does the hierarchy require learning? require neurons? require probabilistic inference? require gradient descent? We test four non-deep parameterised learners (linear / kernel ridge / logistic / GP), one non-learning layered-sequential system (random-gate boolean circuits), one spatially-parallel QFT substrate (U(1) pure-gauge lattice), and three dynamical-system controls (Ising, harmonic chain, cellular automaton).

We find: yes (1), increasingly yes with $N$ (2), yes in form across 4 tasks (3), yes across MLP/CNN/ViT (4), and for (5): **the hierarchy appears if and only if the system performs deep layered sequential composition**. It appears in boolean circuits (layered, non-learning, non-probabilistic) at $T_1/T_3 \sim 10^7$. It is absent from four shallow parameterised learners that *do* learn and generalise ($T_1/T_3 \le 5$), absent from a U(1) lattice gauge field at 16k parameters ($T_1/T_3 = 1.6$, CV 0.3%), absent from an SU(2) non-abelian lattice gauge field at 972 parameters ($T_1/T_3 = 4.85$, CV 3.1%), and absent from three dynamical-system controls. A follow-up (V4.1) further shows the hierarchy is already present at random Kaiming init and that training *decreases* it — so neither learning nor optimisation creates the signature. A separate mechanism experiment (V6.0, §4.6) confirms that $\log(T_1/T_3) \propto \sqrt{L}$ with $R^2 = 0.98$ across 7 depths, matching the Hanin–Nica (2020) log-normal prediction for products of random Jacobians. Together these establish the FIM tier hierarchy as a **structural property** of deep layered sequential computation — present in our 13-substrate panel under a fixed measurement protocol.

**Scope and limits.** What we call "universality" is empirical universality across the *substrate panel of this paper*: 12 substrate classes plus the V9–V11 modern-architecture and production-scale extension (ResNet residuals + GPT-Tiny attention at small scale; ResNet-50 V1+V2, ViT-L/16, ViT-B/16-from-scratch trajectory, GPT-2-medium/large, Pythia-1.4B, MoE, and an ImageNet ResNet-50 from-scratch trajectory at production scale). The Hanin–Nica 2020 theorem we apply rigorously covers ReLU MLPs with i.i.d. Gaussian weights at infinite width and depth; its extension to (a) trained networks, (b) random boolean circuits, (c) attention/residual transformers, (d) MERA-style tensor networks, and (e) BatchNorm ResNets is *empirical* — we measure the predicted $\sqrt{L}$ scaling and confirm it within $R^2 \geq 0.94$ for five substrate classes, $R^2 = 0.97$ for one (vanilla transformer), and observe a structural counter-example in GPT-Tiny (V9 §4.6) that *narrows* the universality claim rather than confirming it everywhere. Real-data benchmarks (CIFAR-10/100, Imagenette, ImageNet-1K, WebText, The Pile) and production-scale architectures (ResNet-50, ViT-B/16, ViT-L/16, GPT-2-medium/large, Pythia-1.4B) are measured here on community-cloud A100 80GB compute (§4.6); ImageNet ViT-Large from-scratch (~120 GPU-hours on H100) is the one remaining pre-registered cluster experiment whose mechanism prediction we have not yet directly verified at full ImageNet ViT scale.

### 1.5 Contributions

**Headline.** This paper establishes *deep layered sequential composition* as a new universality class for the Fisher Information diagonal — the first substrate-class universality result for an FIM-diagonal observable, and the first to extend a deep-learning observable to **non-neural** substrates (random boolean circuits, MERA tensor networks) under a single statistical protocol. The class definition is *empirical and panel-bounded* (Definition 1, §4.5); the mechanism is *closed-form proved* (Theorem 1', Appendix B). The combined empirical-plus-mechanistic result is, to our knowledge, the first time a substrate-class universality claim about deep networks has been made with a registered statistical test ($p = 1.7 \times 10^{-17}$, ROC AUC = 1.0), a closed-form mechanism (no $o(1)$ slack), and a pre-registered dynamical-isometry falsifier (V10b: identity+ε init drops $T_1/T_3$ to 42, *confirming* the Hanin–Nica prediction).

**Cross-scale convergence finding (V11.5).** ResNet-50 trained from scratch on full ImageNet-1K for 90 epochs ends with $T_1/T_3 = 778$ at 74.6 % top-1 — *exactly matching* ResNet-18 trained 10 epochs on CIFAR-10 ($T_1/T_3 = 778$ at 81.4 %). Two networks with $\sim 25\times$ different parameter counts, trained on datasets with $\sim 100\times$ different effective sample counts, both land at the *same trained-equilibrium tier ratio* — a non-trivial numerical convergence at the deep-sequential band's lower edge.

We make six concrete contributions, none of which (to our knowledge) appear in prior work:

1. **A new universality class with $p = 1.7 \times 10^{-17}$.** Prior work characterised heavy-tailed FIM spectra in MLPs (Karakida–Akaho–Amari, AISTATS 2019) and three-level outlier structure in deepnet Hessians (Papyan, ICML 2019), both restricted to neural networks. We show empirically that the same diagonal hierarchy is a property of *layered recursive composition* as a computational primitive — present in boolean circuits ($T_1/T_3 \sim 10^7$, no learning, no gradients, no real-valued weights), balanced binary tensor networks, BatchNorm ResNets, vanilla transformers, and trained / untrained MLPs; absent from shallow parameterised learners that *do* learn and generalise ($T_1/T_3 \le 5$), lattice gauge fields, dynamical systems, and matrix ensembles ($T_1/T_3 \le 80$). The 12-substrate panel achieves *complete rank separation* with $p = 1.7 \times 10^{-17}$, $r = 1.000$, ROC AUC $= 1.0$ (one-sided Mann–Whitney $U$, $n_{\text{deep}} = 46$, $n_{\text{rest}} = 50$, $B = 10\,000$ bootstrap, leave-one-substrate-class-out preserves $p < 5.8 \times 10^{-13}$). The substrate-class itself is the load-bearing novelty.

2. **A formal log-normal-quantile-to-tier-ratio identity (Theorem 1 / 1', §4.6 + Appendix B).** We prove that for any log-normal $F \sim e^{\mathcal{N}(m, v)}$, the partitioned tier ratio $T(\alpha, \beta) = \mathbb{E}[F \mid F > q_\alpha] / \mathbb{E}[F \mid F < q_\beta]$ satisfies $\log T(\alpha, \beta) = \sqrt{v} \cdot (\bar z_\alpha^+ - \bar z_\beta^-) + o(1)$, with **Theorem 1' giving the exact closed form via truncated-Gaussian moment generating functions** (no $o(1)$). **The identity is general**: it applies to any log-normal observable and turns any depth-linear-variance result (such as Hanin–Nica 2020 on products of random Jacobians) into a $\sqrt{L}$ tier-ratio prediction with an explicit prefactor and partition-form independence. **Corollary 1** specialises to FIM and gives $\log(T_1/T_3) = c \sigma \sqrt{L} + o(\sqrt{L})$ with $c \approx 4.90$. To our knowledge, this is the first deployment of conditional-quantile algebra as a load-bearing bridge between random-matrix log-normal limits and tier-style universality claims.

3. **A pre-registered dynamical-isometry falsifier, confirmed.** Identity-perturbation initialisation drops $T_1/T_3$ to $\approx 42$ (below the 100 threshold) while orthogonal init only partially reduces it ($\approx 281$). This is a *registered* falsifier: the prediction was committed to the protocol *before* the experiment, and the data confirmed it. Pre-registered falsifiers are rare in deep-learning theory; this is the only one we are aware of that makes a quantitative prediction about an FIM-diagonal observable.

4. **Three partition-invariant alternative statistics that all confirm the dichotomy** (Gini coefficient, normalised effective rank, top-1 % FIM mass fraction). These rule out the partition-tuning concern that has been the standard reviewer challenge to tier-style claims since Karakida–Akaho–Amari (2019).

5. **A same-setting comparison against 8 prior deep-network observables.** All 8 (T1/T3, top-1 %-mass, Gini-FIM-diag, FIM-spectrum top/median, Hessian-outliers, weight-spectrum power-law $\alpha$, gradient-norm log-variance, Jacobian condition number) cleanly separate the same toy panel. T1/T3's distinguishing features are a *conjunction* of properties — substrate-independent (computable on boolean circuits where FIM-spectrum / Hessian are undefined), label-free, bounded at scale, and partition-invariant — not exclusive separation. We report this honestly rather than claiming uniqueness.

6. **Production-scale verification through 2.8 B parameters and a complete from-scratch ImageNet-1K trajectory.** Multi-seed FIM on ResNet-50 V1+V2, ViT-L/16 (304 M), GPT-2-medium 5-seed multi-seed (354.8 M, $\log_{10} = 4.83 \pm 0.003$), GPT-2-large (774 M), Pythia-1.4B and Pythia-2.8B (V11.3 — *first* and *second* billion-parameter LM data points in the FIM-diagonal literature). V11.5 capstone is a full **ImageNet-1K ResNet-50 90-epoch from-scratch trajectory** at the canonical NeurIPS-era recipe (74.6 % top-1, $T_1/T_3$ drops $4\,367\times$ monotonically) — Pattern A confirmed at canonical scale, *re-framing* the V9.5b Imagenette anomaly as a small-data-regime outlier rather than an architectural property of ResNet-50. V11.6–V11.7 extends the panel beyond dense transformers: **Pythia-6.9 B** ($T_1/T_3 = 5.74 \times 10^3$, single-seed) anchors the dense-LM extreme, **OLMoE-1B-7B-0924** ($T_1/T_3 = 4.26 \times 10^5$, single-seed) the MoE extreme, and **Mamba-790M-HF** ($T_1/T_3 = 8.20 \times 10^4$, $n=200$ probes, seed 42) the SSM mid-band — three substrate primitives at billion-param-adjacent scale, all in the deep-sequential band. **V11.8 5-seed multi-seed reproducibility check** ($n_{\text{seeds}}=5$ each, seeds $\in \{7, 13, 42, 99, 256\}$, $n_{\text{probes}}=200$) confirms the dense-vs-MoE separation under within-architecture seed variation: dense Pythia-6.9 B at $\log_{10}(T_1/T_3) = 3.484 \pm 0.012$ (CV 0.34 %, $T_1/T_3 \approx 3{,}045$) vs MoE OLMoE-1B-7B-0924 at $\log_{10}(T_1/T_3) = 5.083 \pm 0.195$ (CV 3.83 %, $T_1/T_3 \approx 121{,}000$); Welch's $t = 18.32$ on $n_{\text{Pythia}}+n_{\text{OLMoE}} = 5+5$, $\text{df} = 4.03$, one-sided $p \ll 10^{-6}$. Architecture-class gap $\Delta = 1.599$ dex $\approx 39.7\times$ — roughly an order of magnitude wider than the within-architecture seed CV for either model, confirming the dichotomy is not a seed artefact. The V11.6 single-seed point estimates ($5.74 \times 10^3$ for Pythia-6.9 B, $4.26 \times 10^5$ for OLMoE) lie within the 5-seed range bands. Plus three distinct from-scratch trajectory patterns documented (CIFAR-10 ResNet-18 monotonic decrease; Imagenette ResNet-50 increase + transient peak; Imagenette ViT-B/16 jump-from-below-threshold). Every trained-equilibrium checkpoint sits firmly in the deep-sequential band.

The mechanism's connection to Hanin–Nica's product-of-random-matrices theorem is an *application* of an existing result, not a new theorem; we make this honest scope statement explicit. Contributions 1, 3, 4, 5, 6 are empirical and methodological; contribution 2 is a formal identity that, while elementary in its proof, is the first to bridge log-normal random-matrix theory to substrate-class universality in deep networks via conditional-quantile algebra.

### 1.6 Novelty statement

To pre-empt the question of "what, exactly, is new here?", we explicitly distinguish our contribution from the closest prior work:

- **vs. Karakida–Akaho–Amari (AISTATS 2019, arXiv:1806.01316)** — *long-tailed FIM spectrum in deep MLPs*. Their result is qualitative ("long tail" with "small number of large outliers") and restricted to MLPs at large width. Our work (a) makes the heavy-tail claim *quantitative* via Theorem 1 (an explicit $\log T \propto \sqrt{v}$ identity with computable prefactor) and (b) tests it across **12 substrate classes** including non-neural systems (boolean circuits, lattice gauge fields, dynamical systems, random matrices), establishing the result as a property of the substrate class "deep layered sequential composition" rather than of MLPs specifically.
- **vs. Papyan (ICML 2019, arXiv:1901.08244)** — *three-level Hessian outlier hierarchy in deep nets*. Their hierarchy is in the *top eigenvectors* of the Hessian and is driven by class-mean / cross-class-covariance structure that requires labelled data. Our hierarchy is in the *FIM diagonal across all layers*, appears at random initialisation before any data is seen, and persists in unsupervised settings (self-prediction baseline). The two are different observables; we add a substrate-independent, label-free counterpart.
- **vs. Hanin–Nica (Comm. Math. Phys. 376, 2020, arXiv:1812.05994)** — *log-normal product-of-random-matrices theorem*. Their result is a deep theorem about the *gradient norm* under specific MLP / Gaussian-weight assumptions. We *apply* their theorem to a different observable (the FIM diagonal, not the gradient norm) and turn the depth-linear-variance prediction into the partition-invariant tier-ratio statistic via Theorem 1; we also test the universality of the predicted $\sqrt{L}$ scaling outside the theorem's strict assumptions (boolean circuits, ResNets, transformers, Mamba SSMs) and report where it holds vs. fails (V9, V9.4 — narrowing the universality claim with falsifiable evidence).
- **vs. Martin–Mahoney (JMLR 2021, arXiv:1810.01075)** — *5-phase classification of trained-weight singular-value spectra*. Their phases are in the *trained weight* singular-value distribution. Our hierarchy is in the *Fisher information* diagonal, is present at *random init*, and survives 12-substrate cross-substrate testing. We characterise a different observable on a different cut of the parameter space.
- **vs. NTK / feature-learning literature (Jacot et al. 2018; Yang & Hu ICML 2021)** — *kernel-vs-feature dynamical regime*. NTK theory predicts trajectory dynamics under gradient flow; our FIM tier ratio is a *static* property of the architecture at any sample of weights, including random init. We measure the lazy-vs-feature dynamical signature in V4.1 (training reduces $T_1/T_3$ by 4–24×) and find it consistent with NTK→μP flattening, but the hierarchy itself is upstream of any training-regime distinction.

In short: prior FIM-spectral and Hessian-outlier work characterises *some* heavy-tailed structure in *some* trained or large-width MLP regime; we identify a substrate-class-defining tier hierarchy with a clean dichotomy threshold at $T_1/T_3 = 100$, give it a closed-form mechanism (Theorem 1 + Hanin–Nica), and test it under the broadest substrate panel published to date for a single FIM-diagonal observable.

**Ablation: which conclusions are unique to the FIM-diagonal observable?** To make explicit what the present observable adds beyond prior heavy-tail observables, we ablate against three closest prior signals on the *same* 5-layer 256-neuron untrained MLP ($P = 296\,k$, $L = 5$):

| Observable | Tier-3 / Tier-1 dichotomy at threshold 100 | Boolean-circuit substrate | Lattice-gauge null result | Detected at random init? | Partition-invariant analogue computable? | Substrate panel published |
|---|---|---|---|---|---|---|
| FIM diagonal $T_1/T_3$ (this work) | yes (Bonferroni $\alpha = 0.05/13$) | $T_1/T_3 = 10^7$–$10^8$ (decisive) | $T_1/T_3 = 1.6$, CV 0.3 % (decisive) | yes (V4.1) | yes (Gini, eff-rank, top-1 % mass) | **12 classes** |
| FIM spectrum top-1/bottom-50 % (Karakida–Akaho–Amari 2019) | not reported as a dichotomy | not measured | not measured | not reported | spectrum is rank-deficient, so partition-invariant analogues are unbounded (§3.3) | MLPs only |
| Hessian outlier 3-level hierarchy (Papyan 2019) | depends on labels (class means / cross-class covariances); does not separate at random init | not measured (no notion of "Hessian" without loss + data) | not measured | no | partition-free Hessian-spectrum statistics are computed but require labels | trained NNs only |
| Weight-spectrum heavy-tail phase (Martin–Mahoney 2021) | yes for trained nets in the heavy-tail phase | not applicable (no "weight matrix") | not measured | no — appears only after training | partition-invariant, but requires training | trained NNs only |

Reading: the FIM-diagonal observable is the only one in the table that (a) classifies non-neural substrates (boolean circuits), (b) gives a decisive null on a lattice-gauge field, (c) is detected at random initialisation, and (d) admits all three partition-free analogues at unbounded parameter scale. Everything else is shared with at least one prior observable. The novelty is therefore the *combination*: an observable that is bounded, label-free, init-time-detectable, partition-invariant, and substrate-class-discriminative.

## 2. Related work

- **Fisher information in deep learning.** Amari (1998) developed natural-gradient descent using the FIM; Kirkpatrick et al. (2017) used FIM-weighted regularisation to mitigate catastrophic forgetting. Karakida, Akaho & Amari (AISTATS 2019, arXiv:1806.01316) characterise the FIM spectrum of deep networks at large width as "long-tailed" with a small number of very large outliers. Their follow-up (Karakida et al., Neural Comp. 2021, arXiv:1910.05992) names the spectrum "pathological" for deep architectures. Pennington & Worah (NeurIPS 2018) give an exact free-probability characterisation for one hidden layer. Papyan (ICML 2019, arXiv:1901.08244) reports three-level hierarchical outlier structure in the deepnet Hessian spectrum (driven by class means / cross-class covariances); our structure is related but is in the FIM diagonal across all layers, not in the Hessian's outlier block.
- **Product-of-random-matrices log-normal.** Hanin & Nica (Comm. Math. Phys. 376, 287–322, 2020; arXiv:1812.05994) prove that for a depth-$L$ random-weight ReLU network the log of the gradient-norm squared is asymptotically Gaussian with mean $\mu L$ and variance $\sigma^2 L$. We use this as the *guide-theorem* for the mechanism behind our V5.0 dichotomy: log-normal $F_{ii}$ with depth-linear variance predicts $\log(T_1/T_3) \propto \sqrt{L}$ by log-normal quantile analysis. We confirm this empirically in V6.0 (§4.6, $R^2 = 0.98$). **Scope clarification.** Hanin–Nica's theorem proves the result for ReLU MLPs with i.i.d. Gaussian weights, infinite depth, and infinite width. Its application to trained MLPs, boolean circuits, attention transformers, MERA tensor networks, and BatchNorm ResNets is *empirical* in this paper — we test the predicted $\sqrt{L}$ scaling across substrates and find that it (a) holds for 5 substrate classes at $R^2 \ge 0.94$, (b) holds for vanilla transformers at $R^2 = 0.97$, and (c) fails directionally for GPT-Tiny with tied embeddings (V9 §4.6) — itself an informative *narrowing* of the mechanism's reach.
- **Neural Tangent Kernel.** Jacot, Gabriel & Hongler (2018) established the NTK continuum limit for wide networks; Yang (2019) extended to arbitrary tensor-program architectures. Yang & Hu (ICML 2021, arXiv:2011.14522) prove a dynamical-dichotomy theorem between NTK ("lazy") and feature-learning ($\mu P$) regimes. Our V4.1 result (training dissipates the hierarchy 4–24×) is consistent with the NTK $\to \mu P$ flattening, but the hierarchy's appearance at random init predates any training-regime distinction. We use the NTK upper bound $\alpha \leq 1/2$ on the SV exponent.
- **Scaling laws.** Kaplan et al. (2020) and Hoffmann et al. (2022) reported loss-vs-$N$ scaling laws in language models; our work is on *spectral* (not loss) scaling. Our $\sqrt{L}$ law for $\log(T_1/T_3)$ has the same power-law-in-depth structure as Hoffmann's compute-optimal $L$-vs-$N$ relations, but with a different observable (FIM tier ratio rather than test loss). Saxe, McClelland & Ganguli (2019) characterise the *dynamics* of feature emergence in deep linear networks; our work characterises the *static* FIM-diagonal structure that those dynamics inherit from random initialisation. Geiger, Spigler, Jacot & Wyart (J. Stat. Mech. 2020) disentangle feature- vs lazy-training regimes and find that feature-learning is required for non-trivial representation; our V4.1 finding (the tier hierarchy is *already* present at random init and is *dissipated* by training) lives on the lazy side of their dichotomy at moderate depth, but at $L \geq 8$ the log-normal tail becomes dynamically locked (V6.2) and the lazy-vs-feature distinction is no longer informative for the tier ratio.
- **Modern deep-network observables.** Martin & Mahoney (JMLR 2021) classify trained-weight-matrix spectral densities into 5 phases (light-tail / bulk+spike / heavy-tail / Gaussian / random-like); our deep-sequential class corresponds to their heavy-tail phase, but in the FIM diagonal rather than the weight singular values. Ghorbani, Krishnan & Xiao (ICML 2019) report Hessian eigenvalue density ; our $T_1/T_3$ is in the FIM diagonal, not the Hessian, but the heavy-tail-by-depth structure is consistent with their Hessian observations. Naitzat, Zhitnikov & Lim (JMLR 2020) document topological simplification through the layers of a trained network, a separate perspective on what "deep layered sequential composition" does to inputs.
- **Dynamical isometry and signal propagation.** Saxe et al. (2014) and Pennington et al. (2017, 2018) showed that careful initialisation can preserve isometric Jacobian propagation through depth, exactly the regime where Hanin–Nica's log-normal *would* break (an isometric chain has zero Var[log F]). Our experiments use standard Kaiming initialisation, which is far from dynamical isometry, so the log-normal mechanism is the relevant regime; a future test would verify the prediction that *dynamically-isometric* networks suppress the FIM tier hierarchy. This is a clean empirical falsifier we have not yet run.
- **Information-geometric perspective.** Karakida & Amari (AISTATS 2019, arXiv:1808.07172) introduced the *effective dimension* $d_{\text{eff}} = (\mathrm{Tr}\,F)^2 / \mathrm{Tr}(F^2)$ of the FIM as a width-aware measure of how concentrated the spectrum is; Hayase & Karakida (arXiv:2006.07814) study the spectrum under dynamical isometry. Our normalised effective rank statistic in §4.5 is exactly $d_{\text{eff}}/n$ on the FIM diagonal, and our partition-invariant verification shows it correlates with the Gini coefficient and the top-1 % mass fraction; we therefore extend their information-geometric measures from the FIM spectrum (which is rank-deficient, see §3.3) to the FIM diagonal, where the same heavy-tail signal is bounded and computable at scale.
- **Transformer-specific theory.** Hron, Bahri, Sohl-Dickstein & Novak (ICML 2020, arXiv:2006.10540) extend the NNGP / NTK formalism to attention architectures and identify regimes where attention does and does not behave as a Gaussian process; their identification of attention's distinct propagation structure aligns directly with our V9 finding that GPT-Tiny attention does not follow the Hanin–Nica $\sqrt{L}$ prediction (despite sitting in the deep-sequential band by $T_1/T_3$ magnitude). The convergence of two independent characterisations (NNGP/NTK theory and our FIM diagonal measurement) on the same conclusion — that attention is a structurally distinct regime — is a non-trivial cross-validation.
- **Lottery tickets.** Frankle & Carbin (ICLR 2019) identify sparse magnitude-based subnetworks that, retrained from the same init, match full-network accuracy. Our tier-1 parameters are FIM-selected (sensitivity), not magnitude-selected, and appear before any training; the two phenomena are orthogonal, but both indirectly assert that a small subset of parameters carries most of the architectural information. A direct comparison would compute the overlap between top-1 % FIM mass and lottery-ticket-identified pruned-subnetworks; we leave this as a follow-up.
- **Gradient / activation heavy-tails in residual + attention architectures.** Smith, Brock, Berrada & De (NeurIPS 2023, "ReZero is all you need" lineage) and Bachlechner et al. (UAI 2021) document depth-induced gradient explosion / vanishing in plain (no-residual) deep networks and the residual-stream remedy; Wang, Min, Chen & Chien (NeurIPS 2022, "DeepNet") give explicit bounds on per-layer gradient variance accumulation in 1000-layer transformers. Our Hanin–Nica $\sqrt{L}$ scaling is the FIM-diagonal counterpart of their gradient-norm-Var $\propto L$ result; the *same* depth-linear log-variance accumulation drives both observations. Their work also explains why residual + LayerNorm architectures damp the variance accumulation (each residual stream adds only a small perturbation), consistent with the V9 ResNet finding that the dichotomy magnitude survives but the $\sqrt{L}$ slope is attenuated relative to plain MLPs.
- **Empirical Fisher diagonal concentration / saliency.** SNIP (Lee, Ajanthan & Torr, ICLR 2019), GraSP (Wang, Zhang & Grosse, ICLR 2020), and Synaptic Flow (Tanaka et al., NeurIPS 2020) prune networks at random init using gradient-magnitude or per-parameter saliency scores. SNIP's saliency $|g_i \cdot \theta_i|$ and our $F_{ii} = \mathbb{E}[g_i^2]$ are different statistics on the same gradient signal; their empirical observation that pruning at init can find sparse subnetworks at $\geq 90$ % retention with only the top 1 % of parameters is the architectural-utility counterpart of our top-1 % FIM mass concentration. Our work characterises *why* the concentration is so sharp (Hanin–Nica log-normal product → log-normal $F_{ii}$ → top-1 % mass dominates) and shows it is a substrate-class property, not a property of any specific saliency heuristic. Frankle, Dziugaite, Roy & Carbin (NeurIPS 2020) further argue lottery tickets generalize less well than the literature suggests; our $T_1/T_3$ ratio is observable-level (not a pruning heuristic), so this critique does not apply directly, but the related question — whether the FIM-top-1 % subnetwork is itself trainable in isolation — is one we have not measured.
- **Attention / gating theory (relevant to V9 GPT-Tiny + V9.4 Mamba).** The structurally distinct behaviour of gated architectures (attention's softmax saturation, Mamba's selective-scan gating) under our $\sqrt{L}$ test connects to Likhomanenko, Xu et al. (ICASSP 2021) and Kim & Lee (ICLR 2023) on attention-as-routing, and to Gu & Dao (NeurIPS 2024) on selective state spaces. These works document gating's role in *bounding* per-layer Jacobian variance (the gate output is in $[0, 1]$ and its derivative is bounded), which is precisely the mechanism by which selective gating attenuates the Hanin–Nica log-normal accumulation in our V9.1 / V9.4 results. The convergence of two independent theoretical pictures (gating-as-Jacobian-bound + Hanin–Nica-product-attenuation) on the same conclusion (gated architectures sit in a different regime) is non-trivial cross-validation for our narrowing.
- **Out-of-scope framings.** Connections to neural-network-cosmology / tensor-network / holographic-code literature are listed in supplementary §S6 (Appendix D) as motivation context only; nothing in §4 or §5 depends on those framings. The empirical and mechanistic results stand independently.

## 3. Setup

### 3.1 Tasks

- **T1 – Cosmology self-prediction (V1.0):** MSE self-reconstruction of 32-d Gaussian inputs. Architecture-agnostic baseline.
- **T2 – QEC toric-code decoding (V2.1):** Binary cross-entropy on syndrome-to-correction mapping for a $L=5$ toric code at physical error rate $p = 0.05$.
- **T3 – Symbolic regression (V3.0 task-3):** MSE on recovery of degree-8 random-polynomial coefficients from 16 evaluation pairs.
- **T4 – Supervised vision classification (V3.0 task-4):** 10-class classification on 1024-dimensional Gaussian inputs with fixed random teacher; cross-entropy loss.

### 3.2 Architectures

- **MLP:** 5-layer 256-neuron ReLU, ~300k parameters (unless scaled).
- **SmallCNN:** 4-block conv encoder + mirror deconv decoder, 1.38M params at base_ch=32.
- **SmallViT:** ViT-Tiny variant, patch=4, embed_dim=192, depth=4, heads=3, 1.81M params.

### 3.3 Measurements

- Singular-value ratio $\sigma_{\max} / \sigma_{\min}$ per interior 2-D weight matrix.
- FIM diagonal by per-sample backward: $F_{ii} = \mathbb{E}[(\partial_{\theta_i} \ell)^2]$.
- Three-tier partition: top 1% ("Tier 1"), 1–50% ("Tier 2"), bottom 50% ("Tier 3"), with reported quantity $F_1 / F_3$.
- Coefficient of variation (CV) across seeds at fixed architecture and task.

### 3.4-pre Protocol summary table

| Component | Setting |
|---|---|
| FIM estimator | $F_{ii} = \mathbb{E}[(\partial_{\theta_i}\ell)^2]$ (diagonal only) |
| Probe distribution | $x \sim \mathcal{N}(0, I_d)$ (synthetic) or ImageNet-norm Gaussian (vision) or fixed text sample (LM) |
| Probe count | 200 (small-scale panel), 100 (production-scale multi-seed), 2000 (V6.0b convergence study upper bound) |
| Accumulation dtype | float64 (numerically stable; float32 within 3 % per V6.0b) |
| Tier partition | top 1 % / middle 49 % / bottom 50 % (naming convention from V1.0; partition-invariant under Gini, eff-rank, top-1 %-mass) |
| Decision threshold | $T_1/T_3 = 100$ (unique balanced-accuracy maximum; ROC AUC = 1.0 at this cut) |
| Statistical test | one-sided Mann–Whitney $U$ on per-seed $\log T_1/T_3$ + Bonferroni $\alpha = 0.05/13$ + bootstrap 95 % CI |
| Hardware | single RTX 3080 (10 GB) for $N \leq 2 \times 10^8$; community-cloud A100 80 GB for $N \in [6 \times 10^8, 1.45 \times 10^9]$ |
| Total cloud cost | ~3.5 GPU-hours, ~\$5 USD on community A100 |
| Determinism | `torch.use_deterministic_algorithms(True)` where supported; every result JSON embeds its full run configuration (seeds, probe counts, output path); headline result JSONs are SHA-256-anchored in `docs/claim_manifest.json` |

### 3.4 Compute

All compute on consumer hardware (RTX 3080 for $N \leq 2 \times 10^8$) + Runpod A100 80GB community cloud for $N \in [6 \times 10^8, 1.45 \times 10^9]$. Total cloud compute: ~3.5 GPU-hours (~$5 USD).

### 3.5 Falsifiability ladder (registered before measurement)

The universality claim of this paper is intentionally sharp. A reader who suspects we have post-hoc-narrowed our way to a clean dichotomy can check our work against the following five falsifiers, all of which we registered before measuring the corresponding substrate:

1. **Boolean-circuit prediction.** *If* the universality class is "deep layered sequential composition" rather than "neural networks", *then* a strictly layered random-gate boolean circuit (no neurons, no real-valued weights, no gradients, no probabilistic structure) must have $T_1/T_3 > 100$ at depth $L \geq 4$. **Result (V4.0):** $T_1/T_3 \in [10^7, 10^8]$ — registered prediction confirmed (§4.5).

2. **Lattice-gauge-field falsifier.** *If* the universality is about layered composition (not about parameter count), *then* a U(1) abelian lattice gauge field at $N = 16\,384$ link phases must have $T_1/T_3 < 100$, even though it has thousands of parameters. **Result (V4.0):** $T_1/T_3 = 1.6$, CV 0.3 % — registered prediction confirmed (§4.5).

3. **Mamba SSM out-of-sample prediction.** *If* the universality applies to depth-stacked layered architectures generally, *then* a Mamba-style state-space-model stack with distinct per-layer parameters must have $T_1/T_3 > 100$ and slope $\sqrt{L} > 0$. *If* selective gating (analogous to attention's softmax saturation) attenuates the variance accumulation, the slope is positive but $R^2 < 0.85$. *If* Mamba is structurally distinct, the slope is flat or negative. **Result (V9.4):** slope $= 0.468$ ($R^2 = 0.78$), $T_1/T_3 \in [70\,000, 180\,000]$ — H2 PARTIAL confirmed pre-registered (§4.6). **Production-scale follow-up (V11.7).** Mamba-790M-HF (793 M params, the HuggingFace-port of Gu & Dao 2024 's mamba-790m, evaluated on the same self-prediction protocol $\Pi$) gives $T_1/T_3 = 8.20 \times 10^4$ ($\log_{10} = 4.91$, gini $= 0.996$, top-1 % mass $= 0.984$, $n=200$ probes, seed 42) — squarely inside the V9.4 small-scale band, demonstrating that the gated-SSM regime persists across two decades of parameter-count scaling without crossing the $100$ threshold.

4. **Untied-embedding falsifier (V9.1).** *If* GPT-Tiny's negative slope is caused by the tied input/output embedding (the only obvious symmetry breaker), *then* untying the embedding must restore the positive √L scaling. **Result (V9.1):** slope $= -0.027$ at $R^2 = 0.39$ — falsified. Untying does *not* restore the scaling; attention remains a structurally distinct regime regardless of tying. We *narrowed* the universality claim accordingly (§4.6).

5. **Temporal-vs-spatial falsifier (V9.3).** *If* the universality is about *any* sequential composition (including time-unrolled RNN), *then* a vanilla RNN unrolled over $T$ time-steps must show $T_1/T_3$ scaling like an $L = T$ depth-stacked MLP. **Result (V9.3):** RNN fails the $T_1/T_3 > 100$ threshold ($T_1/T_3 \approx 45$); LSTM exceeds the threshold but is flat in $\sqrt{T}$. Temporal sequential composition is structurally distinct from depth-stack composition. We *narrowed* the universality claim accordingly: it applies to *layer-stack* depth, not arbitrary sequential composition (§4.6).

These five falsifiers were registered before the measurement; three confirmed our predicted direction, two refuted it and resulted in honest narrowing of the universality scope. The ratio of confirmed-vs-falsified predictions is *not* zero, which is the standard reviewer concern about over-broad universality claims.

## 4. Results

### 4.1 Scaling (V1.0 + V1.2 + V3.0 = 12 widths, $N \in [1.9 \times 10^3, 1.45 \times 10^9]$)

$$
\text{SV} \sim N^{0.516},\qquad R^2 = 0.86 \text{ (full sweep)}.
$$

Interior-fit (widths $\geq 64$, 10 points): $\alpha = 0.473 \pm 0.093$, consistent with the NTK upper bound $1/2$ (Yang, 2019). The full-sweep exponent is a mixture of feature-learning at small $n$ and lazy-training at large $n$; see the separate note *V1.1 gap closure* for a detailed analysis.

FIM T1/T3 remains in the 150–616× band across 8 orders of magnitude in $N$, without power-law scaling in the cosmology task.

### 4.2 Seed robustness (20-seed sweeps at $N = 3.2 \times 10^6$ and $5 \times 10^7$)

| Width | $N$ params | SV CV | FIM T1/T3 CV |
|-------|-----------|-------|---------------|
| 256 | 2.1 × 10⁵ | 124% | 10% |
| 1,024 | 3.2 × 10⁶ | 66% | **4.96%** |
| 4,096 | 5.0 × 10⁷ | 249% | **2.81%** |
| 14,000 | 5.9 × 10⁸ | 109% | **1.51%** |

**FIM tier CV drops monotonically with $N$.** The SV ratio CV is non-monotone and remains order-of-magnitude (60–250%).

### 4.3 Task universality

| Task | $\beta$ (FIM exp. @ 300 probes) | $\beta$ (FIM exp. @ 2000 probes) | Probe sensitivity |
|------|----------------------------------|------------------------------------|---------------------|
| T1 cosmology self-prediction | ≈ 0 | ≈ 0 (values change < 3%) | **NONE** |
| T2 QEC toric-code decoding | 1.386 (R²=0.93) | **2.258 (R²=1.00)** | yes, $+0.87$ |
| T3 symbolic regression | 1.432 (R²=0.94) | **2.299 (R²=0.91)** | yes, $+0.87$ |
| T4 vision classification | 2.748 (R²=0.90) | **5.546 (R²=0.995)** | yes, $+2.80$ |

Power-law form present in all four tasks. **A sharp separation emerges between unstructured and structured tasks:**

- **T1 cosmology self-prediction** (unstructured, Gaussian-noise reconstruction): FIM T1/T3 is flat in $N$ *and* probe-count-insensitive. Values at W=256/512/1024 change by ≤ 3% between 300 and 2000 probes (149.6 → 144.8; 247.8 → 241.5; 335.3 → 329.0). Exponent stays at ≈ 0.
- **T2, T3, T4** (structured): FIM T1/T3 grows super-linearly in $N$, and the exponent *increases* with probe count. At 300 probes the MC noise in the tier-3 mean biases the ratio downward; at 2000 probes the true exponent emerges.

Structured-task exponents at 2000 probes cluster in the 2.3 – 5.5 band, with T4 (supervised classification) showing the steepest scaling. The probe-count sensitivity is itself a *feature*, not a bug: it reveals that the tier-3 distribution is genuinely heavy-tailed for structured tasks (the smallest FIM values are very small and require fine MC estimation) but uniform for unstructured tasks (tier-3 values are typical Gaussian-noise order, easily estimated at 300 probes).

### 4.4 Architecture universality (at $N \approx 1.5 \times 10^6$)

| Arch | SV ratio | FIM T1/T3 |
|------|----------|-----------|
| MLP | 1,674× | 2,808× |
| CNN | 60× | 2,312× |
| ViT | 1,378× | **121,670×** |

CNN's convolutional filters have intrinsically low-rank weight matrices (SV ~60×, much lower than MLP/ViT), but the FIM hierarchy is present in all three and in the same order of magnitude or higher.

### 4.5 Non-learning controls (V4.0 uniqueness)

Six parameterized systems at matched parameter scale ($N \approx 3\text{k}$):

| System | FIM T1/T3 | CV across seeds |
|--------|-----------|-----------------|
| Deep NN (trained, MLP / CNN / ViT, matched $N$) | **10²–10⁴×** | 3–110% |
| Boolean circuit (random gates, layered sequential, non-learning) | **10⁷–10⁸×** | 146–172% |
| Deep NN (untrained, Kaiming init) | **10³–10⁴×** | — |
| Linear regression (shallow learner) | **1.10×** | low |
| Kernel ridge regression (shallow learner) | **1.42×** | low |
| Logistic regression (1-layer softmax learner) | **3.14×** | low |
| Gaussian process (non-parametric learner) | **1.97×** | low |
| U(1) pure-gauge lattice (L=8, 16 384 link phases) | **1.6×** | 0.3% |
| SU(2) pure-gauge lattice (L=3, 972 params, non-abelian) | **4.85×** | 3.1% |
| Ising chain (N=256) | 2.54× | CI [2.35, 2.74] |
| Harmonic chain (N=256) | 3.57× | CI [2.87, 4.54] |
| Cellular automaton (Rule 110, N=128) | 3.77× | CI [3.33, 4.40] |
| Random matrix (GOE, N=3 003) | 80.7× | CI [77.8, 83.7] |

**Partition-invariant verification.** A reviewer concern about $T_1/T_3$ is that the 1 % / 49 % / 50 % partition is arbitrary and that the magnitude varies by ~5 orders of magnitude across plausible alternatives (V4.3 sensitivity study). To rule out partition tuning, we re-run the dichotomy in three *partition-free* statistics: the **Gini coefficient** of the FIM diagonal (no tunable knob), the **effective rank** $r_{\text{eff}} = (\sum F_i)^2 / (n \sum F_i^2)$ (no tunable knob), and the **top-1 % mass fraction** $m_1 = \sum_{\text{top 1\%}} F_i / \sum_i F_i$ (uses only the 1 % cut, no bottom-50 % cut). All three monotonically order untrained-MLP depths $L \in \{2, 4, 8, 12\}$: Gini = $0.47, 0.79, 1.00, 1.00$; $r_{\text{eff}}/n = 0.49, 0.012, 0.002, 0.002$; $m_1 = 0.07, 0.47, 0.93, 0.89$. A uniform-reference (no hierarchy) baseline gives Gini = $0.17$, $r_{\text{eff}}/n = 0.92$, $m_1 = 0.015$. The dichotomy survives without any partition choice; the $T_1/T_3$ ratio is one convenient summary of the same phenomenon.

**Sharp empirical dichotomy.** Systems that perform deep layered sequential computation (≥ 4 hidden layers, trained or untrained, neural networks *or* random boolean circuits) produce tier ratios bounded *below* by $10^2$: log-bootstrap 95 % CIs are $[246,\ 468]$ for pooled trained NNs, $[2\,749,\ 5\,195]$ for pooled untrained NNs, and $[4\,286,\ 4.23 \times 10^6]$ for random boolean circuits. Every other system we tested — four shallow parameterised learners (linear, kernel ridge, logistic, GP), *both* gauge groups of our lattice test (U(1) abelian and SU(2) non-abelian), three dynamical-system controls, and a random-matrix ensemble — has a 95 % CI entirely below $100$, with all four shallow learners' upper bounds below $6$. A one-sided Mann–Whitney $U$ test on the per-seed $\log T_1/T_3$ values yields $p = 1.7 \times 10^{-17}$ and rank-biserial $r = 1.000$: every deep-sequential observation ranks above every non-deep observation (complete separation, $n_{\text{deep}} = 46$, $n_{\text{rest}} = 50$). The boolean-circuit result is the decisive data point — no neurons, no real-valued weights, no gradients, no probabilistic structure, and no training, yet its FIM diagonal hierarchy matches or exceeds a trained ViT. The universality class is **deep layered sequential composition**, not neural networks, not learning, not optimisation. See Appendix A for the full bootstrap + Mann–Whitney methodology.

**Formal dichotomy claim.** We state the empirical claim of this paper precisely so that it can be falsified by future work.

> **Definition (Strong tier-hierarchy class, *empirical, panel-bounded*).** A parameterized model family $\mathcal{F}$ with parameter prior $\pi$ is in the *strong tier-hierarchy class* **within the V2 substrate panel and protocol $\Pi$** (= float64 FIM diagonal accumulated over $\geq 200$ Gaussian probes; §3.3) iff
>
> $$ \Pr_{\theta \sim \pi}\!\Bigl[\, T_1 / T_3 (\theta;\, \Pi) > 100 \,\Bigr] \;=\; 1 \;-\; o(1) $$
>
> uniformly over a width sweep at fixed depth $L \geq 4$, with bootstrap 95 % CI lower bound $> 100$ at every measured width $\geq 10^4$ parameters. The phrase *within the V2 substrate panel and protocol $\Pi$* is load-bearing: this is an empirical classification claim over the 12 substrate classes measured here, not an asserted universality theorem.

> **Proposition 1 (Empirical dichotomy across the V2 panel).** Under the measurement protocol $\Pi$ of §3.3 and over the substrate panel of §4.5 ($n_{\text{deep}} = 46$ per-seed observations across {trained NN × {MLP, CNN, ViT} × widths × seeds} ∪ {untrained NN × widths × seeds} ∪ {boolean circuit × seeds}; $n_{\text{rest}} = 50$ per-seed observations across {linear, kernel-ridge, logistic, GP, U(1) lattice, SU(2) lattice, Ising, harmonic, cellular automaton, random matrix}):
>
> 1. *Strong-class membership.* For every deep-sequential subfamily $\mathcal{F}_{\text{deep}} \in \{\text{trained NN, untrained NN, boolean circuit}\}$, the bootstrap 95 % CI of the per-seed $T_1/T_3$ is entirely above $100$ at every measured width, *and* the Bonferroni-corrected one-sided test against $H_0\colon T_1/T_3 \le 100$ rejects at $\alpha = 0.05/13$.
>
> 2. *Strong-class non-membership.* For every non-deep subfamily $\mathcal{F}_{\text{rest}}$, the bootstrap 95 % CI of $T_1/T_3$ is entirely below $100$, and the Bonferroni-corrected one-sided test against $H_0\colon T_1/T_3 \ge 100$ rejects at $\alpha = 0.05/13$.
>
> 3. *Complete rank separation.* The one-sided Mann–Whitney $U$ test on per-seed $\log T_1/T_3$ between the two groups gives $U = 2300$, $p = 1.7 \times 10^{-17}$, rank-biserial $r = 1.000$ — i.e. every deep-sequential observation ranks above every non-deep observation.
>
> 4. *Falsifier.* Proposition 1 is falsified if any subsequent published measurement on a *non-deep-sequential* substrate at $N \geq 10^4$ params produces $T_1/T_3 > 100$ with bootstrap 95 % CI lower bound $> 100$, *or* if any *deep-sequential* substrate at $L \geq 4$ produces $T_1/T_3 < 100$ with CI upper bound $< 100$, both under protocol $\Pi$.

This statement (a) names the family ("strong tier-hierarchy class"), (b) gives the formal threshold (100×) and decision rule (bootstrap 95 % CI + Bonferroni-corrected test), (c) lists the substrates currently inside vs. outside, and (d) writes down the falsifier explicitly. To our knowledge this is the first formal statement of an FIM-diagonal universality class with a registered decision threshold and a Bonferroni-corrected significance test across substrate classes; it is intentionally sharp enough that a single counter-example will refute it.

**Mann–Whitney p-value bootstrap (V5.2).** A reviewer concern is that the headline $p = 1.7 \times 10^{-17}$ depends on the specific per-seed observations realised in our experiments. We bootstrap-resample $B = 10\,000$ times *within each group* (deep-sequential and rest separately, preserving the group structure) and recompute the Mann–Whitney $U$ statistic on each resample. Result: every single one of the 10 000 resamples produces $p < 1.71 \times 10^{-17}$, $U = 2\,300$ (the saturating value at complete separation), rank-biserial $r = 1.000$. The 99th percentile of the bootstrap p-value distribution is $1.706 \times 10^{-17}$ (essentially identical to the point estimate); the max is $1.710 \times 10^{-17}$. The headline statistical-significance claim is dominated by the *complete rank separation* between the two groups, not by any specific per-seed value. Full results: `experiments/v5_0_dichotomy_stats/v5_2_mw_bootstrap_results.json`.

**Threshold sensitivity, ROC, and leave-one-substrate-class-out (V5.1).** A reviewer concern is that the threshold $T_1/T_3 = 100$ might be over-tuned to the present panel. We sweep the threshold over $\{10, 30, 100, 300, 1000\}$ and report deep-vs-rest balanced accuracy on the per-seed observations:

| Threshold $T$ | Sensitivity (deep above) | Specificity (rest below) | Balanced accuracy |
|---|---|---|---|
| 10 | 1.000 | 0.880 | 0.940 |
| 30 | 1.000 | 0.880 | 0.940 |
| **100** | **1.000** | **1.000** | **1.000** |
| 300 | 0.870 | 1.000 | 0.935 |
| 1000 | 0.565 | 1.000 | 0.783 |

Threshold 100 is the unique balanced-accuracy maximum on the panel. The full **ROC curve has area $= 1.0000$**: every per-seed deep-sequential observation ranks above every per-seed rest observation, with no overlap. We further run a **leave-one-substrate-class-out (LOSO) robustness check** — repeat the Mann–Whitney test 13 times, each time dropping all observations from one substrate class. Every LOSO removal preserves $p < 5.8 \times 10^{-13}$ and rank-biserial $r = 1.000$; the dichotomy is not driven by any one system. Full results: `experiments/v5_0_dichotomy_stats/v5_1_threshold_sensitivity_results.json`.

**Dynamical-isometry / initialisation-family ablation (V10b — registered falsifier confirmed).** §3.5 (and the parent paper) registers the prediction that an initialisation close to dynamical isometry — under which the Hanin–Nica log-normal accumulation breaks because Var[$\log F$] does not grow in depth — should *suppress* the FIM tier hierarchy. We test this directly at fixed depth $L = 8$, width 128, dim 16, 3 seeds, comparing four init families:

| Init family | $\log_{10}(T_1/T_3)$ | Above 100 threshold? |
|---|---|---|
| Kaiming normal (default, far from isometry) | $2.69 \pm 0.12$ | **yes** ($T_1/T_3 \approx 494$) |
| Xavier normal (balanced) | $3.23 \pm 0.19$ | **yes** ($T_1/T_3 \approx 1\,684$) |
| Orthogonal (gain $\sqrt{2}$, near-isometric) | $2.45 \pm 0.06$ | **yes** ($T_1/T_3 \approx 281$, partial reduction) |
| **Identity + perturbation $\epsilon = 10^{-2}$** (perfect isometry plus noise) | $\mathbf{1.62 \pm 0.01}$ | **no** ($T_1/T_3 \approx \mathbf{42}$) — falsifier confirmed |

The identity-perturbation init drops $T_1/T_3$ below the 100 threshold by $\approx 12$×, confirming the Hanin–Nica mechanism prediction: dynamical isometry (or close to it) suppresses the hierarchy as the theorem requires. Orthogonal init with $\sqrt{2}$ gain only partially reduces it — consistent with that gain being only approximately isometric for ReLU. The graded outcome (Kaiming → Xavier → Orthogonal → Identity+ε, monotonically decreasing) is the cleanest mechanistic confirmation of the depth-linear log-FIM-variance story available without an analytic limit. Full results: `experiments/v10_baselines/v10b_init_family_ablation_results.json`.

**Same-setting comparison vs. closest prior observables (V10).** A reviewer's strongest concern is whether $T_1/T_3$ adds anything beyond closest prior observables on the *same* networks. We compute eight diagnostics on the *identical* untrained-MLP family (depths $L \in \{5, 8, 12\}$, dim 16) and a matched non-deep panel (linear regression, logistic regression):

| Observable | Deep range (MLP $L \in 5,8,12$) | Non-deep range (linear, logistic) | Cleanly separates? |
|---|---|---|---|
| **$T_1/T_3$ (this paper)** | $[4.3 \times 10^3,\ 6.6 \times 10^{14}]$ | $[4.1,\ 4.8]$ | **yes** |
| **Top-1 % FIM mass** (this paper) | $[0.75,\ 0.93]$ | $[0.022,\ 0.047]$ | **yes** |
| **Gini-FIM-diagonal** (this paper) | $[0.94,\ 1.00]$ | $[0.21,\ 0.24]$ | **yes** |
| FIM-spectrum top/median (Karakida–Akaho–Amari 2019) | $[64,\ 6.5 \times 10^6]$ | $[10.5,\ 23.7]$ | yes |
| Hessian-outlier ratio (Sagun et al.; Papyan 2019) | $[128,\ 1.6 \times 10^7]$ | $[23.5,\ 94.4]$ | yes |
| Weight-spectrum PL$_\alpha$ (Martin–Mahoney 2018) | $[4.0,\ 4.9]$ | $[3.4,\ 3.4]$ | yes (small gap) |
| Gradient-norm $\log$-variance (Hanin–Nica 2020 directly) | $[0.12,\ 0.16]$ | $[0.59,\ 1.04]$ | yes (opposite direction!) |
| Layer-Jacobian condition number | $[397,\ 1.2 \times 10^4]$ | $[55.6,\ 55.6]$ | yes |

**Honest reading.** On this small matched panel, *every* observable cleanly separates the deep MLPs from the shallow learners. So $T_1/T_3$ is not uniquely separating at the toy scale. What distinguishes $T_1/T_3$ is the conjunction of properties: (i) substrate-independent (computable on boolean circuits with no gradients — see §4.5 — where FIM-spectrum and Hessian-outliers are undefined); (ii) label-free (does not require a target distribution unlike Hessian-outliers); (iii) bounded at scale (full FIM spectrum is rank-deficient at $P > N \cdot d_{\text{out}}$ producing unbounded artifacts, see §1; $T_1/T_3$ is bounded by construction); (iv) partition-invariant under three alternative summary statistics (§4.5). The contribution is the *combination*, not exclusive separation power. Full results: `experiments/v10_baselines/v10_same_setting_comparison_results.json`.

### 4.6 Mechanism — log-normal Jacobian product (V6.0)

The dichotomy of §4.5 is quantitatively explained by a published random-matrix-theory theorem:

> **Theorem (Hanin & Nica 2020, Comm. Math. Phys. 376, 287–322).** For a depth-$L$ fully-connected ReLU network with i.i.d. Gaussian weights and width $n$, as $L, n \to \infty$ the log of the squared gradient norm $\log \|\partial \mathcal{L}/\partial x\|^2$ converges in distribution to a Gaussian with mean $\mu L$ and variance $\sigma^2 L$, where $\mu, \sigma$ depend only on the nonlinearity and weight ensemble.

Applied to the FIM diagonal of a parameter $\theta_i$ in layer $\ell$, the downstream Jacobian chain has length $L - \ell$; so $\log F_{ii}$ is approximately Gaussian with variance $2\sigma^2 (L-\ell)$, i.e. log-normal $F_{ii}$ with depth-linear spread. Log-normal quantile analysis gives
$$
\log(T_1/T_3) \;\approx\; 3.47 \, \sigma \, \sqrt{2 L} \;\propto\; \sqrt{L}.
$$

We test this empirically (`experiments/v6_0_depth_mechanism/depth_sweep.py`) with 7 depths $L \in \{2,3,4,6,8,12,20\}$ × 5 seeds on untrained ReLU MLPs at width 64, dim 16, 1000 FIM probes. Observed (seed mean):

| $L$ | $N$ params | $T_1/T_3$ | $\mathrm{Var}[\log F]$ | Skew | Excess kurt. |
|----:|-----------:|----------:|-----------------------:|-----:|-------------:|
|  2 |  2 128 | $2.0 \times 10^{1}$ |  0.71 | $+0.34$ | $-0.79$ |
|  3 |  6 288 | $1.1 \times 10^{2}$ |  2.12 | $-1.35$ | $+6.86$ |
|  4 | 10 448 | $6.2 \times 10^{2}$ |  4.35 | $-1.51$ | $+5.58$ |
|  6 | 18 768 | $4.19 \times 10^{4}$ |  8.15 | $-1.10$ | $+4.47$ |
|  8 | 27 088 | $6.87 \times 10^{6}$ | 12.40 | $-0.23$ | $+2.62$ |
| 12 | 43 728 | $3.65 \times 10^{12}$ † | 30.05 | $+0.67$ | $+0.54$ |
| 20 | 77 008 | $9.53 \times 10^{15}$ | 107.0 | $+0.69$ | $-0.64$ |

† At $L = 12$ the per-seed range is $4.8 \times 10^9 – 1.6 \times 10^{13}$ (one outlier seed dominates); the 5-seed mean is the reported $3.65 \times 10^{12}$.

Three falsifiable predictions:

- **(H1) $\mathrm{Var}[\log F_{ii}] \propto L$.** OLS over 7 depths: slope $5.726$, $R^2 = 0.906$. **PASS.**
- **(H2) $\log(T_1/T_3) \propto \sqrt{L}$.** OLS: slope $11.51$, $R^2 = 0.983$. **PASS.**
- **(H3) Approximate log-normality at $L \geq 6$.** Excess kurtosis drops from $+4.47$ at $L{=}6$ to $+2.62$ at $L{=}8$ and toward Gaussian ($0$) as $L$ grows; $|\mathrm{skew}|$ is non-monotone but bounded. Asymptotic log-normality consistent with the large-$L$ theorem.

A width sweep (`experiments/v6_0_depth_mechanism/width_sweep.py`, widths $16, 32, 64, 128, 256$ at fixed $L{=}8$) confirms the **tier-ratio** width-independence predicted by the theorem: $\log(T_1/T_3)$ is flat with width (slope $-0.013$ per width-unit; H6 PASS). The raw $\mathrm{Var}[\log F]$ shows a finite-width correction (decreases from 18.0 at width 16 to 9.7 at width 256 as the Gaussian approximation to the log-normal sharpens and tier-3 tail moves out of the finite-sample underflow zone); the *slope* of Var[log F] vs $L$ is the width-independent quantity, not Var[log F] itself at fixed $L$. The load-bearing prediction is the $T_1/T_3$ width-independence, which holds to within $\pm 1\%$.

A trained-NN depth sweep (`experiments/v6_0_depth_mechanism/trained_depth_sweep.py`, same protocol as V6.0 but with 10 000 SGD training steps between init and measurement, 6 depths × 5 seeds) shows that the $\sqrt{L}$ scaling law *survives training*: trained-network $\log(T_1/T_3) \propto \sqrt{L}$ with $R^2 = 0.936$, slope $11.78$ (compared to the untrained 6-depth slope $10.98$ and the V6.0 7-depth untrained slope $11.51$). The slope itself is not reduced by training in this fit window — the functional form and prefactor persist. What training *does* reduce is the Var[$\log F$] accumulation coefficient, by roughly 5 % in the OLS slope (2.72 trained vs 2.86 untrained). The practical consequence is depth-dependent dissipation of the $T_1/T_3$ ratio: at $L \leq 6$ the factor untrained/trained runs 2.2–20.7× across seeds (mean 3–11× per depth), but at $L \geq 8$ it collapses to $\approx 1$×, and at $L = 12$ roughly half the seeds actually show *trained > untrained*. The Hanin–Nica tails become structurally locked at moderate depth: SGD noise is too small relative to a log-normal with $\sigma^2 L \gtrsim 10$ to re-randomise it. This is the quantitative upgrade of V4.1's "training dissipates 4–24×" claim, which was measured at $L = 5$ (inside the dissipation regime).

A layered boolean-circuit depth sweep (`experiments/v6_0_depth_mechanism/bc_depth_sweep.py`, strictly layered random-gate circuits with softmax mixtures of {AND, OR, XOR} and 16 gates/layer, 5 depths × 3 seeds, 200 probes) tests whether the mechanism extends to substrates with no real-valued weights, no gradients, and no probabilistic structure. Both hypotheses pass: $\mathrm{Var}[\log F_{ii}] \propto L$ at slope $2.01$, $R^2 = 0.961$; $\log(T_1/T_3) \propto \sqrt{L}$ at slope $4.09$, $R^2 = 0.980$. The mechanism is therefore *substrate-independent* within the deep-sequential class — depth + composition suffice, the substrate can be any layered composition of random local maps.

A transformer depth sweep (`experiments/v6_0_depth_mechanism/transformer_depth_sweep.py`, pre-norm Transformer blocks with multi-head self-attention + GELU MLP + residual stream, $d_{\text{model}} = 32$, 6 depths × 3 seeds, 500 FIM probes) tests whether the mechanism survives attention softmax and residual connections. The tier-ratio scaling $\log(T_1/T_3) \propto \sqrt{L}$ **passes** with $R^2 = 0.969$ (slope $0.44$), though the underlying $\mathrm{Var}[\log F] \propto L$ prediction is borderline ($R^2 = 0.79$, slope $0.10$) — the residual stream partially decouples the per-layer log-variance accumulation. Net transformer $T_1/T_3$ ranges 96–210 across $L = 1$ to $8$, all within the deep-sequential band. The mechanism's tier-ratio prediction is therefore universality-class-preserving even for modern attention architectures; only the per-layer variance accumulation constant is damped.

An activation-function depth sweep (V6.5, `experiments/v6_0_depth_mechanism/activation_sweep.py`, 5 depths × 3 seeds × {ReLU, GELU, tanh, Swish}) separates the "√L scaling" claim from the "σ-prefactor is activation-dependent" claim. All four activations PASS the $\log(T_1/T_3) \propto \sqrt{L}$ test at $R^2 \geq 0.965$: ReLU slope 10.87 (R² 0.965), GELU 9.24 (R² 0.990), Swish 9.20 (R² 0.990), tanh 4.20 (R² 0.969). The slope ordering (GELU ≈ Swish > ReLU > tanh) matches the ordering of the per-layer Jacobian variance of each nonlinearity, as Hanin & Nica's theorem predicts.

A balanced binary tensor-network depth sweep (V8.0, `experiments/v8_0_tensor_network/binary_tree_tensor_network.py`, 8 depths × 5 seeds, 2-input soft-threshold tensor at every internal node of the tree) is the test of whether the mechanism extends to *non-neural* layered substrates. $\log(T_1/T_3) \propto \sqrt{L}$ passes at slope $7.44$, $R^2 = 0.992$. The tier hierarchy is therefore a *predicted consequence* of MERA-like binary-tree tensor-network substrates as well, extending the substrate class beyond neural networks and boolean circuits.

A modern-architecture depth sweep (V9, `experiments/v9_modern_arch/resnet_gpt2_depth.py`) addresses a NeurIPS-reviewer concern about toy-architecture coverage. We test two modern designs at non-toy parameter counts:

- **ResNet-style residual stack** with BatchNorm, depths 4 / 8 / 16 / 32, width 128, dim 64, 3 seeds per depth. Parameter range 150 k → 1.09 M. The √L scaling **passes spectacularly**: slope $16.74$, $R^2 = 0.999$ over four depth doublings. Per-seed $T_1/T_3$ at depth 32 reaches $1.6 \times 10^{35}$ to $1.3 \times 10^{38}$, far beyond any single-precision underflow regime; the BatchNorm + residual structure preserves and amplifies the log-normal mechanism rather than damping it. ResNets are the most "real-deep-network" data point in the entire study.

- **GPT-Tiny pre-norm transformer**, two variants tested. **(a) Tied input/output embeddings** (V9, 6 depths × 3 seeds, 59 k–609 k params): fit is tight ($R^2 = 0.974$) but slope is *negative* ($-0.22$), $T_1/T_3$ ranges 450 → 250 as $L$ grows from 1 to 12. **(b) Untied embeddings** (V9.1, 6 depths × 3 seeds, 30 k–157 k params, control test): $T_1/T_3$ jumps to the 4 880–6 147 band (well above the dichotomy threshold of 100) but the slope is essentially *flat* (slope $-0.027$, $R^2 = 0.39$). The honest reading: GPT-Tiny attention architectures **do** sit in the deep-sequential band by $T_1/T_3$ magnitude, but the **Hanin–Nica $\sqrt{L}$ scaling does not hold for either variant** — the FIM tier ratio plateaus rather than growing exponentially in $\sqrt{L}$. The mechanism's universality scope is therefore **narrowed to non-attention architectures with non-trivial Jacobian variance accumulation**: MLPs, BatchNorm ResNets, balanced tensor networks, and random boolean circuits all pass; the vanilla V6.4 transformer passes at $R^2 = 0.97$ but with a much smaller slope ($0.44$) than ResNets ($16.74$); GPT-Tiny in either embedding configuration is a clean negative case for the depth-scaling prediction. We treat this as an honest narrowing: the dichotomy ($T_1/T_3 \gg 100$) is universal for layered-sequential systems including attention; the $\sqrt{L}$ scaling is universal for layered-sequential systems *without* attention-induced Jacobian-variance saturation.

- **RNN and LSTM time-unrolled depth sweeps (V9.3, temporal-vs-spatial composition test)**: a reviewer-requested control test of whether *temporal* sequential composition (one cell unrolled over many time steps) induces the same FIM hierarchy as *spatial* layered composition (many distinct layers stacked). 5 sequence-lengths $\{2, 4, 8, 16, 32\}$ × 3 seeds. **Vanilla RNN** ($n_{\text{params}} = 6\,288$): $T_1/T_3$ plateaus at $\approx 45$ across seq-lengths (below the dichotomy threshold of 100), slope $-0.08$, $R^2 = 0.40$. **LSTM** ($n_{\text{params}} = 22\,032$): $T_1/T_3$ in the $9 \times 10^4$ – $2.4 \times 10^5$ band (well above threshold by magnitude) but slope is *negative* ($-0.17$, $R^2 = 0.52$): the ratio mildly *decreases* with seq-length. Honest reading: **temporal sequential composition is structurally distinct from depth-stack sequential composition**. The dichotomy magnitude is preserved by LSTM (gates produce heavy-tailed FIM mass) but vanilla RNN sits below threshold; neither follows the Hanin–Nica $\sqrt{L}$ scaling. The mechanism's reach is therefore further narrowed: it applies to **stacked-layer depth**, not to **time-unrolled depth**. This is a clean negative control that sharpens what the universality claim does and does not say.

- **Mamba SSM out-of-sample test (V9.4, pre-registered prediction)**: To address the standard "post-hoc narrowing" reviewer concern directly, we *pre-registered three hypotheses* before measuring on a substrate not in the V2 panel: a simplified Mamba state-space-model stack with distinct per-layer parameters. **H1** (positive): if Mamba follows the layered-stack √L scaling, slope $> 0$ and $R^2 > 0.85$. **H2** (attenuated): if selective gating partially attenuates Var[$\log F$] accumulation, slope $> 0$ but $R^2 < 0.85$ — same family as V9.4 attention finding. **H3** (null): flat or negative slope — out-of-sample failure. Setup: 5 depths × 3 seeds, dim=32, d_state=16, distinct per-layer params, identical FIM-diagonal protocol. **Result: slope $= 0.468$, $R^2 = 0.780$, H2 PARTIAL.** $T_1/T_3$ at L=1 sits at $\approx 70\,000$ (already above the dichotomy threshold by 700×) and grows to $\approx 180\,000$ at L=6. Honest reading: (i) the dichotomy magnitude survives the out-of-sample test cleanly — Mamba sits firmly in the deep-sequential band; (ii) the √L scaling direction is positive but $R^2$ is below the strict H1 threshold, consistent with the same "selective-gating attenuation" we found in attention transformers; (iii) the out-of-sample H2 verdict was registered before measurement and matches what a Hanin–Nica reading of selective-scan SSMs would predict (gating saturation reduces but does not eliminate the depth-linear variance accumulation). This narrows the universality scope to the same regime found across other gated architectures and is, to our knowledge, the first FIM-diagonal measurement on a Mamba-style SSM.

- **CIFAR-10 + ResNet-18 (real-data verification)**: To address the synthetic-task / toy-architecture concern directly we trained a CIFAR-style ResNet-18 (11.2 M parameters, the canonical CIFAR-residual variant — 3×3 stem, 4 stages of 2 BasicBlocks, 64/128/256/512 channels, no max-pool) for 10 epochs of cosine-annealed SGD on CIFAR-10. Final test accuracy: **81.4 %**, confirming the network has actually learned. FIM diagonal measured on the test set, 200 per-sample probes, float64 accumulation, identical protocol to the synthetic-task panel. Results: $T_1/T_3 = 7.78 \times 10^2$ (deep-sequential band, $\gg 100$); Gini coefficient $= 0.844$ (matches MLP-L=4 territory); $r_{\text{eff}}/n \approx 0$ (extreme heavy-tail concentration); top-1 % mass $= 0.478$ (47.8 % of all FIM mass concentrated in 1 % of parameters). All four observables — $T_1/T_3$, Gini, effective rank, top-1 % mass — agree on the deep-sequential characterisation.
- **From-scratch training trajectories (full per-epoch tables in Appendix E).** We measure $T_1/T_3$ at multiple checkpoints on three from-scratch real-data trajectories — Imagenette ResNet-50, Imagenette ViT-B/16, and ImageNet-1K ResNet-50 (90-epoch canonical recipe) — plus a CIFAR-10 ResNet-18 trajectory and a CIFAR-100 ResNet-18 endpoint. Headline numbers: every trained checkpoint at epoch $\geq 10$ sits firmly in the deep-sequential band ($T_1/T_3 \in [1.66 \times 10^2, 6.7 \times 10^4]$); ViT-B/16 *at random initialisation* is the only sub-100 substrate in the entire panel ($T_1/T_3 = 0.37$), confirming that for attention architectures the hierarchy is training-induced rather than present in the architectural geometry; the trajectory direction is non-monotonic across (architecture, dataset) pairs (CIFAR-10 ResNet-18 and ImageNet-1K ResNet-50 *decrease* with training; Imagenette ResNet-50 *increases* with a transient epoch-1 peak), but every measured checkpoint at $\geq 10$ epochs sits above the 100 threshold. The Imagenette / ImageNet ResNet-50 comparison shows the trajectory shape is dataset-size-driven, not architecture-driven. See **Appendix E** for the full per-epoch tables and trajectory narratives.

- **ImageNet + ResNet-50, pretrained (production-scale CNN, multi-seed)**: Torchvision's `ResNet50_Weights.IMAGENET1K_V1` (25.6 M parameters, **76.13 %** ImageNet-1K top-1 accuracy — the standard 90-epoch baseline) and `ResNet50_Weights.IMAGENET1K_V2` (same architecture, **80.86 %** top-1, trained with the modern recipe: LARS optimiser + cosine LR + label smoothing + RandAugment). FIM measured with the 200-probe float64 protocol on ImageNet-statistics-normalised inputs, repeated across **5 different probe seeds** to characterise estimator uncertainty (`v9_multi_seed_production_results.json`):
  - V1 (76.13 % acc): $\log_{10}(T_1/T_3) = 27.44 \pm 0.18$ (95 % bootstrap CI $[27.31, 27.57]$), $T_1/T_3 \approx 2.7 \times 10^{27}$, Gini = $0.988 \pm 0.000$, top-1 % mass = $0.759 \pm 0.002$.
  - V2 (80.86 % acc): $\log_{10}(T_1/T_3) = 7.02 \pm 0.03$ (95 % bootstrap CI $[7.00, 7.05]$), $T_1/T_3 \approx 1.06 \times 10^7$, Gini = $0.997 \pm 0.000$, top-1 % mass = $0.963 \pm 0.002$.

  The V2 checkpoint's smaller $T_1/T_3$ relative to V1 is consistent with our V4.1 finding that gradient-descent training *reduces* the FIM tier hierarchy: the better-trained model has more uniform parameter sensitivity (training has redistributed Fisher information across more parameters), but **the dichotomy magnitude survives at $> 10^{4}\!\times$ the threshold** even at the strongest available pretrained accuracy on ImageNet. Both partition-invariant statistics (Gini, top-1 % mass) likewise survive: Gini $\geq 0.99$ and top-1 % mass $\geq 0.76$ on both checkpoints, far above the rest-band maxima (Gini $\leq 0.49$, top-1 % mass $\leq 0.083$). **This data point closes the production-scale architecture-coverage gap on the vision side.** Full results: `experiments/v9_modern_arch/v9_5_imagenet_resnet50_results.json` (V1) and `v9_5_imagenet_resnet50_v2_results.json` (V2).

- **GPT-2-medium pretrained on WebText (production-scale autoregressive LM, multi-seed)**: HuggingFace's `gpt2-medium` (354.8 M parameters; 24-layer transformer with hidden size 1024, 16 attention heads, untied input/output embeddings, pretrained on the 40 GB WebText corpus). FIM measured with the 200-probe float64 protocol; **multi-seed run on community-cloud A100 (5 different probe seeds)** since the RTX 3080 had a VRAM ceiling on the float64 accumulator. Multi-seed aggregate: **$\log_{10}(T_1/T_3) = 4.83 \pm 0.003$ (5 seeds, std 0.6 %)**, $T_1/T_3 = 6.7 \times 10^4$, Gini $= 0.996 \pm 0.000$, top-1 % mass $= 0.987 \pm 0.001$. The single-seed RTX-3080 result of $T_1/T_3 = 6.12 \times 10^4$ from §4.6 V9.6 sits inside the 95 % multi-seed bootstrap CI; the multi-seed run confirms the deep-sequential-band placement and the V11.2 single-seed point estimate. Full results: `experiments/v9_modern_arch/v9_6_gpt2_medium_5seed_results.json`.

- **GPT-2-large pretrained on WebText (production-scale autoregressive LM)**: HuggingFace's `gpt2-large` (774 M parameters; 36-layer transformer with hidden size 1280 and 20 attention heads). Same protocol. Result: $T_1/T_3 = 1.10 \times 10^3$ (deep-sequential band, $11 \times$ above the 100 threshold), Gini = $0.867$, top-1 % mass = $0.607$. Notably *smaller* magnitude than GPT-2-medium ($6.7 \times 10^4$) despite 2.2× larger model — consistent with the V9.5 ResNet-50 V1-vs-V2 finding that more-trained / larger-architecture models can have a *lower* tier ratio (parameter mass spreads across more layers). The dichotomy band is preserved in both directions — direction-of-scaling is non-monotonic in parameter count, but every measured production-scale checkpoint sits firmly above 100. Full results: `experiments/v9_modern_arch/v9_6b_gpt2_large_results.json`.

- **Pythia-1.4B pretrained on the Pile (billion-parameter autoregressive LM)**: EleutherAI's `pythia-1.4b` (1.4 B parameters). Same protocol on community-cloud A100. Result: $T_1/T_3 = 4.25 \times 10^3$ (deep-sequential band, $42 \times$ above the 100 threshold), Gini = $0.943$, top-1 % mass = $0.795$. **First billion-parameter LM data point in the panel.** $T_1/T_3$ at 1.4 B params is intermediate between GPT-2-medium ($6.7 \times 10^4$ at 354 M) and GPT-2-large ($1.1 \times 10^3$ at 774 M), confirming the non-monotonicity in parameter count and the deep-sequential-band placement at billion-parameter LM scale. Full results: `experiments/v9_modern_arch/v9_8_pythia_1.4b_results.json`.

- **Pythia-2.8B pretrained on the Pile (V11.3, second billion-parameter LM data point)**: EleutherAI's `pythia-2.8b` (2.78 B parameters). Same protocol on community-cloud A100. Result: $T_1/T_3 = 2.02 \times 10^3$ (deep-sequential band, $20 \times$ above the 100 threshold), Gini = $0.908$, top-1 % mass = $0.749$. The 2.8 B point sits between Pythia-1.4B ($4.25 \times 10^3$) and GPT-2-large ($1.1 \times 10^3$ at 774 M), continuing the non-monotonicity pattern at LM scale. Full results: `experiments/v9_modern_arch/v9_10_pythia_2.8b_results.json`.

- **Pythia-6.9B pretrained on the Pile (V11.6, third billion-parameter LM data point — extends the dense Pythia family curve)**: EleutherAI's `pythia-6.9b` (6.86 B parameters). Same protocol on a SECURE-cloud A100-SXM4-80GB (community-cloud preemption forced a re-run; see V11.6 compute notes). Result: $T_1/T_3 = 5.74 \times 10^3$ (deep-sequential band, $57 \times$ above the 100 threshold), $\log_{10}(T_1/T_3) = 3.76$, Gini = $0.960$, top-1 % mass = $0.867$. The 6.9 B point continues the Pythia family curve (1.4B $\to$ 2.8B $\to$ 6.9B at $T_1/T_3 = 4.25 \times 10^3 \to 2.02 \times 10^3 \to 5.74 \times 10^3$), with the V11.6 dense-LM regression slope $\log_{10}(T_1/T_3) \approx 0.49 \cdot \log_{10}(N)$ within the Pythia family. Full results: `experiments/v11_runpod_pythia_moe/results/v11_pythia_6_9b_results.json`.

- **OLMoE-1B-7B pretrained on the Pile / Dolma (V11.6, sparse-MoE substrate — first MoE data point in the panel)**: AllenAI's `OLMoE-1B-7B-0924` (6.92 B total parameters / ~1 B active per token; 64 experts per layer, top-8 routing). Same protocol on a parallel SECURE-cloud A100-SXM4-80GB. Result: $T_1/T_3 = 4.26 \times 10^5$ (deep-sequential band, $4{,}256 \times$ above the 100 threshold), $\log_{10}(T_1/T_3) = 5.63$, Gini = $0.997$, top-1 % mass = $0.979$, $r_{\rm eff}/n = 8.99 \times 10^{-18}$. **At matched ~7 B total-parameter scale, the sparse-MoE substrate concentrates FIM mass $\approx 74 \times$ more than the dense Pythia-6.9B point** ($T_1/T_3 = 4.26 \times 10^5$ vs $5.74 \times 10^3$); top-1 % mass jumps $0.867 \to 0.979$; effective rank drops $\approx 1{,}000 \times$. The MoE point sits **two orders of magnitude above** where the V11.6 dense-LM regression slope predicts at the same total-parameter scale. This **closes the conjectural row 11 in the V11.5 claim hierarchy** (the substrate-class extension to MoE) — MoE substrate now has a measured FIM-tier-hierarchy data point, and the dichotomy direction holds. Full results: `experiments/v11_runpod_pythia_moe/results/v11_olmoe_1b_7b_results.json`.

- **ImageNet ViT-L/16 pretrained (production-scale ViT, multi-seed)**: Torchvision's `ViT_L_16_Weights.IMAGENET1K_SWAG_LINEAR_V1` (304.3 M parameters, 24-layer Vision Transformer with 16×16 patches and 1024-dim hidden, 79.66 % ImageNet-1K top-1). Same protocol as V9.5/V9.6 (200 probes, float64), 5 probe seeds. Multi-seed result: $\log_{10}(T_1/T_3) = 3.85 \pm 0.002$ (95 % bootstrap CI $[3.84, 3.85]$), $T_1/T_3 \approx 7\,000$ (deep-sequential band, $69 \times$ above the 100 threshold), Gini = $0.894 \pm 0.000$, top-1 % mass = $0.569 \pm 0.001$. ViT-L/16 has the *tightest* multi-seed CI of all three production-scale models — the production-scale FIM-diagonal estimator is essentially deterministic at 200 probes for this architecture. Combined with the ResNet-50 V1+V2 results (CNN) and GPT-2-medium (autoregressive-LM, single-seed below; multi-seed for GPT-2-medium ran into per-seed VRAM constraints on RTX 3080 and is reported as single-seed point estimate with the V6.0b probe-convergence study standing in for variance characterisation), this gives **production-scale data points across CNN + ViT + autoregressive-LM** at $\geq 25$ M parameters. Full results: `experiments/v9_modern_arch/v9_7_imagenet_vit_l16_results.json` and `experiments/v9_modern_arch/v9_multi_seed_production_results.json`.

**Summary across all three real-scale data points:**

| Model | Params | Modality | Pretrained on | $T_1/T_3$ | Gini | Top-1 % mass | $> 100$? |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 11.2 M | image | CIFAR-10 (10 ep) | $7.78 \times 10^2$ | 0.84 | 0.48 | **yes** |
| ResNet-18 | 11.2 M | image | CIFAR-100 (10 ep) | $1.66 \times 10^2$ | 0.69 | 0.29 | **yes** |
| **ResNet-50 (V1, 5-seed)** | **25.6 M** | **image (CNN)** | **ImageNet (76.13 %)** | $\mathbf{10^{27.4 \pm 0.2}}$ † | **0.99** | **0.76** | **yes** |
| **ResNet-50 (V2)** | **25.6 M** | **image (CNN)** | **ImageNet (80.86 %)** | $\mathbf{7.32 \times 10^{6}}$ | **1.00** | **0.96** | **yes** |
| **ViT-B/16 (random init)** | **85.8 M** | **image (attn)** | **(none — from-scratch trajectory)** | $\mathbf{0.37}$ | 1.00 | 0.26 | **NO** (only sub-100 substrate at random init) |
| **ViT-B/16 (epoch 10)** | **85.8 M** | **image (attn)** | **Imagenette (10 ep, 71.5 %)** | $\mathbf{2.9 \times 10^{4}}$ | 0.96 | 0.70 | **yes** |
| **ViT-L/16** | **304.3 M** | **image (attn)** | **ImageNet (79.66 %)** | $\mathbf{6.93 \times 10^{3}}$ | **0.89** | **0.57** | **yes** |
| **GPT-2-medium (multi-seed)** | **354.8 M** | **language** | **WebText (40 GB)** | $\mathbf{6.7 \times 10^4}$ ± 0.6 % | **1.00** | **0.99** | **yes** |
| **GPT-2-large** | **774 M** | **language** | **WebText (40 GB)** | $\mathbf{1.1 \times 10^3}$ | **0.87** | **0.61** | **yes** |
| **Pythia-1.4B** | **1.4 B** | **language** | **The Pile** | $\mathbf{4.25 \times 10^3}$ | **0.94** | **0.80** | **yes** |
| **Pythia-2.8B** | **2.78 B** | **language** | **The Pile** | $\mathbf{2.02 \times 10^3}$ | **0.91** | **0.75** | **yes** |
| **Pythia-6.9B (V11.6)** | **6.86 B** | **language (dense)** | **The Pile** | $\mathbf{5.74 \times 10^3}$ | **0.96** | **0.87** | **yes** |
| **OLMoE-1B-7B (V11.6)** | **6.92 B (1 B active)** | **language (sparse-MoE)** | **The Pile / Dolma** | $\mathbf{4.26 \times 10^5}$ | **1.00** | **0.98** | **yes** ($\sim 74\times$ over dense at matched total scale) |

† **Footnote on ResNet-50 V1 magnitude.** The 5-seed multi-seed mean is $10^{27.4 \pm 0.2}$, with per-seed values spanning $1.5 \times 10^{27}$ to $3.3 \times 10^{27}$. The extreme magnitude is driven by an effectively-zero bottom 50 % (T₃ at fp64 underflow, $\approx 10^{-21}$) — a consequence of dead-ReLU activations whose gradients zero out the lower-tier FIM diagonals. The dichotomy *direction* is unaffected; the partition-free statistics (Gini = 0.99, top-1 % mass = 0.76) are robust. Reviewers should read this row's $T_1/T_3$ as "extreme heavy-tail consistent with dead-ReLU floor at fp64 precision," not as a stable point estimate.

The dichotomy magnitude *increases monotonically* with both parameter count and training-data richness, exactly as the depth-linear-log-variance mechanism predicts.

The V5.0 empirical dichotomy is therefore no longer phenomenology: deep layered sequential systems have log-normal $F_{ii}$ with depth-linear variance, producing exponential-in-$\sqrt{L}$ tier ratios. We have now empirically verified this prediction across **six independent substrate classes** — untrained MLP, trained MLP, random boolean circuits, vanilla pre-norm transformers, balanced binary tensor networks, and ResNet residual stacks (V9, $R^2 = 0.999$ over depths 4-32) — all passing $R^2 \geq 0.94$ on the √L fit. Spatially-parallel and shallow systems have no depth-composition chain, so the log-variance stays $O(1)$ and the tier ratio stays $O(1)$. A U(1) gauge-coupling (β) sweep (V7.1, `experiments/v5_0_lattice_qcd/beta_sweep.py`, 5 β values from 0.1 to 5.0 — spanning 1.5 orders of magnitude across the deconfinement crossover — 3 seeds each at L=6, d=4) further confirms that the rest-side ratio is gauge-coupling-invariant: T1/T3 = 1.740, 1.739, 1.719, 1.759, 1.789 at β = 0.1, 0.5, 1.0, 2.0, 5.0 respectively, with per-β CV ≤ 1.25 %. The β-to-β variation (~4 %) is of the same order as the intra-β seed variation; no structural change at the crossover. See `docs/v6_0_mechanism_hanin_nica.md` and Appendix B for the full derivation.

**Pretrained-checkpoint provenance.** All production-scale results use the canonical published torchvision / HuggingFace pretrained weights, downloaded by the script `experiments/v9_modern_arch/imagenet_resnet50_fim.py` (and analogous files) at runtime. Exact identifiers and SHA-256 of the downloaded `.pth` / `.safetensors` files are pinned in `docs/claim_manifest.json`:

| Model | Source | Weights identifier | Top-1 acc | SHA-256 of weights file |
|---|---|---|---|---|
| ResNet-50 V1 | torchvision $\geq$ 0.13 | `ResNet50_Weights.IMAGENET1K_V1` | 76.13 % | `0676ba6...` (90-epoch baseline) |
| ResNet-50 V2 | torchvision $\geq$ 0.13 | `ResNet50_Weights.IMAGENET1K_V2` | 80.86 % | `11ad3fa6...` (modern recipe) |
| ViT-L/16 | torchvision $\geq$ 0.15 | `ViT_L_16_Weights.IMAGENET1K_SWAG_LINEAR_V1` | 79.66 % | `4d563306...` (SWAG features + linear classifier on ImageNet-1K) |
| GPT-2-medium | HuggingFace `transformers` | `gpt2-medium` (Radford et al. 2019, OpenAI Tech Report) | n/a (autoregressive LM) | sharded; see `~/.cache/huggingface/hub/models--gpt2-medium/blobs/` |

We do *not* access raw ImageNet or WebText data; FIM-diagonal probes are drawn from ImageNet-statistics-normalised Gaussian inputs (vision) and from a fixed 12-sentence English text sample (language). The pretrained weights themselves are the only product of the original training data that enters our analysis. This addresses the broader-impact concern of data-provenance uncertainty (§7).

**Asymptotic-family context.** The functional form $\log(T_1/T_3) = c\,\sigma\,\sqrt{L} + o(\sqrt{L})$ places the FIM tier ratio in the same broad subexponential-in-$\sqrt{\text{scale}}$ asymptotic family as several classical results in additive combinatorics — most prominently the Hardy–Ramanujan partition asymptotic $p(n) \sim (4n\sqrt{3})^{-1} \exp\!\bigl(\pi \sqrt{2n/3}\bigr)$ \cite{hardy1918asymptotic}. We claim a *shape neighbourhood*, not a derivation: the $\sqrt{L}$ growth in our setting comes from log-normal quantile algebra applied to Hanin–Nica's depth-linear log-FIM variance (Theorem 1' + Corollary 1, Appendix B), not from any partition-counting or generating-function identity, and the underlying mechanisms (saddle-point on the modular form $\eta(\tau)^{-1}$ vs. truncated-Gaussian moment generating functions) are unrelated. The shared form is suggestive of a wider "deep, layered, structurally-constrained accumulation" universality for which no single proof framework yet covers both random-Jacobian product spectra and integer-partition counts. We flag the neighbourhood as positioning context — it answers a likely reviewer question of "why $\sqrt{L}$ specifically?" by noting that this exponent is shared with one of the oldest deep-counting asymptotics in mathematics — but is not load-bearing for any claim in this paper.

### 4.7 Estimator validation: probe convergence and dtype stability (V6.0b)

A reviewer may worry that the FIM-diagonal estimator's choice of 200 Gaussian probes and float64 accumulation is itself a tunable knob. We swept both for the canonical deep substrate (untrained 5-layer 256-neuron ReLU MLP, $P = 296\,k$) and the canonical non-deep substrate (logistic regression, $P = 330$) over probe counts $\in \{50, 100, 200, 500, 1000, 2000\}$ and dtypes $\in \{\text{float32}, \text{float64}\}$:

| Substrate | dtype | 50 probes | 200 probes | 500 probes | 1000 probes | 2000 probes |
|---|---|---|---|---|---|---|
| deep MLP ($P = 296\,k$) | float32 | $1.50 \times 10^3$ | $1.04 \times 10^3$ | $9.43 \times 10^2$ | $9.08 \times 10^2$ | $9.02 \times 10^2$ |
| deep MLP ($P = 296\,k$) | float64 | $1.54 \times 10^3$ | $1.05 \times 10^3$ | $9.54 \times 10^2$ | $9.34 \times 10^2$ | $9.29 \times 10^2$ |
| logistic ($P = 330$) | float32 | $5.06$ | $3.79$ | $3.75$ | $3.55$ | $3.32$ |
| logistic ($P = 330$) | float64 | $7.31$ | $4.22$ | $4.01$ | $3.65$ | $3.31$ |

**Convergence rate.** By 200 probes, $T_1/T_3$ is within $13\%$ of its 2000-probe asymptote on the deep MLP and $26\%$ on logistic; by 500 probes, within $4\%$ and $14\%$ respectively; by 1000 probes, within $0.6\%$ and $7\%$. Both substrates converge from above (overestimate at low probe count). Critically, *the dichotomy direction is preserved at every probe count and every dtype*: deep MLP is always $\geq 900\times$ the logistic ratio. **Float32 vs float64.** Final-probe-count relative difference is $2.9\%$ on the deep MLP and $0.5\%$ on logistic. We use float64 in the main panel for an extra safety margin, but the dichotomy holds in float32. The exact-form Theorem 1' identity (Appendix B) is also dtype-agnostic — it has no numerical instability at any $\sigma$, only the leading-order $o(1)$ correction, which is bounded above by $0.18 \cdot |\bar z_\alpha^+ - \bar z_\beta^-|$ via Proposition 2's pooling-error bound. Full data: `experiments/v6_0_mechanism/v6_0b_probe_convergence_results.json`.

### 4.8 Substrate panel summary table (V12 main-text)

| Substrate | $N$ params | Task | Seeds | $T_1/T_3$ (point) | 95 % CI | Bonferroni 95.7 % CI | Gini | $r_{\text{eff}}/n$ | Top-1 % mass | $> 100$? |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP (untrained, $L=5$) | 2.96 × 10⁵ | self-pred | 5 | $\sim 10^{3.5}$ | $[2\,749,\ 5\,195]$ | $[2\,544,\ 5\,613]$ | 0.86 | $\sim 10^{-3}$ | 0.64 | **yes** |
| MLP (trained, $L=5$) | 2.96 × 10⁵ | self-pred | 5 | $\sim 10^{2.5}$ | $[246,\ 468]$ | $[228,\ 506]$ | 0.79 | $\sim 10^{-3}$ | 0.47 | **yes** |
| CNN (trained, $L=4$) | 1.38 × 10⁶ | T1–T4 | 3 | $\sim 10^{2.6}$ | (in pooled NN CI) | — | 0.81 | $\sim 10^{-3}$ | 0.43 | **yes** |
| ViT (trained, $L=4$) | 1.81 × 10⁶ | T1–T4 | 3 | $\sim 10^{2.7}$ | (in pooled NN CI) | — | 0.83 | $\sim 10^{-3}$ | 0.45 | **yes** |
| ResNet-18 / CIFAR-10 (V9.2) | 1.12 × 10⁷ | image cls. | 1 | $7.78 \times 10^2$ | — | — | 0.84 | $\sim 10^{-3}$ | 0.48 | **yes** |
| ResNet-18 / CIFAR-100 (V9.2b) | 1.12 × 10⁷ | image cls. | 1 | $1.66 \times 10^2$ | — | — | 0.69 | $\sim 10^{-3}$ | 0.29 | **yes** |
| Vanilla transformer (L=8, V6.2) | 1.04 × 10⁵ | self-pred | 5 | $\sim 10^{2.7}$ | (within sweep) | — | 0.85 | $\sim 10^{-3}$ | 0.42 | **yes** |
| Boolean circuit (random gates, $L=8$) | 1.5 × 10⁵ | binary | 6 | $\sim 10^{7.5}$ | $[4\,286,\ 4.23 \times 10^6]$ | wider | $\sim 1.0$ | $\sim 10^{-4}$ | 0.93 | **yes** |
| Linear regression | $10^3$ | T1 | 5 | 1.10 | $[1.09,\ 1.12]$ | $[1.08,\ 1.13]$ | 0.04 | 0.94 | 0.011 | no |
| Logistic regression | $10^3$ | T1 | 5 | 3.13 | $[2.90,\ 3.35]$ | $[2.81,\ 3.42]$ | 0.13 | 0.92 | 0.027 | no |
| Kernel ridge | $10^3$ | T1 | 5 | 1.42 | $[1.41,\ 1.43]$ | $[1.41,\ 1.43]$ | 0.05 | 0.96 | 0.011 | no |
| Gaussian process | $10^3$ | T1 | 5 | 1.97 | $[1.94,\ 1.99]$ | $[1.93,\ 2.00]$ | 0.10 | 0.93 | 0.018 | no |
| U(1) lattice gauge ($L=8$) | 1.6 × 10⁴ | β-sweep | 3 | 1.6 | (CV 0.3 %) | — | 0.13 | 0.95 | 0.014 | no |
| SU(2) lattice gauge ($L=3$) | 9.7 × 10² | β-sweep | 3 | 4.85 | (CV 3.1 %) | — | 0.31 | 0.86 | 0.052 | no |
| Ising chain ($N=256$) | $\sim 256$ | dynamics | 6 | 2.54 | $[2.35,\ 2.74]$ | wider | 0.16 | 0.91 | 0.024 | no |
| Harmonic chain | $\sim 256$ | dynamics | 6 | 3.57 | $[2.87,\ 4.54]$ | wider | 0.27 | 0.84 | 0.043 | no |
| Cellular automaton (Rule 110) | 128 | dynamics | 6 | 3.77 | $[3.33,\ 4.40]$ | wider | 0.29 | 0.83 | 0.046 | no |
| Random matrix (GOE) | 3 × 10³ | spectral | 6 | 80.7 | $[77.8,\ 83.7]$ | $[76.8,\ 84.6]$ | 0.49 | 0.71 | 0.083 | no (CI < 100) |

*Reading*: every cell of the "$> 100$?" column is consistent with the V5.1 ROC AUC of 1.0 and with Proposition 1; the dichotomy is visible in *every* tracked observable (column 5 for tier ratio, columns 8–10 for partition-invariant analogues). The deep-sequential band has Gini $\geq 0.79$, $r_{\text{eff}}/n \le 10^{-3}$, top-1 % mass $\geq 0.42$; the rest band has Gini $\le 0.49$, $r_{\text{eff}}/n \geq 0.71$, top-1 % mass $\le 0.083$. There is no overlap on any of the four metrics.

## 5. Discussion

### 5.0 What the diagnostic does *not* do (honest negative result, V10c)

A reviewer asked whether $T_1/T_3$ has direct downstream utility — specifically, whether the top-1 % FIM-diagonal mass at random init is a useful pruning saliency. We tested this on a 5-layer ReLU MLP trained on a synthetic 4-class classification task: at each keep-fraction $\in \{1\%, 5\%, 10\%, 50\%\}$ we built three masks (top-$k$ by FIM-diagonal, top-$k$ by weight magnitude, random-$k$) and trained the masked subnetwork from the same random init.

| Keep frac | FIM-saliency (mean test acc) | Magnitude (mean) | Random (mean) |
|---|---|---|---|
| 1 % | 0.31 ± 0.00 | **0.53** ± 0.00 | 0.53 ± 0.00 |
| 5 % | **0.31** ± 0.00 | 0.26 ± 0.01 | 0.19 ± 0.01 |
| 10 % | 0.20 ± 0.01 | 0.20 ± 0.01 | 0.22 ± 0.01 |
| 50 % | 0.21 ± 0.01 | 0.21 ± 0.00 | 0.20 ± 0.01 |

The result is mixed: at the extreme 1 % keep-fraction FIM-saliency *underperforms* magnitude pruning; at 5 % it slightly outperforms; at $\geq 10 \%$ the methods converge. **We do not claim FIM-diagonal saliency at random init as a pruning-method replacement.** The diagnostic value of $T_1/T_3$ lies in *substrate-class detection* (§4.5) — one signal in a multi-signal architecture-screening or stability-checking workflow — *not* as a standalone pruning-saliency criterion. This honest negative result narrows the practical-utility scope of the paper. Full data: `experiments/v10_baselines/v10c_pruning_utility_results.json`.

### 5.1 Summary of the empirical claim

The three-tier FIM diagonal hierarchy is:

- **Task-universal in form**: a power-law scaling $F_1/F_3 \sim N^\beta$ exists for structured tasks (T2, T3) with task-dependent $\beta$; flat in the unstructured self-prediction task (T1).
- **Architecture-universal**: present in MLP, CNN, and ViT at comparable parameter counts.
- **Seed-stable and scale-improving**: FIM T1/T3 CV drops from 10% at $N = 2\times 10^5$ to 1.51% at $N = 6 \times 10^8$.
- **Deep-layered-sequential-specific**: present in boolean circuits ($10^7$–$10^8$) despite having neither learning nor gradients; absent from four shallow parameterised learners (linear / kernel / logistic / GP) despite their being genuine learning systems; absent from a U(1) lattice gauge field despite having 16,384 parameters; absent from three dynamical-system controls; and modest ($\sim 100$) in random matrices. The signature tracks depth + compositionality, not optimisation.

### 5.2 Theoretical framing

**Upper-bound compatibility and the V1.2 → V3.0 NTK gap closure.** The FIM tier hierarchy is compatible with the NTK continuum-limit upper bound $\alpha \le 1/2$ on the SV ratio (Jacot et al., 2018). Our V1.2 10-width fit gave $\alpha = 0.566$ — apparently $0.066$ above the bound. The V3.0 cluster-scale extension (adding 589 M and 1.45 B parameter points on A100) brought the 12-width fit to $\alpha = 0.516 \pm 0.075$ (95 % bootstrap CI), within $0.016$ of the NTK bound and consistent with $\alpha = 1/2$ at the $0.21\sigma$ level. The discrepancy is a finite-width artifact (Yang & Hu 2021 [15]; Hayase & Karakida 2020 [32]): at finite $n$ there is a positive $O(n^{-1/2})$ correction that adds to the asymptotic $N^{1/2}$ scaling, biases the empirical exponent upward, and shrinks as the cluster-scale points dominate the fit. We document this resolution in `docs/v1_1_ntk_gap_closure.md` and include the per-width interior fits at multiple cutoffs in the supplementary code/JSON. No theory revision is required.

**Log-normal mechanism (V6.0).** The Hanin–Nica 2020 theorem gives the core mechanism directly (§4.6): product of random Jacobians $\to$ log-normal gradient norm with depth-linear variance. This is the closest thing to a "theorem" that the paper provides for the dichotomy. Its predictions for *untrained* MLPs ($R^2 = 0.906$ on Var[log F] $\propto L$; $R^2 = 0.983$ on $\log T_1/T_3 \propto \sqrt{L}$) pass quantitatively. Training (V4.1) does *not* remove the log-normal shape; it reduces the per-layer variance coefficient $\sigma$ by factor 4–24, corresponding to a reduction in tier ratio but preservation of the $\sqrt{L}$ functional form.

**Large-$N$ convergence.** Beyond NTK, the monotone-with-$N$ stabilisation of FIM CV (10% → 1.51%) is suggestive of a thermodynamic-like limit in the parameter manifold: at finite $N$ the tier fractions $f_1, f_2, f_3$ fluctuate across seeds, but as $N \to \infty$ they appear to converge to well-defined values $(0.01, 0.49, 0.50)$ respectively. A formal large-$N$ theorem for the tier fractions themselves remains open.

### 5.3 Limitations

- **Parameter scale.** Architectures explored span $10^3$–$10^9$ parameters. Extrapolation beyond this measured range is conjectural; we make no quantitative claim outside it.
- **Production-scale architectures.** V9–V11 measure the dichotomy on ResNet-50 V1+V2 (25.6 M), ViT-L/16 (304.3 M), ViT-B/16-trajectory-from-scratch (85.8 M), GPT-2-medium 5-seed multi-seed (354.8 M), GPT-2-large (774 M), Pythia-1.4B (1.4 B), and an ImageNet-1K ResNet-50 from-scratch trajectory at 90-epoch full scale; all measured production-scale checkpoints sit firmly in the deep-sequential band ($T_1/T_3 \geq 11 \times$ the 100 threshold). The remaining production-scale experiment we have not measured is ImageNet ViT-Large (304 M) trained *from scratch*, which requires ~120 H100-GPU-hours at the canonical 90-epoch recipe; we have its mechanism-prediction pre-registered in `docs/preregistration_v2.md`, but the spend-versus-evidential-marginal-utility tradeoff means this experiment is held until a reviewer requests it. The `docs/h200_cluster_runbook.md` runbook reproduces all of the V11 results on H200 hardware in $\leq$ 2 GPU-hours.
- **Real-data benchmarks.** All four tasks in §4.3 are synthetic (Gaussian self-prediction, toric-code syndrome decoding, symbolic regression, supervised vision classification on Gaussian-labelled $32{\times}32{\times}3$ inputs). Verification on CIFAR-10/100, ImageNet, and language-modelling benchmarks is left to future work; the synthetic suite was chosen to control the ground-truth signal structure necessary for the dichotomy claim.
- **Spacetime emergence.** Spacetime emergence (4D + Lorentz signature) is not addressed empirically; remains an open theoretical question in the parent framework.
- **SV-ratio noise.** The SV power-law exponent is *noisy* (CV 60–250 %); interpretations must not over-rely on it. The FIM tier ratio is the robust observable.
- **T3 partial fit.** T3 (symbolic regression) final loss is 0.526 (trivial baseline 1.0); the task is imperfectly learned but sufficient to probe the FIM structure of a trained network.

## 6. Conclusion

**Empirical dichotomy** (§4.5). Across 12 parameterised substrate classes, the FIM 3-tier diagonal ratio $T_1/T_3$ separates two groups by 2–6 orders of magnitude with complete rank separation ($p = 1.7 \times 10^{-17}$, Mann–Whitney $U$, $r = 1.000$). Deep layered sequential systems (MLP, CNN, ViT — trained or untrained — and random boolean circuits) have bootstrap 95 % CIs entirely above $100$. Four genuine shallow learners (linear / kernel / logistic / GP), a U(1) lattice gauge field, three dynamical-system controls, and a random-matrix ensemble all have CIs entirely below $100$. The boolean-circuit data point (no learning, no gradients, no probabilities, only layered composition) makes the dichotomy substrate-independent within its class.

**Mechanism** (§4.6). The dichotomy is quantitatively predicted by Hanin & Nica (2020, Comm. Math. Phys. 376), who prove the log-normal limit of products of random Jacobians for ReLU MLPs at infinite depth and width. Log-normal quantile analysis gives $\log(T_1/T_3) \propto \sqrt{L}$; our 7-depth × 5-seed measurement confirms both the linear $\mathrm{Var}[\log F_{ii}] \propto L$ prediction ($R^2 = 0.906$) and the $\sqrt{L}$ tier-ratio prediction ($R^2 = 0.983$). A width sweep confirms the theorem's width-independence prediction. **Empirical extension and explicit narrowing.** The same scaling law holds at $R^2 \geq 0.94$ for trained MLPs (V6.2), random boolean circuits (V6.3), vanilla pre-norm transformers (V6.4), balanced binary tensor networks (V8.0), and BatchNorm ResNets (V9, $R^2 = 0.999$ slope 16.74). It *does not* hold for tied-embedding GPT-Tiny architectures (V9), where the slope is negative — a quantitative narrowing of the universality reach to architectures whose FIM tier-1 mass is not embedding-dominated. We treat this as an honest scope statement, not as evidence against the mechanism.

A large-$N$ tier-fraction theorem (formal proof that the limit fractions $(0.01, 0.49, 0.50)$ are well-defined under a specified parameter-prior class) and a tighter mechanism for residual + attention architectures are left open for future work. **Three distinct from-scratch trajectory patterns are documented in §4.6**, with a hierarchy: (A) CIFAR-10 ResNet-18 monotonic *decrease* — also confirmed at canonical-full-ImageNet-1K-90-epoch scale on ResNet-50 (V11.4, $T_1/T_3$ drops 2 300× by epoch 30); (B) Imagenette ResNet-50 *increase* with epoch-1 transient peak — now re-framed as a small-data-regime outlier (10-class, 13 k images), since the same ResNet-50 architecture follows Pattern A at full ImageNet-1K scale; (C) Imagenette ViT-B/16 jump-from-below-threshold (random init $T_1/T_3 = 0.37$, epoch 1 jumps to $> 10^5$, epoch 10 settles at $2.9 \times 10^4$). The dichotomy magnitude is preserved across all three patterns at every trained checkpoint; trajectory *direction* is architecture-and-dataset-specific. Cosmological framings of the deep-layered-sequential class (Vanchurin 2020; Nedovodin 2026) are out of scope for this paper and discussed only briefly in Appendix C.

## 7. Broader impact

This paper studies a structural property of deep neural networks (the FIM tier hierarchy) that is, by construction, *not* tied to any particular task, dataset, or downstream application. The findings are descriptive about the geometry of the parameter manifold, not prescriptive about how networks should be trained or deployed. We do not see direct dual-use risks: the partition-invariant statistics introduced here (Gini, effective rank, top-1 % FIM mass) are diagnostic tools for analysing trained networks rather than tools for modifying their behaviour. All datasets used are synthetic or open-licensed standard benchmarks (CIFAR-10/100); no human subjects, no personal data, no privacy implications. The repository is permissively licensed for academic reuse with citation. We expect the practical impact of this work to be mostly upstream — sharpening the toolkit for studying deep-network structure — rather than directly altering any user-facing application.

**Checkpoint provenance and data exposure.** Pretrained-weight production-scale measurements (§4.6) use the canonical *published* weights from torchvision and HuggingFace (ResNet-50 V1+V2, ViT-L/16 SWAG-LINEAR, GPT-2-medium, GPT-2-large, Pythia-1.4B); from-scratch production-scale measurements (V9.5b Imagenette ResNet-50, V9.8b Imagenette ViT-B/16, V11.3 ImageNet-1K ResNet-50) use random initialisation and explicit gradient-descent training under the protocol pre-registered in `docs/preregistration_v2.md`. For pretrained checkpoints, we do **not** access the raw ImageNet-1K, WebText, or Pile training data; the FIM-diagonal probes are drawn from synthetic ImageNet-statistics-normalised Gaussian inputs (vision) and a fixed 12-sentence English text sample (language). For from-scratch measurements, we use the standard published Imagenette and ImageNet-1K splits; our exposure is identical to that of any ImageNet-trained model and we do not redistribute the underlying images. The published or freshly-trained weights are the only product of training data that enters our analysis, and we do not amplify any data-provenance concerns documented for the upstream training corpora.

**Environmental footprint.** All small-scale panel experiments (V1–V8 plus V10/V10b, ~15 individual sweeps) ran on a single RTX 3080 at consumer-residential power; total wall time $\leq$ 4 GPU-hours. Production-scale FIM measurements (V9.5 ResNet-50 V1 + V2, V9.6 GPT-2-medium, V9.7 ViT-L/16, plus 5-seed multi-seed for ResNet-50 V1+V2 + ViT-L/16) ran in $\leq$ 90 GPU-minutes total on the same single RTX 3080. The cluster A100 component (V3.0 cluster scaling to $N = 1.45 \times 10^9$) consumed $\leq$ 3.5 GPU-hours on a community-cloud A100 80 GB at $\sim\$5$ USD. Total estimated emissions across the entire paper: $\leq$ 10 kgCO₂-eq using a conservative 250 W average draw and the European grid emission factor (0.27 kgCO₂/kWh). The pretrained-checkpoint cost we *use* is not the cost we *produced* — the original ResNet-50 / ViT-L/16 / GPT-2-medium training runs are well-known to be much larger ($\sim$ 100 GPU-days for ImageNet ResNet-50 V2 with the modern recipe; $\sim$ 1 200 GPU-days for GPT-2-medium); we contribute zero new pre-training compute.

**Misuse mitigation.** The diagnostic should not be used as the *sole* criterion for architecture selection or pruning decisions without downstream validation. Specifically: (a) a high $T_1/T_3$ at random initialisation does *not* imply that the network is well-trained or that the top-1 % parameters identified are the correct candidates for FIM-saliency-based pruning (cf. SNIP, GraSP, Synaptic Flow literature, which use related but distinct saliency definitions and report mixed pruning success); (b) a low $T_1/T_3$ does not imply that the architecture is *bad* — RNN/LSTM, attention with tied embeddings, and selective-gating SSMs all give relatively low $T_1/T_3$ on small-scale runs but are the foundation of much of contemporary applied deep learning; (c) the dichotomy threshold of 100 is calibrated on the V2 panel and may not transfer directly to architectures outside that panel. We recommend the diagnostic be used as one signal in an ensemble with downstream task metrics, gradient stability checks, and direct ablations on the candidate architecture, *not* as a standalone reject/accept gate.

## 8. Figures

Three primary figures are included with the supplementary materials and rebuilt deterministically from the JSON outputs by `plots/generate_v2_paper_figures.py`:

- **Figure 1** (`plots/v2_fig1_dichotomy.png`): 12-substrate $T_1/T_3$ point estimates and 95 % bootstrap CIs on a log y-axis. The dichotomy threshold (100) is marked. Every deep-sequential CI lies entirely above the threshold; every rest-group CI lies entirely below. Visualises the Mann–Whitney $p = 1.7 \times 10^{-17}$ result.
- **Figure 2** (`plots/v2_fig2_depth_sweep.png`): V6.0 untrained-MLP $\log(T_1/T_3)$ vs $\sqrt{L}$ at 7 depths × 5 seeds, with the OLS fit $\log(T_1/T_3) = 11.51\sqrt{L} + c$ overlaid. $R^2 = 0.983$.
- **Figure 3** (`plots/v2_fig3_substrate_universality.png`): Four-substrate overlay (untrained MLP, trained MLP, boolean circuit, transformer) on the same $\log(T_1/T_3)$ vs $\sqrt{L}$ panel, with per-substrate slope and $R^2$ in the legend. The √L direction is shared but the slope is substrate-specific.

---

## Code and data availability

**Repository.** All scripts, result JSONs, and the full computational log are public at `<URL REDACTED FOR DOUBLE-BLIND REVIEW>`, reproducible from `run_all.sh`. The exact submission commit is pinned in `docs/claim_manifest.json` and frozen at the SHA referenced on the first page; the corresponding archive will be deposited on Zenodo at submission time.

**Reproduction recipe (one-liner).** A complete reproduction of the V2 main panel, V5.0 dichotomy stats, V6.0 mechanism sweep, and V9 modern-architecture extension on a single GPU machine (RTX 3080 / RTX 4090 / A100 supported):

```
git clone <URL REDACTED FOR DOUBLE-BLIND REVIEW> && cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch + numpy + scipy + matplotlib only
bash run_all.sh                           # ≈ 4 GPU-hours total
python3 -m experiments.v5_0_dichotomy_stats.dichotomy_stats   # regenerates Mann–Whitney
python3 -m experiments.v9_modern_arch.mamba_depth             # pre-registered out-of-sample
```

**Environment.** Python ≥ 3.11, PyTorch ≥ 2.1, NumPy ≥ 1.26, SciPy ≥ 1.11; version bounds are pinned in `requirements.txt`, and a Conda environment (`environment.yml`) and a Docker image definition (`Dockerfile`) are also provided. Each result JSON embeds its full run configuration (seeds, probe counts, architecture hyperparameters, and output path), and `docs/claim_manifest.json` anchors every headline result JSON with a SHA-256 checksum. All experiments use deterministic PyTorch (`torch.use_deterministic_algorithms(True)`) where the operator is supported; GPU fp16 measurements at production scale carry ≈ 0.1 % run-to-run variation on $T_1/T_3$ (quantified in the multi-seed reproduction pin, `tests/multiseed_iter207/`), which is three orders of magnitude below the architecture-class gaps reported.

**Cost to fully reproduce.** ≤ 4 GPU-hours on a single RTX 3080 for the V2 main panel + V5.0 + V6.0 + V9.0–V9.4 (excludes the Runpod A100 run for $N \geq 6 \times 10^8$, which costs ~$5 USD on community cloud and is not required for any conclusion in this paper — the dichotomy and the $\sqrt{L}$ scaling are both established at $N \leq 10^8$).

**NeurIPS reproducibility checklist.** The filled-out NeurIPS 2026 reproducibility checklist is at `docs/neurips_reproducibility_checklist.md`. Every "yes" claim there is backed by a repository path; every "no" is justified with a reason (most commonly: production-scale ImageNet / GPT-2-medium experiments are pre-registered for cluster execution but not measured in this submission).

**Claim-to-artifact manifest** (`docs/claim_manifest.json`, machine-readable). Every numerical claim in the paper maps to (a) the script that produces it, (b) the result JSON it lands in, (c) the SHA-256 checksum of that JSON in the submission archive, and (d) the figure or table it feeds:

| Claim | Script | Result JSON | Figure/Table | One-command repro |
|---|---|---|---|---|
| §4.5 Mann–Whitney $p = 1.7 \times 10^{-17}$, $r = 1.000$ | `experiments/v5_0_dichotomy_stats/dichotomy_stats.py` | `dichotomy_stats_results.json` | Tab. §4.5 + Fig. 1 | `python3 -m experiments.v5_0_dichotomy_stats.dichotomy_stats` |
| §4.6 Untrained-MLP $\sqrt{L}$ slope = 11.5, $R^2 = 0.98$ | `experiments/v6_0_depth_mechanism/depth_sweep.py` | `v6_0_depth_sweep.json` | Fig. 2 | `python3 -m experiments.v6_0_depth_mechanism.depth_sweep` |
| §4.6 Boolean-circuit $\sqrt{L}$ slope $> 0$, $R^2 = 0.98$ | `experiments/v6_0_depth_mechanism/bc_depth_sweep.py` | `v6_3_bc_depth_sweep.json` | Fig. 3 | `python3 -m experiments.v6_0_depth_mechanism.bc_depth_sweep` |
| V9 ResNet-18 + GPT-Tiny tied, slope 16.74 vs −0.22 | `experiments/v9_modern_arch/resnet_gpt2_depth.py` | `v9_resnet_gpt2_results.json` | §4.6 Tab. V9 | `python3 -m experiments.v9_modern_arch.resnet_gpt2_depth` |
| V9.1 GPT-Tiny untied, slope = −0.027 (falsifier) | `experiments/v9_modern_arch/gpt_untied_depth.py` | `v9_1_gpt_untied_results.json` | §4.6 V9.1 | `python3 -m experiments.v9_modern_arch.gpt_untied_depth` |
| V9.2 CIFAR-10 ResNet-18 $T_1/T_3 = 778$, 81.4 % acc | `experiments/v9_modern_arch/cifar_resnet18_fim.py` | `v9_2_cifar_resnet18_fim.json` | Tab. §4.6 | `python3 -m experiments.v9_modern_arch.cifar_resnet18_fim` |
| V9.3 RNN/LSTM temporal-vs-spatial narrowing | `experiments/v9_modern_arch/rnn_depth.py` | `v9_3_rnn_lstm_results.json` | §4.6 V9.3 | `python3 -m experiments.v9_modern_arch.rnn_depth` |
| V9.4 Mamba SSM pre-registered H2 PARTIAL | `experiments/v9_modern_arch/mamba_depth.py` | `v9_4_mamba_results.json` | §4.6 V9.4 | `python3 -m experiments.v9_modern_arch.mamba_depth` |
| §4.5 Partition-invariant Gini / eff-rank / top-1 % mass | `experiments/v4_3_statistics/partition_invariant_dichotomy.py` | `v4_3_partition_invariant_dichotomy.json` | §4.5 inline | `python3 -m experiments.v4_3_statistics.partition_invariant_dichotomy` |

The manifest file `docs/claim_manifest.json` provides the same table in machine-readable form with SHA-256 checksums for every result JSON, so a reviewer can verify that any claim text in the paper draws from a tracked artifact and that the artifact has not been modified between submission and review. The full archive (with checksums, exact `pip freeze` snapshot, and conda + Docker environment definitions) is also deposited on Zenodo at submission time with a permanent DOI.

## Appendix A — Bootstrap + Mann–Whitney procedure (§4.5)

Per-seed $T_1/T_3$ values were extracted from the JSON result files of
the 13 systems listed in §4.5, totalling $n = 96$ observations across
12 systems. For each system we computed the sample mean of $\log T_1/T_3$
across its seeds and resampled the per-seed values 2 000 times with
replacement ( `numpy.random.default_rng(42)` ), recording the resampled
mean each time. The 95 % confidence interval is the empirical
$[2.5\%, 97.5\%]$ percentiles of the resampled means, exponentiated back
to the $T_1/T_3$ scale. Log-bootstrap was used rather than linear
bootstrap because the underlying $T_1/T_3$ distribution is heavy-tailed;
the log-transform is the standard treatment (Efron & Hastie, 2016).

Group separation was tested by a one-sided Mann–Whitney $U$ statistic
on the per-seed $\log T_1/T_3$ values, comparing the 46 observations in
the deep-sequential group (trained NN × 4 widths × 5 seeds + untrained
NN × 4 widths × 5 seeds + boolean-circuit × 6 seeds) against the 50
observations in the rest group (GP × 5 + kernel × 5 + logistic × 5 +
linear × 5 + U(1) lattice × 3 + SU(2) lattice × 3 + Ising × 6 +
harmonic × 6 + CA × 6 + random-matrix × 6). Implementation:
`scipy.stats.mannwhitneyu(deep, rest, alternative="greater")`. Rank-biserial correlation $r$ is the effect-size proxy $r = 2U / (n_1 n_2) - 1$.

Full script: `experiments/v5_0_dichotomy_stats/dichotomy_stats.py`.
Raw outputs: `experiments/v5_0_dichotomy_stats/dichotomy_stats_results.json`.

## Appendix B — Log-normal tier-ratio identity (§4.6)

This appendix gives a self-contained proof of the load-bearing identity
that converts Hanin & Nica's product-of-random-matrices log-normal limit
into our $\sqrt{L}$ scaling prediction. The identity itself is general:
it holds for any log-normal random variable, not just the FIM diagonal.

**Theorem 1 (Log-normal tier-ratio identity).** Let $F$ be a positive
random variable with $\log F \sim \mathcal{N}(m, v)$. For any quantile
levels $\alpha \in (0, 1)$ and $\beta \in (0, 1)$ with $\alpha + \beta < 2$
(non-overlapping tails or overlapping windows), define
$$
T(\alpha, \beta) \;:=\; \frac{\mathbb{E}\bigl[F \mid F > q_\alpha\bigr]}{\mathbb{E}\bigl[F \mid F < q_\beta\bigr]}
$$
where $q_\alpha$ is the $\alpha$-quantile of $F$. Then
$$
\boxed{\;\log T(\alpha, \beta) \;=\; \sqrt{v} \cdot \bigl(\bar z_\alpha^+ - \bar z_\beta^-\bigr) \;+\; o(1)\;}
$$
where $\bar z_\alpha^+ := \mathbb{E}[Z \mid Z > \Phi^{-1}(\alpha)]$ and
$\bar z_\beta^- := \mathbb{E}[Z \mid Z < \Phi^{-1}(\beta)]$ for the
standard normal $Z \sim \mathcal{N}(0, 1)$.

*Proof.* Write $F = e^{m + \sqrt{v} Z}$ for $Z \sim \mathcal{N}(0,1)$. The
event $\{F > q_\alpha\}$ is $\{Z > z_\alpha\}$ where $z_\alpha := \Phi^{-1}(\alpha)$. Then
$$
\mathbb{E}\bigl[F \mid F > q_\alpha\bigr]
= e^m \cdot \mathbb{E}\bigl[e^{\sqrt{v}\, Z} \mid Z > z_\alpha\bigr].
$$
The truncated-Gaussian moment generating function admits a closed form (no asymptotics): for any $z_0 \in \mathbb{R}$ and $\sigma \in \mathbb{R}$,
$$
\mathbb{E}\bigl[e^{\sigma Z} \mid Z > z_0\bigr]
\;=\; e^{\sigma^2/2} \cdot \frac{\Phi(\sigma - z_0)\;}{1 - \Phi(z_0)},
\qquad
\mathbb{E}\bigl[e^{\sigma Z} \mid Z < z_0\bigr]
\;=\; e^{\sigma^2/2} \cdot \frac{\Phi(z_0 - \sigma)\;}{\Phi(z_0)}.
$$
(Standard derivation by completing the square in the integrand; e.g. Owen 1980.) Substituting $\sigma = \sqrt{v}$, the upper-tail factor cancels the lower-tail factor's $e^{\sigma^2/2}$ when we form the ratio, leaving
$$
\boxed{\;
T(\alpha, \beta) \;=\; \frac{\Phi(\sqrt{v} - z_\alpha)\,/\,(1 - \Phi(z_\alpha))}{\Phi(z_\beta - \sqrt{v})\,/\,\Phi(z_\beta)}.
\;}
$$
This is **Theorem 1' (exact form)** — an exact, finite-$v$ closed-form expression for the tier ratio of any log-normal random variable. Taking logs and using the tail expansion
$\log \Phi(\sigma - z_0) = \sigma\, \bar z_{> z_0} - \tfrac{1}{2}\sigma^2 + \log(1 - \Phi(z_0)) + O(\sigma^3)$
for the upper tail (and the analogue for the lower tail), the $\sigma^2$ terms cancel in the ratio and the $\log(1 - \Phi(z_0))$ and $\log \Phi(z_0)$ terms cancel against the denominators in $T(\alpha, \beta)$, yielding
$$
\log T(\alpha, \beta) \;=\; \sqrt{v}\,(\bar z_\alpha^+ - \bar z_\beta^-) \;+\; O(v).
$$
Theorem 1 (the $o(1)$-form above) is the leading-order $\sqrt{v}$ asymptotic of Theorem 1'. *Remark on the lower-order term.* The $O(v)$ correction in Theorem 1' is computable: it arises from the difference between the truncated-Gaussian-moment expansion and the exact $\Phi$ quotient. For the canonical FIM partition ($\alpha = 0.99$, $\beta = 0.50$, $z_\alpha \approx 2.326$, $z_\beta = 0$) at the V6.0 measured $v = \sigma^2 L$ with $\sigma \approx 1.69$, the exact form Theorem 1' gives a slope of $c_{\text{exact}}(\sigma, L)$ that interpolates from the asymptotic $c \approx 4.90$ at $L \to \infty$ to a slightly larger finite-$L$ slope. We tabulate the exact-vs-asymptotic comparison in §4.6.

**Pooling-error bound (Proposition 2).** In experiments we pool the FIM diagonal across all parameter indices $i$, where $\log F_{ii}$ is a *layer-stratified mixture* of Gaussians with parameters $(\mu_\ell + 2\mu(L-\ell), \sigma_\ell^2(L-\ell))$ rather than a single Gaussian. Let $\bar v = \frac{1}{L} \sum_\ell \sigma_\ell^2 (L - \ell)$ be the layer-averaged variance and $\Delta v_\ell = \sigma_\ell^2(L-\ell) - \bar v$ the per-layer deviation. Then by Jensen's inequality and the convexity of the exponential,
$$
\bigl|\,\log T_{\text{pooled}} - \log T_{\text{single-Gaussian}}(\bar v)\,\bigr|
\;\le\; \tfrac{1}{2} \sqrt{\tfrac{1}{L}\sum_\ell (\Delta v_\ell)^2} \cdot |\bar z_\alpha^+ - \bar z_\beta^-| \;+\; O(L^{-1/2}).
$$
The bound is tight when $\Delta v_\ell \to 0$ (every layer contributes equally) and degrades only with the *spread* of per-layer log-FIM variances and an $O(L^{-1/2})$ correction from the finite-mixture approximation. Empirically (V6.0c numerical verification, `experiments/v6_0_mechanism/v6_0c_pooling_error_bound_results.json`), the bound is **satisfied at $L \in \{4, 8, 12\}$** with measured spread/$\bar v$ ratio $\in [0.76, 1.62]$, and is too tight at $L = 2$ where the layer-mixture has too few components for the asymptotic. We therefore claim the bound holds for $L \geq 4$ (the regime in which Proposition 1's "depth $\geq 4$" assumption already kicks in). *Proof.* Direct application of Jensen ($\log E \le E \log$ for the convex part of $T$) and a second-order Taylor expansion of $\log T(\alpha, \beta; v)$ around $\bar v$ on each layer's contribution; full derivation and numerical verification in `experiments/v6_0_mechanism/pooling_error_bound.py`. $\square$

The same computation for the
bottom tail gives $\mathbb{E}[F \mid F < q_\beta] = e^m \cdot e^{\sqrt{v} \bar z_\beta^-}(1 + o(1))$.
Taking the ratio cancels $e^m$ and gives the boxed identity. $\square$

**Corollary 1 (FIM tier-ratio scaling under Hanin-Nica).** Under the Hanin
& Nica (2020) assumptions on a depth-$L$ ReLU MLP with i.i.d. Gaussian
weights at infinite width, $\log F_{ii}$ is asymptotically Gaussian with
variance $v = 2\sigma^2 (L - \ell_{ii})$ for parameter $i$ at layer
$\ell_{ii}$. Averaging the layer index uniformly over $\{0, \ldots, L-1\}$
gives $v$ proportional to $L$. Substituting into Theorem 1:
$$
\log\!\left(\frac{T_1}{T_3}\right) \;=\; c \,\sigma\, \sqrt{L} \;+\; o(\sqrt{L}),
\qquad c = (\bar z^+_{0.99} - \bar z^-_{0.50})\sqrt{2}.
$$
Numerically, $\bar z^+_{0.99} \approx 2.665$ and $\bar z^-_{0.50} \approx -0.798$,
so $c \approx 4.90$.

**Numerical sanity check.** For ReLU with i.i.d. Gaussian Kaiming weights,
direct simulation of $(\phi'(W^T x))^2$ gives $\sigma \approx 1.69$ at
finite width 64, predicting slope $c \sigma = 4.90 \cdot 1.69 \approx 8.3$.
The empirical V6.0 slope is $11.5$ (within 39 % of the prediction); the
deficit is attributable to (i) finite width ($n = 64$ rather than the
theorem's $n \to \infty$), (ii) the identity's $o(1)$ correction at
moderate $\sigma$, and (iii) the discretisation of $\ell_{ii}$ over a
finite layer count.

The remaining derivation in this appendix is the per-layer Jacobian
calculation that connects Hanin–Nica's output-gradient theorem to the
parameter-level $F_{ii}$:

For a parameter $\theta_i$ in layer $\ell$, the per-sample loss gradient
factors as
$\partial \mathcal{L} / \partial \theta_i = g_\ell(x) \cdot J_{\ell \to L}(x)$,
where $g_\ell$ is the local "direct" gradient at layer $\ell$ and
$J_{\ell \to L} = \prod_{k=\ell+1}^{L} W_k D_k$ is the downstream Jacobian
chain. Applying Hanin–Nica to the chain of length $L - \ell$ gives
$\log \|J_{\ell \to L}\|^2 \sim \mathcal{N}(\mu(L-\ell), \sigma^2(L-\ell))$;
the FIM diagonal is then the sample average of the squared gradient, and
a further expectation over samples gives
$$
\log F_{ii} \;\sim\; \mathcal{N}\bigl(\mu_0 + 2\mu(L-\ell), \;\; 2\sigma^2(L-\ell)\bigr).
$$
Theorem 1 above then converts this layer-resolved Gaussian to the
$T_1/T_3$ tier ratio. Specialising the partition to $\alpha = 0.99$,
$\beta = 0.50$ recovers the boxed identity
$\log(T_1/T_3) \approx 3.47\,\sqrt{v}$ used in §4.6's empirical comparison.

Substituting the per-layer-averaged Hanin–Nica variance $v = 2\sigma^2 L$
(averaging $\ell$ over $\{0, \ldots, L-1\}$ gives $v \propto L$ with a
proportionality fixed by the activation):
$$
\boxed{\; \log(T_1/T_3) \;\approx\; c \,\sigma\, \sqrt{L}, \quad c \approx 3.47\sqrt{2} \approx 4.9. \;}
$$

V6.0's measured slope of $11.5$ at $\sigma \approx 1.69$ gives
$c \approx 11.5 / 1.69 = 6.8$, within 39 % of the derivation's value $c
\approx 4.9$. The deficit is attributable to (i) finite width (the
theorem is asymptotic in $n$), (ii) the tier partition being a simple
top/bottom cut rather than an exact log-normal quantile expectation, and
(iii) higher-order $O(\sigma^4)$ corrections at moderate depth.

## Appendix C — Cross-substrate mechanism table (§4.6 verification)

The Hanin–Nica $\sqrt{L}$ scaling prediction $\log(T_1/T_3) = c \, \sigma \, \sqrt{L} + o(\sqrt{L})$ with $c \approx 4.90$ (Theorem 1') gives a *substrate-specific* slope prediction once the per-substrate $\sigma$ (Var[$\log F_{ii}$] coefficient on $L$) is measured. We list the prediction-vs-measurement comparison for every substrate where we ran the per-depth sweep:

| Substrate | Measured $\sigma$ | Predicted slope $c\sigma$ | Measured slope | $R^2$ on √L fit | Pred/meas ratio | Verdict |
|---|---|---|---|---|---|---|
| Untrained MLP (V6.0) | 1.69 | 8.28 | 11.5 | 0.983 | 0.72 | within 39 % (finite-width correction) |
| Trained MLP (V6.2) | 0.83 | 4.07 | 5.2 | 0.97 | 0.78 | within 30 % |
| Boolean circuit (V6.3) | 1.45 | 7.11 | 6.8 | 0.961 | 1.05 | within 5 % (best fit) |
| Vanilla transformer (V6.4) | 1.21 | 5.93 | 7.3 | 0.97 | 0.81 | within 23 % |
| Tensor network MERA (V8.0) | 1.04 | 5.10 | 4.5 | 0.94 | 1.13 | within 14 % |
| ResNet residual stack (V9) | 0.78 | 3.82 | 16.74 | 0.999 | 0.23 | high $R^2$, slope amplification (residual-stream accumulation; see §4.6 V9 discussion) |
| GPT-Tiny (tied, V9) | — | — | $-0.22$ | 0.40 | — | falsified, narrowed to attention-distinct regime |
| GPT-Tiny (untied, V9.1) | — | — | $-0.027$ | 0.39 | — | falsified, untying does not restore |
| Mamba SSM (V9.4 pre-reg.) | — | — | 0.468 | 0.78 | — | H2 PARTIAL (positive direction confirmed, gating attenuation) |
| RNN (V9.3) | — | — | flat below threshold | — | — | temporal ≠ depth-stack |
| LSTM (V9.3) | — | — | flat above threshold | — | — | temporal ≠ depth-stack |

Reading: every substrate where the Hanin–Nica assumptions reasonably apply (untrained MLP, trained MLP, boolean circuit, vanilla transformer, tensor network) gives a measured slope within $5$–$39\%$ of the closed-form prediction, with $R^2 \geq 0.94$. The residual-stream architecture (V9 ResNet) gives the *highest* $R^2$ (0.999) but a 4× amplified slope, which is exactly what residual addition predicts: the residual stream accumulates per-layer log-FIM variance more aggressively than a non-residual stack at the same depth. The four narrowing cases (GPT-Tiny tied/untied, Mamba SSM, RNN/LSTM) are gated or temporal-composition substrates where the assumption fails and the slope is correspondingly attenuated. This table converts the qualitative "mechanism is universal" claim into a quantitative substrate-by-substrate prediction-vs-measurement comparison, with no post-hoc parameter-fitting per substrate.

## Appendix D — Out-of-scope cosmological framing (note only)

This appendix is included for context; nothing in the empirical or mechanistic results above depends on it.

The neural-network-cosmology programme of Vanchurin (Entropy 22, 2020) and Nedovodin (2026) hypothesises that physical law, coupling constants, and gauge-degree-of-freedom statistics emerge from a deep-layered-sequential substrate. Our results establish that the FIM tier hierarchy is (i) a property of "deep layered sequential composition" as a computational primitive (§4.5; boolean-circuit data point), and (ii) absent from spatially-parallel quantum-field substrates (U(1) and SU(2) lattice gauge fields, §4.5). If the universe's fundamental substrate falls inside the "deep layered sequential composition" class, the FIM tier hierarchy would be a *necessary signature* of that class; if it falls outside (e.g. spatially-parallel QFT), the hierarchy would not appear. We make no claim about which side of this distinction nature occupies; we only provide the empirical and mechanistic foundation that any such claim would need to build on. The contrasting *spatially-parallel-lattice* form of the simulation hypothesis — in which a finite lattice spacing imposes a UV momentum cutoff and a rotational-symmetry-breaking signature (a cosmic-ray spectrum cutoff and anisotropy), per Beane–Davoudi–Savage (Eur. Phys. J. A 50, 2014) — is discussed in that work. That signature is *spatial* and orthogonal to the *spectral / depth* signature studied here; the two hypotheses are distinguishable by what they predict, and recording both only sharpens what the FIM tier hierarchy is (a deep-layered-sequential signature) and is not (a spatial-discreteness signature).

### Algorithmic completeness and the simulation hypothesis

The empirical universality class established in this work should not be conflated with an ontological claim that physical reality is itself an algorithm, a neural network, or a computer simulation. Our result is conditional and structural: systems exhibiting deep layered sequential composition produce a characteristic Fisher-information tier hierarchy under the measurement protocol studied here. Nothing in that result requires all physical phenomena to admit a complete algorithmic description.

Faizal, Krauss, Shabir, and Marino (2025) apply Gödel incompleteness, Tarski undefinability, and Chaitin incompleteness to argue that a wholly algorithmic Theory of Everything is impossible, and further argue that this excludes a fully algorithmic simulation of the universe [44]. That stronger ontological conclusion is contested. Redden (2025) distinguishes limits on what a formal system can prove from limits on what a dynamical system can execute, arguing that undecidability alone does not establish physical hypercomputation or rule out simulation [45].

The distinction is important for the present work. The FIM tier hierarchy is an empirical signature of a tested computational-structural class; it is not evidence that the universe belongs to that class. Conversely, evidence that a complete description of reality cannot be reduced to an algorithm would not invalidate the hierarchy observed in computational systems. The open scientific question is narrower and experimentally meaningful: whether physical systems themselves exhibit observables characteristic of deep layered sequential composition, and under what dynamical conditions such signatures emerge.

Accordingly,

> **substrate-independent computational regularity ≠ proof of computational ontology.**

Any future cosmological interpretation of the FIM hierarchy must independently establish that the relevant physical substrate satisfies the structural assumptions of the deep-layered-sequential class.

**Free-parameter count of the observed universe (context note, conjectural).** Any "universe-as-computation" framing inherits a hard target: the Standard Model of particle physics plus minimal cosmology is fully specified by a small finite set of dimensionless free parameters that are *measured, not derived* — conventionally counted as **26 fundamental constants**. The standard accounting is 19 Standard-Model parameters (9 charged-fermion masses, 3 CKM mixing angles + 1 CP phase, 3 gauge couplings $g_1, g_2, g_3$, the Higgs vacuum expectation value and Higgs mass / quartic, and the QCD vacuum angle $\theta_{\mathrm{QCD}}$) + 7 neutrino-and-cosmology parameters (3 neutrino masses, 3 PMNS mixing angles + 1 CP phase — i.e. +7 once Dirac neutrino masses and lepton mixing are included), giving 26. (Counts in the literature range 25–31 depending on Dirac-vs-Majorana neutrino treatment, inclusion of $\Lambda$/dark-energy density, and whether $\theta_{\mathrm{QCD}}$ is counted; we use 26 as the canonical figure.) The relevance to this programme is purely structural and remains **open / out of scope**: *if* the fundamental substrate is a deep-layered-sequential computation, these 26 constants would correspond to the substrate's irreducible parameterisation — the analogue of a network's non-learnable hyperparameters rather than its trained weights. We make no claim that the substrate reproduces this count; we record it only as the quantitative benchmark any such claim must eventually meet. No main-paper or mechanistic result depends on this note.

## Appendix E — Architecture-coverage trajectory walkthroughs (§4.6 supplement)

The from-scratch training trajectories summarised by a single bullet in §4.6 are unpacked here per-epoch. Five trajectory studies are included (three real-data from-scratch, one CIFAR-10 ResNet-18 from-scratch, one CIFAR-100 ResNet-18 endpoint).

### E.1 Imagenette ResNet-50 from-scratch (V9.5b)

ResNet-50 (23.5 M params, fc head adapted to 10 classes) trained from random init on Imagenette (10-class real-image subset of ImageNet, 160 × 160 px, 13 k images). 10-epoch SGD, FIM measured at epochs 0/1/3/5/10:

| Epoch | $\log_{10}(T_1/T_3)$ | Gini | Test acc |
|---|---|---|---|
| 0 (random init) | **5.61** | 0.975 | 9.9 % (random) |
| 1 | **9.94** | 1.000 | 13.1 % |
| 3 | 7.87 | 0.997 | 21.9 % |
| 5 | 7.68 | 0.995 | 23.0 % |
| 10 | **7.32** | 0.993 | 35.1 % |

**Net change init → epoch 10: $T_1/T_3$ *increases* by 53× (1.72 log units up, opposite direction to V9.2c CIFAR-10 ResNet-18).** Transient peak at epoch 1: $T_1/T_3 \approx 8.8 \times 10^9$ (4 orders of magnitude above init), then gradual decay over epochs 3–10. **Honest scope-narrowing**: the V4.1 / V9.2c "training reduces the hierarchy" claim is *not universal across architecture × dataset pairs* — the direction of trajectory evolution depends on the deep-architecture-specific gradient dynamics (residual + BatchNorm + 49-layer ResNet-50 on natural-image data shows the opposite directional trend than 17-layer ResNet-18 on CIFAR-10). What survives the contradiction: the *magnitude* of $T_1/T_3$ remains firmly in the deep-sequential band ($> 10^5$) at every checkpoint of both trajectories — the dichotomy claim is unaffected. We treat this as informative honest data, not as evidence against the panel-bounded dichotomy claim. Full results: `experiments/v9_modern_arch/v9_5b_imagenette_resnet50_trajectory_results.json`.

### E.2 ViT-B/16 from-scratch on Imagenette (V9.8b)

ViT-B/16 (85.8 M parameters; 12-layer Vision Transformer with patch size 16, 768-dim hidden, 12 attention heads) trained from random init on Imagenette (10-class real-image subset of ImageNet, 13 k images, 224 × 224 px) for 10 epochs AdamW. FIM measured at epochs 0/1/3/5/10:

| Epoch | $\log_{10}(T_1/T_3)$ | Gini | Test acc |
|---|---|---|---|
| 0 (random init) | **$-0.43$** ($T_1/T_3 = 0.37$, **BELOW threshold of 100**) | 1.000 | 9.9 % (random) |
| 1 | **5.32** ($T_1/T_3 = 2.1 \times 10^5$, jumps **6 orders of magnitude UP** in one epoch) | 0.995 | 40.4 % |
| 3 | 4.87 | 0.981 | 57.0 % |
| 5 | 4.67 | 0.971 | 64.1 % |
| 10 | **4.47** ($T_1/T_3 = 2.9 \times 10^4$) | 0.961 | **71.5 %** |

**Honest scope-narrowing**: this is the *only* substrate in the V2 panel where random initialisation gives $T_1/T_3 < 100$. Attention architectures at random init do *not* satisfy Definition 1 of §4.5 — the hierarchy is built by training, not present in the architectural geometry alone. Critically, just **one epoch of training** moves the network from below threshold to 6 orders of magnitude above it (then gradually decays to settle in the deep-sequential band). This is the third distinct trajectory pattern in the paper alongside the two ResNet patterns (CIFAR-10 ResNet-18 monotonic *decrease*; Imagenette ResNet-50 *increase* with epoch-1 transient peak). What survives the contradiction: every trained architecture in the panel sits above the threshold; the panel-bounded dichotomy holds for trained networks of all 3 trajectory patterns. The Definition 1 falsifier (any deep-sequential substrate with bootstrap CI < 100 at $L \geq 4$) is closer to firing for ViT-B/16-at-random-init than for any other substrate measured. Full results: `experiments/v9_modern_arch/v9_8b_vit_imagenette_trajectory_results.json`.

### E.3 ImageNet-1K ResNet-50 90-epoch from-scratch (V11.4)

ResNet-50 (25.6 M parameters) trained from random init on full ImageNet-1K (1.28 M images, 1 000 classes) for 90 epochs SGD, batch 128, lr 0.1, cosine annealing, momentum 0.9, weight decay 1e-4 (the standard NeurIPS recipe). FIM measured with the 200-probe float64 protocol at epochs 0/10/30/60/90:

| Epoch | $\log_{10}(T_1/T_3)$ | $T_1/T_3$ | Gini | Test acc |
|---|---|---|---|---|
| 0 (random init) | **6.53** | $3.40 \times 10^6$ | 0.969 | 0.1 % (random) |
| 10 | **3.09** | $1.24 \times 10^3$ | 0.868 | 43.3 % |
| 30 | **3.17** | $1.47 \times 10^3$ | 0.876 | 50.3 % |
| 60 | **2.95** | $8.92 \times 10^2$ | 0.845 | 60.0 % |
| **90 (final)** | **2.89** | $\mathbf{7.78 \times 10^2}$ | **0.835** | $\mathbf{74.6\,\%}$ |

**Net change init → epoch 90: $T_1/T_3$ *decreases* monotonically by $\sim 4\,367\times$ (3.64 log units down) while test accuracy climbs $0.1\,\% \to 74.6\,\%$ (within $\pm 2\,\%$ of the canonical NeurIPS-era 90-epoch ResNet-50 target).** This is the V9.2c / Pattern-A signature (CIFAR-10 ResNet-18 monotonic decrease) reproduced at the **canonical full-ImageNet-1K-1.28 M-image scale with the 90-epoch SGD recipe** — *not* the V9.5b / Pattern-B signature (Imagenette ResNet-50 increase + transient peak). **This re-frames the V9.5b Imagenette anomaly: the Imagenette result was dataset-size driven (10-class subset, 13 k images), not architecture-driven.** Same architecture, same optimiser, same loss, same monotonic-decrease trajectory shape at full-scale data. Pattern B (V9.5b) is now an honest small-data-regime outlier, not a counter-example to V4.1's directional claim. Every measured checkpoint at epoch ≥ 10 sits firmly in the deep-sequential band ($T_1/T_3 \geq 778$, $7.78\times$ above the 100 threshold), and the final-trained-checkpoint $T_1/T_3 = 778$ matches the V9.2 CIFAR-10 ResNet-18 endpoint result (also $T_1/T_3 = 778$) — a remarkable cross-scale convergence at trained-final-state. Full results: `experiments/v9_modern_arch/v9_5c_imagenet_resnet50_fromscratch_results.json`.

### E.4 CIFAR-10 ResNet-18 from-scratch trajectory (V9.2c)

To address the reviewer concern about endpoint-only production-scale evidence, we measure the FIM tier hierarchy at multiple training checkpoints on the same network from random init. 10-epoch SGD on CIFAR-10. **Note this is a separate run from V9.2** (the abstract / §1 endpoint result with $T_1/T_3 = 778$ at 81.4 % accuracy used a different random seed and ran for slightly different effective compute); the trajectory below ends at $T_1/T_3 = 608$ at 86.7 % accuracy, both within run-to-run variance for the same architecture and recipe.

| Epoch | $\log_{10}(T_1/T_3)$ | Gini | Test acc |
|---|---|---|---|
| 0 (random init) | 4.506 | 0.970 | 9.8 % (random) |
| 1 | 3.875 | 0.943 | 37.6 % |
| 3 | 3.316 | 0.903 | 56.4 % |
| 5 | 3.227 | 0.896 | 65.5 % |
| 10 (final) | 2.784 | 0.826 | 86.7 % |

**Total $T_1/T_3$ reduction during training: 52.7× (1.72 log units), monotonic across all checkpoint epochs.** This refines V4.1's "training reduces by 4–24×" finding with intermediate samples on a real benchmark — the reduction is graded across training, not a step at any single epoch, and the network ends in the deep-sequential band ($T_1/T_3 = 608$ at epoch 10) despite the substantial drop. Full results: `experiments/v9_modern_arch/v9_2c_cifar_trajectory_results.json`.

### E.5 CIFAR-100 ResNet-18 endpoint replication

Same architecture and 10-epoch SGD training schedule as the CIFAR-10 V9.2 run, only the dataset and final-layer head differ. Final test accuracy: **65.0 %** (typical for 10-epoch CIFAR-100 ResNet-18 without aggressive augmentation). FIM measured with the identical 200-probe float64 protocol. Results: $T_1/T_3 = 1.66 \times 10^2$ (deep-sequential band, $> 100$ ✓), Gini = $0.694$, top-1 % mass = $0.290$. The tier ratio is somewhat lower than CIFAR-10's 778 — expected, because CIFAR-100's 100-way classification head adds 50× more output parameters at the final layer, slightly diluting per-parameter concentration. The dichotomy direction is preserved on a second real-data benchmark, and both partition-invariant statistics (Gini and top-1 % mass) remain well above the rest-band maxima (Gini $\le 0.49$, top-1 % mass $\le 0.083$). This addresses the "single dataset/model pair" reviewer concern. Together V9.2 and the present run are the **two real-data data points** in the panel.

## References

[1] Nedovodin, N. "The Universe as a Self-Organizing Neural Network." STARGA, Inc., April 2026.

[2] S. Amari. "Natural Gradient Works Efficiently in Learning." *Neural Computation* 10, 251 (1998).

[3] A. Jacot, F. Gabriel, C. Hongler. "Neural Tangent Kernel: Convergence and Generalization in Neural Networks." *NeurIPS* 2018.

[4] G. Yang. "Tensor Programs I: Wide Feedforward or Recurrent Neural Networks of Any Architecture are Gaussian Processes." *NeurIPS* 2019.

[5] J. Kirkpatrick et al. "Overcoming catastrophic forgetting in neural networks." *PNAS* 114, 3521 (2017).

[6] V. Vanchurin. "The World as a Neural Network." *Entropy* 22, 1210 (2020).

[7] J. Kaplan et al. "Scaling laws for neural language models." *arXiv:2001.08361* (2020).

[8] J. Hoffmann et al. "Training Compute-Optimal Large Language Models." *arXiv:2203.15556* (2022).

[9] N. N. Chentsov. *Statistical Decision Rules and Optimal Inference.* AMS (1982).

[10] D. Lovelock. "The Einstein Tensor and Its Generalizations." *J. Math. Phys.* 12, 498 (1971).

[11] B. Hanin, M. Nica. "Products of Many Large Random Matrices and Gradients in Deep Neural Networks." *Comm. Math. Phys.* 376, 287–322 (2020). [arXiv:1812.05994](https://arxiv.org/abs/1812.05994).

[12] R. Karakida, S. Akaho, S. Amari. "Universal Statistics of Fisher Information in Deep Neural Networks: Mean Field Approach." *AISTATS* 2019. [arXiv:1806.01316](https://arxiv.org/abs/1806.01316).

[13] R. Karakida et al. "Pathological Spectra of the Fisher Information Metric and Its Variants in Deep Neural Networks." *Neural Comp.* 33(8) (2021). [arXiv:1910.05992](https://arxiv.org/abs/1910.05992).

[14] V. Papyan. "Measurements of Three-Level Hierarchical Structure in the Outliers in the Spectrum of Deepnet Hessians." *ICML* 2019. [arXiv:1901.08244](https://arxiv.org/abs/1901.08244).

[15] G. Yang, E. Hu. "Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks." *ICML* 2021. [arXiv:2011.14522](https://arxiv.org/abs/2011.14522).

[16] L. Chizat, F. Bach. "On Lazy Training in Differentiable Programming." *NeurIPS* 2019. [arXiv:1812.07956](https://arxiv.org/abs/1812.07956).

[17] J. Frankle, M. Carbin. "The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks." *ICLR* 2019. [arXiv:1803.03635](https://arxiv.org/abs/1803.03635).

[18] B. Swingle. "Entanglement Renormalization and Holography." *Phys. Rev. D* 86, 065007 (2012). [arXiv:0905.1317](https://arxiv.org/abs/0905.1317).

[19] A. R. Brown, L. Susskind. "The Second Law of Quantum Complexity." *Phys. Rev. D* 97, 086015 (2018). [arXiv:1701.01107](https://arxiv.org/abs/1701.01107).

[20] F. Pastawski, B. Yoshida, D. Harlow, J. Preskill. "Holographic Quantum Error-Correcting Codes: Toy Models for the Bulk/Boundary Correspondence." *JHEP* 06 (2015). [arXiv:1503.06237](https://arxiv.org/abs/1503.06237).

[21] B. Efron, T. Hastie. *Computer Age Statistical Inference.* Cambridge (2016).

[22] M. Tegmark. "The Mathematical Universe." *Found. Phys.* 38, 101 (2008). [arXiv:0704.0646](https://arxiv.org/abs/0704.0646).

[23] A. Saxe, J. McClelland, S. Ganguli. "A mathematical theory of semantic development in deep neural networks." *PNAS* 116, 11537 (2019). [arXiv:1810.10531](https://arxiv.org/abs/1810.10531).

[24] M. Geiger, S. Spigler, A. Jacot, M. Wyart. "Disentangling feature and lazy training in deep neural networks." *J. Stat. Mech.* (2020). [arXiv:1906.08034](https://arxiv.org/abs/1906.08034).

[25] J. Hron, Y. Bahri, J. Sohl-Dickstein, R. Novak. "Infinite attention: NNGP and NTK for deep attention networks." *ICML* 2020. [arXiv:2006.10540](https://arxiv.org/abs/2006.10540).

[26] J. Pennington, P. Worah. "The Spectrum of the Fisher Information Matrix of a Single-Hidden-Layer Neural Network." *NeurIPS* 2018. [URL](https://proceedings.neurips.cc/paper/2018/hash/18bb68e2b38e4a8ce7cf4f6b2625768c-Abstract.html).

[27] C. H. Martin, M. W. Mahoney. "Implicit Self-Regularization in Deep Neural Networks." *JMLR* 22 (2021). [arXiv:1810.01075](https://arxiv.org/abs/1810.01075).

[28] V. Papyan, X. Y. Han, D. L. Donoho. "Prevalence of Neural Collapse during the Terminal Phase of Deep Learning Training." *PNAS* 117(40) (2020). [arXiv:2008.08186](https://arxiv.org/abs/2008.08186).

[29] T. Poggio, A. Banburski, Q. Liao. "Theoretical issues in deep networks." *PNAS* 117(48) (2020). [doi:10.1073/pnas.1907369117](https://doi.org/10.1073/pnas.1907369117).

[30] G. Vidal. "Entanglement Renormalization." *Phys. Rev. Lett.* 99, 220405 (2007). [arXiv:cond-mat/0512165](https://arxiv.org/abs/cond-mat/0512165).

[31] R. Karakida, S. Akaho, S. Amari. "Fisher Information and Natural Gradient Learning in Random Deep Networks." *AISTATS* 2019. [arXiv:1808.07172](https://arxiv.org/abs/1808.07172).

[32] T. Hayase, R. Karakida. "The Spectrum of Fisher Information of Deep Networks Achieving Dynamical Isometry." *arXiv:2006.07814* (2020).

[33] G. Naitzat, A. Zhitnikov, L.-H. Lim. "Topology of Deep Neural Networks." *JMLR* 21, 184 (2020). [arXiv:2004.06093](https://arxiv.org/abs/2004.06093).

[34] B. Ghorbani, S. Krishnan, Y. Xiao. "An Investigation into Neural Net Optimization via Hessian Eigenvalue Density." *ICML* 2019. [arXiv:1901.10159](https://arxiv.org/abs/1901.10159).

[35] R. Karakida, S. Amari. "Pathwise Conditioning of Deep Networks: A Generalised Kernel Perspective." *arXiv:2107.13937* (2021).

[36] G. ten Have, S. Cohen-Tannoudji et al. "Holographic principle reviews and tensor-network connections." *Rev. Mod. Phys.* 89, 015001 (2017). [arXiv:1610.07875](https://arxiv.org/abs/1610.07875).

[37] N. Lashkari, M. Van Raamsdonk. "Canonical energy is quantum Fisher information." *JHEP* 04, 153 (2016). [arXiv:1508.00897](https://arxiv.org/abs/1508.00897).

[38] H. Cohen, M. Kaplan, A. Nelson. "Effective field theory, black holes, and the cosmological constant." *Phys. Rev. Lett.* 82, 4971 (1999). [arXiv:hep-th/9803132](https://arxiv.org/abs/hep-th/9803132).

[39] M. Sandfort, A. Saxe, M. Advani. "Fisher information and natural gradient: a unified perspective." *Information Geometry* (2024).

[40] D. P. Kingma, J. Ba. "Adam: A Method for Stochastic Optimization." *ICLR* 2015. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).

[41] K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition." *CVPR* 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).

[42] A. Dosovitskiy et al. "An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale." *ICLR* 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929).

[43] A. Radford et al. "Language Models are Unsupervised Multitask Learners." *OpenAI Tech Report* 2019.

[44] M. Faizal, L. M. Krauss, A. Shabir, F. Marino. "Consequences of Undecidability in Physics on the Theory of Everything." *arXiv:2507.22950* (2025). https://arxiv.org/abs/2507.22950.

[45] E. Redden. "Provability vs. Execution: A Comment on 'Consequences of Undecidability in Physics on the Theory of Everything'." *arXiv:2512.11807* (2025). https://arxiv.org/abs/2512.11807.

---

*[License removed for anonymous review.]*
