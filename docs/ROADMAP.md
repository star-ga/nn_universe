# nn_universe — Master Roadmap

**Last updated:** 2026-05-13
**Current status:** NeurIPS 2026 main-track submission packaged (9 pages, anonymous). V12 cluster follow-up planned, scripts landed, awaiting compute. All in-paper wordsmithing gaps closed.

This is the single canonical place for "what's left, in what order, on what hardware, at what cost". Sub-docs below have detail.

---

## TL;DR

```
SUBMISSION-READY now  →  paper.pdf of the submission bundle  (9pp, anonymous)
                          docs/fim_tier_hierarchy_neurips2026.md  (source)

NEXT SUBMISSION-WORK  →  V12 cluster follow-up (camera-ready / journal track)
                          docs/cluster_roadmap_v12.md  (plan)
                          docs/preregistration_v3.md  (locked predictions + falsifiers)
                          scripts/run_v12_cluster.sh  (driver)
                          experiments/v12_*/run.py     (all 5 scripts landed)
```

---

## Stage 0 — Submission state (DONE)

| Artifact | Path | Status |
|---|---|---|
| Paper PDF (main) | `submission/paper.pdf` (submission bundle, not in this repository) | 9 pages, NeurIPS 2026 header, anonymous |
| Supplementary PDF | `submission/supplementary.pdf` (submission bundle, not in this repository) | 10 pages |
| Submission bundle | `submission.zip` (not in this repository) | refreshed |
| Markdown source | `docs/fim_tier_hierarchy_neurips2026.md` | V11.8 + pre-submission fixes |
| Reproducibility | `docs/neurips_reproducibility_checklist.md` | filled |
| Pre-registration v2 | `docs/preregistration_v2.md` | σ_min + α-drift |
| Pre-registration v3 | `docs/preregistration_v3.md` | V12 items 1–5 locked |
| Anonymity | Anonymous author block in the submission bundle only | the repository names the author: Nikolai Nedovodin (STARGA, Inc.) |

Gaps that require new compute (not text edits) are enumerated in Stage 1 and pre-registered.

---

## Stage 1 — V12 cluster follow-up (SCRIPTS LANDED, awaiting compute)

Full plan: [docs/cluster_roadmap_v12.md](cluster_roadmap_v12.md). Orchestration driver: `scripts/run_v12_cluster.sh`. Locked preregistration: [docs/preregistration_v3.md](preregistration_v3.md).

### V12 commit ledger

| Commit | Artifact | Status |
|---|---|---|
| A | `experiments/v12_partition_invariant/run.py` — 13-substrate FIM with raw arrays + Gini/r_eff/top-1% (item 1) | ✅ landed |
| B | `experiments/v12_production_multiseed/run.py` — 5-seed probe-re-randomisation at ResNet-50 / ViT-L / GPT-2-large / Mamba-790M (item 3) | ✅ landed |
| C | `experiments/v12_probe_convergence_large.py` — probe-convergence sweep on Pythia-2.8B at n ∈ {50,100,200,400,800,1600} (item 4) | ✅ landed |
| D | `experiments/v12_nondeep_control/run.py` — 300M-param RFF kernel ridge control (item 5) | ✅ landed |
| E | `experiments/v12_lm_loss_fim/run.py` — real LM-loss FIM on Pythia / OLMoE / Mamba via Pile validation (item 2) | ✅ landed |
| F | `docs/preregistration_v3.md` — V12 items 1–5 with locked decision rules + falsifiers | ✅ landed |
| G | `experiments/v12_partition_invariant/aggregate.py` + `decision_rules.py` — verdict pipeline | ✅ landed |
| H | `docs/v12_results.md` — post-run writeup | ⏳ blocked on compute |
| I | Camera-ready paper integration (move Theorem 1' to main, integrate V12 results) | ⏳ blocked on compute |

All V12 commits **A–G are scripts only — no compute fired yet**. They are runnable on either local 4070×2 or rented Runpod H200.

### To start V12 compute

When ready (user authorisation required):
```bash
# Path A — rent 1× H200 ($32, 8 hours total)
scripts/run_v12_cluster.sh h100         # prints the runpod recipe

# Path B — local 4070×2 (free, 5-7 days)
ssh-add ~/.ssh/<host_b_key>             # ensure SSH to second 4070 box works
scripts/run_v12_cluster.sh dual host_b  # embarrassingly-parallel orchestrator

# Path C — single GPU here (subset only)
scripts/run_v12_cluster.sh local
```

The orchestration script is idempotent. SHA-256-hash the preregistration_v3.md + scripts directory and add to the commit message BEFORE the first compute fires (item-by-item locks per `docs/preregistration_v3.md` §"Locked at commit time").

---

## Stage 2 — Camera-ready (after NeurIPS 2026 accept)

If accepted:
1. Run V12 (Stage 1) — 5–7 days
2. Integrate V12 results — Commit I above
3. Add acknowledgements (post-anonymity): named advisors, if any
4. Deanonymise: re-add `Anonymous Author(s)` → real author block in `wrapper.tex`
5. License: restore from `[License removed for anonymous review]`
6. Final pre-submission rigor review on camera-ready PDF
7. Submit camera-ready

If rejected:
- Workshop fallback: NeurIPS 2026 Foundations of Deep Learning workshop
- Or: ICLR 2027 cycle with V12 already integrated → stronger submission
- Or: arXiv first-release with V12 + journal track (JMLR or TMLR)

---

## Stage 3 — Future work explicitly out of scope of this paper

| Item | Owner | Timeline |
|---|---|---|
| Formal Hanin–Nica extension theorem to attention/SSM/residual (V12 item 7) | Theorist collaboration after acceptance | Separate paper, ~6 months |
| Multiplicative-chaos framing of the depth cascade | Reading item; feeds the row above | Unscheduled |
| Reparameterization invariance of the tier hierarchy — see [docs/reparameterization_invariance_2026-08-31.md](reparameterization_invariance_2026-08-31.md) | Open falsifier; ~4-6 h CPU for the decisive toy case | Unscheduled |
| Tier statistics on a deterministic MIND sort (`std/sort`): one sort per FIM array, selection for top-1% mass and T1/T3, the same bits on CPU, GPU, TPU and NPU, each with a run record; a substrate with no run record is UNVERIFIED — see [docs/deterministic_sort_tier_stats_2026-11-29.md](deterministic_sort_tier_stats_2026-11-29.md) | Waits on MIND `std/sort` (float keys, 64-bit lengths, selection). Cross-check only, after the V12 verdicts; the V12 scripts stay locked | Unscheduled |
| 4D + Lorentz-signature spacetime emergence | Parent framework, open theoretical question | Indefinite |
| Real α-drift on UVES + HIRES + SDSS DR18 | Already in `docs/preregistration_v2.md` §2.C | Separate cosmology paper |
| Oscillatory control systems for the information-matrix analysis: a damped wave recurrence and a diffusion recurrence as a matched pair of synthetic systems. A separate preregistration fixes the parameterized system, an explicit statistical likelihood, differentiable observables, the definition of the information matrix, the parameter count, the depth and the recurrence length, matched randomization and the control systems. It keeps the recurrent evolution of one operator apart from a deep layered computation. A spectral resemblance supports no cosmological and no universality statement. The frozen V12, FIM, Onsager and cosmology protocols and `docs/preregistration_v3.md` do not change | Deferred; NOT_RUN; no execution before the frozen gates permit it | Unscheduled |

---

## Other open items in `submission_checklist.md`

- [x] `docs/fim_tier_hierarchy_neurips2026.md` — final paper source
- [x] `docs/fim_tier_hierarchy_neurips2026.pdf` — built via NeurIPS 2026 template (V11.8 + pre-submission fixes)
- [x] `docs/v6_0_mechanism_hanin_nica.md` — mechanism writeup
- [x] `docs/preregistration_v2.md` — locked predictions (V2.0)
- [ ] `docs/preregistration_v3.md` — V12 items locked (next commit F)
- [x] `docs/h200_cluster_runbook.md` — σ_min cluster ops
- [x] `docs/neurips_reproducibility_checklist.md` — filled
- [x] All `experiments/v*/` paper-referenced scripts present
- [x] `run_all.sh` — full pipeline
- [x] tests pass, git clean
- [x] anonymisation pass complete
- [x] cross-references valid
- [x] no TODO/in-progress markers in public docs
- [x] author attribution — Anonymous only
- [ ] V12 commits A–I (next)

---

## Files this roadmap depends on

- `docs/cluster_roadmap_v12.md` — V12 detail
- `docs/preregistration_v2.md` — locked V2 predictions
- `docs/h200_cluster_runbook.md` — σ_min runbook (separate from V12)
- `docs/submission_checklist.md` — submission readiness
- `scripts/run_v12_cluster.sh` — V12 driver
- `scripts/build_trimmed.sh` — paper-PDF build
- `scripts/reproduce_main_results.sh` — full-pipeline replay

## Scope and change rules

1. **The submission text is frozen.** `paper_main_v11_8_anon.md` changes only when camera-ready triggers (acceptance + V12 integration).
2. **V12 commits A–I** are independent and follow the dependency order A → B → C → D → E → F → G → H → I.
3. **Work outside V12** has its own roadmap (for example `docs/preregistration_v2.md` for cosmology-side work, and the mind-mem repository for memory-system work).
4. Pre-submission rigor review notes are stored locally only; this public repo carries the locked predictions + falsifiers (`docs/preregistration_v3.md`), not the review correspondence.

## Deterministic sort and sum paths for the tier statistics (2026-12-01)

Status: Proposed; implementation and validation pending.

Based on recent research. Documentation only. No code of this section exists. No performance claim. The rails of `docs/deterministic_sort_tier_stats_2026-11-29.md` stay in force. The V12 scripts and `docs/preregistration_v3.md` do not change, and the V12 verdicts come from the locked numpy pipeline. The MIND path is a cross-check that runs after the V12 verdicts exist. It uses the same statistic definitions. This repository holds no timings. A result counts as the same on CPU (x86-64 and AArch64), GPU, TPU and NPU only with a run record for that substrate. A substrate with no run record has the state UNVERIFIED.

### Tier statistics on the standard sort (2026-12-01)

Status: Proposed; implementation and validation pending.

It waits for a standard-library sort in the MIND compiler. The compiler roadmap has no public entry for that sort yet, so this section lists the needs of this repository.

Owned work: a MIND cross-check program computes the three tier statistics of `experiments/v12_partition_invariant/run.py`. These are the Gini coefficient, the top-1% mass and the ratio of the top-1% mean to the bottom-50% mean. The Gini coefficient comes from one full sort of each array. The other two statistics come from a selection entry that needs only part of the order. The sort needs a float form with a stated NaN rule, 64-bit lengths and indices, and a selection entry. The NaN rule is the total order of the bit pattern. The sort reorders the values and changes no byte of any value. The statistic filter keeps only values of at least zero, so it removes NaN before the sort. The cross-check maps `-0.0` to `+0.0` before the sort. The comparison maps it on the numpy side too (pass criterion 1 of the sort note). The locked V12 script does not map it and does not change. The first slice is a fixture set and a comparison harness, with no model run.

Acceptance: on each fixture, the sorted array has the same bytes as the numpy output after both sides map `-0.0` to `+0.0`. The fixtures hold the empty array, an array of equal values and a mix of `+0.0` and `-0.0`. They also hold subnormal values and infinities. A test build with a lowered length limit covers the code path for a length above the 32-bit limit. One planted changed byte in the sorted output fails the comparison (positive control). The selection results equal the entries of the full sort at the same ranks.

### Deterministic sums under the float policy and the fixed fold tree (2026-12-01)

Status: Proposed; implementation and validation pending.

It follows the entries "Float fusion policy and bit-equal function versions (2026-12-01)" and "Value-deterministic parallel loops on native threads (2026-12-01)" of the compiler roadmap (2026-12-01).

Owned work: the sums of the cross-check (the running sum, the total, the top-mass sum and the means) use the strict float path. The compiler emits no fused multiply-add unless the program calls the named fused operation, and no estimate instruction enters. A total is the fixed fold tree of the parallel value rule, which gives the bytes of the single-thread tree for each worker count. The running sum is the sequential left fold. The summation order differs from the numpy order, so the numpy comparison needs a stated tolerance.

Acceptance: the MIND statistics have the same bytes on CPU (x86-64 and AArch64), GPU, TPU and NPU, each with a run record. Pass criterion 2 of the sort note asks for two hosts with different CPU architectures. That is the CPU minimum, and it stays in force. Each other substrate stays UNVERIFIED until a run record exists. A text fixes the tolerance of criterion 3 before the first comparison. The tolerance covers the difference in summation order. The statistics are equal for 1, 2, 3 and 4 workers and for a count above the number of leaves. A fold in completion order fails the test (positive control). Known fused and unfused test values give one result.


## Relational time and emergent metric signature research (2026-12-05)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

Owned work: Primary scientific intake: independent reproduction of coarse-grained entropy clocks and conditional quantum clocks, and piecewise-flat metric signature sampling. Define substrate without hidden time, Lorentzian labels, preferred slicing or target dimension; audit update/training iteration and external sampling labels. Ordinary Fisher information is positive semidefinite; a Lorentzian metric requires an independently justified indefinite construction, not a sign flip. Reuse current information-geometry/null-cone research. Reproduce exact source ensemble before sweeping priors, cutoff, dimensions, topology, degeneracy and mesh size; compare 3+1, 2+2, Euclidean and null outcomes; add justified Regge dynamics and measures, no interpreting complex weights as probabilities. Derive causal partial order, light cones, emergent speed, continuum limit, locality and effective Lorentz symmetry with error bounds. Compare causal-set, tensor-network/random-graph and imposed-geometry baselines; freeze falsifiers, held-out dimension/signature and clock regimes, distinguish conditional fit from emergence. Test multiple internal clocks, entropy estimator dependence, reversibility, clock failure and recurrence; physical time disappearance or simulation hypothesis not established. Define differentiating observable before candidate search. Reconcile active research branch without overwriting it; no scientific status change. This entry is the research plan of the Stage 3 row "4D + Lorentz-signature spacetime emergence"; the submission text stays frozen. One gate before this work: the full source texts, the data bytes, the license and the hashes are recorded. The replication campaign is defined in this repository: frozen source, data, estimator, independent references, units, uncertainty and acceptance before any search; all refusals and negative outcomes are retained.

Acceptance: the source ensemble is reproduced within a preregistered uncertainty before any sweep; held-out dimension, signature and clock regimes; matched baselines. Exact canonical outputs have the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED; stochastic results are qualified apart.

## Sparse multiresolution scientific model experiments (2026-12-09)

Status: BACKLOG / NOT_RUN. Documentation-only proposal for later independent review; default off. Existing ownership, holds, release gates and priorities prevail. Reuse qualified components before adding interfaces; no implementation authorized.

Do not alter the frozen FIM/Onsager cosmology protocol or claim physical validation from sparse representation. After current preregistered work, consider sparse fields and multiresolution approximations on synthetic systems with known solutions. Compare with dense reference, conservation/error metrics, active-set sensitivity, discretization convergence and matched compute; distinguish numerical approximation from a model's physical predictions.

Acceptance: pin exact source, numeric profile and inputs; use independent references and positive/negative controls; compare matched correctness, work, memory, end-to-end latency and failure/refusal behavior as applicable. Report actual measured substrates and scope, not projected parity or novelty; unrun targets UNVERIFIED.


## GCV — Geometric Complexity and Verification (2026-12-09)

Status: BACKLOG / NOT_RUN; deferred applicability review within existing research gates and roadmap-fit decisions.

- GCV-10: deferred mathematical-method review of Hopf S1 bundles, holonomy, group averaging and compact state spaces, only for explicit candidate information-geometry structures with defined observables. Verify symmetry, topology, gauge invariance, independent numerical and analytic references and falsification conditions. A SAT encoding or compactness theorem supplies no evidence that spacetime, gravity or physical constants emerge.
- Acceptance: independently checked mathematical premises, precise domain and cost model, positive and negative controls, explicit unsupported obligations and reproducible evidence. No transfer of an unverified P = NP claim. New implementation/tests exclusively Pure MIND where supported; record missing compiler prerequisites. No implementation, proof promotion, deployment, spend or release change authorized.


## Mathematical technique distillation — expert commentary intake (2026-12-11)

Status: BACKLOG / NOT_RUN; deferred source and applicability review under existing ownership, fit decisions, priorities, proof-policy and release gates. Extend existing research infrastructure rather than a new programme.

- Deferred relevance review: inverse geometric construction using varying complex-torus fibrations, singular fibers and topology recognition; separately examine correlation decay, lattice energy and variational structure only for explicit candidate models and observables. Distinguish almost-complex versus integrable, finite numerical checks versus topological theorem, lattice versus continuum and Euclidean versus Lorentzian models. Require independent references, controlled limits, null models and falsifiers. No implication of emergent spacetime, gravity or simulation hypothesis.
- Source: recent research (expert commentaries). Informal expert interpretation and editorial summaries are not independent theorem admission; pin underlying manuscripts, revisions, rights and exact claims before reproduction.
- Acceptance: exact statement and assumption scope, independent reference and negative controls for invalid generalization/transfer, source provenance, matched cost and explicit unresolved obligations. All eligible new owned implementation/tests Pure MIND; name missing prerequisites. No implementation, proof promotion, source/data transfer, research execution, spending, training, deployment or release change authorized by this entry.


## Mathematical results families — December 12 release intake (2026-12-13)

Status: BACKLOG / NOT_RUN; source and applicability review within existing ownership and qualification gates. Extend existing research, not a new programme.

- Conditional source review only: arithmetic tensor geometry, adelic comparison, Hodge filtrations and monodromy may supply mathematical techniques for an explicitly specified geometric or information-theoretic model. First identify exact mathematical object, map, assumptions, observable, null model and falsifier; distinguish number-field completion from physical spacetime and period relations from empirical dynamics. No claim of emergent spacetime, physics, or simulation hypothesis from these number-theory manuscripts. No new physics lane.
- Source: recent research. Pin exact source revisions, statements, rights and dependencies before reuse. External kernel results are not native admission; review each theorem separately.
- Acceptance: independently checked exact scope, assumption closure, source provenance, negative controls, full resource cost where applicable, explicit unsupported cases. Pure MIND for new owned work where supported. Existing compiler, verifier, privacy and release gates prevail. No research execution, spend, deployment, publication or proof status promotion authorized by this entry.


## Recursive model-universe research — applicability intake (2026-12-13)

Status: BACKLOG / NOT_RUN; deferred feasibility review within existing ownership, fit decisions and verification gates. This is a proposed research question, not an established physical theory.

- Primary owner, future Stage 3 theoretical track separate from frozen V12/FIM/Onsager and cosmology protocols. RMU0–8: literature and definition audit; candidate arithmetic-geometric substrates; emergent effective laws; endogenous bounded rule discovery; recursive construction of model worlds; parent-to-child invariants; selection and rule evolution; distinct physical predictions (only with explicit physical bridge); independent replication. Define model U=(S,F,I,O), internal agent and construction map G; separate external simulator clock, resources, evaluator, code/seed inheritance and initial-condition correlations from internal observables. Start with bounded cellular automata/finite graphs, fixed-rule and randomized-search baselines; compare no-parent/shuffled-parent and matched inherited-state controls. Preregister held-out rules, causal interventions, lineage reconstruction accuracy, effective geometry and uncertainty, degeneracy and no-transfer falsifiers. A model-world constructor is not a physical universe generator; neither successful recursion nor lineage detection in a simulation demonstrates physical ancestry. No modifications to submission or locked experiments.
- Literature: recent research. Absolute shtukas are a separate mathematical candidate, not a demonstrated physical mechanism. Pin exact sources/rights and claims before reuse.
- Acceptance: frozen mathematical model, independent reference and negative controls, matched cost, explicit confounders, bounded deterministic replay where applicable and separate stochastic uncertainty. Pure MIND for eligible new owned canonical implementations/tests; record missing compiler capabilities. No change to current priorities, scientific flags, implementation authorization, spending, training, deployment or release.


**Finite reference case for blind structure discovery (2026-12-20, proposed, NOT_RUN).** For the existing Stage 3 finite-model comparison, enumerate all four rules on bits (x,h) with x' either x or x XOR h and h' either h or 0. Reveal only x. Reset to (0,0) before each trial. Without intervention all four predict the same trace. With a single permitted flip of h before the first update, the observations at times 0,1,2 are 000 for both x'=x rules, 010 for XOR with retained h, and 011 for XOR with cleared h. Require the observer to return the full compatible class, including both indistinguishable rules for 000. Check all 16 rule/state transitions via an independent truth table before freezing the fixture. These are analytic expectations for the specified observation protocol. Keep the existing prerequisites and all frozen experiments unchanged.

## Arithmetic spectral dynamics — operator research intake (2026-12-13)

Status: BACKLOG / NOT_RUN; deferred source and feasibility review, within existing ownership, fit decisions and verification gates.

- Deferred Stage 3 theoretical review only, preserving frozen V12/FIM/Onsager and cosmology protocols: assess whether a separately constructed arithmetic spectral operator admits a mathematically specified mapping to candidate neural substrate dynamics, symmetries or effective geometry. Require explicit domain, observable, units, map, null model and differentiating physical prediction. GUE agreement, spectral match or even an RH proof is not evidence that primes govern physical reality. Reuse existing information geometry and recursive model research; no new physics campaign.
- Source: recent research. Pin exact manuscripts, statements, revisions, rights and dependencies before reuse. Reported finite spectral convergence is not a proved global limit; an ODE for xi is not automatically a self-adjoint spectral realization.
- Acceptance: exact mathematical scope/domain, independent reference, falsifiers, multiplicity and error/limit controls as applicable, complete resource cost, reproducible evidence, explicit open obligations. Pure MIND for eligible new canonical owned implementations/tests. No change to current priorities, proof status, implementation authorization, spending, training, deployment or release.


## Observable histories and minimum predictive memory (2026-12-21)

P1 review proposal · BACKLOG / NOT_RUN. Existing priorities and approval gates remain in force.

For a finite deterministic toy system, freeze the allowed interventions, observation map and prediction horizon. Partition reachable histories by their outputs under every allowed future input sequence through that horizon. If K histories are pairwise distinguishable, an exact deterministic predictor with no external history needs at least K internal states. Supply a separating continuation for each pair.

Start with four candidate rules, two indistinguishable under passive observation. Add one probe and recompute the partition. Report rule identification separately from predictor state count. For a communication claim, specify the cut and all shared information. Keep noisy observations and extrapolation to physical systems outside the result unless separately justified. This is a proposed falsification test, with no change to empirical results.


## Test whether spectral observations identify dynamics (2026-12-29)

Status: Proposed; implementation and validation pending.

Priority P1. Existing priorities, holds and approval requirements remain in force.

Owned work: Extend the finite observational equivalence review. Compare two symmetric matrices with identical eigenvalues and multiplicities but different responses to a fixed labeled probe. Start with diag(1,2) and diag(2,1) and the first coordinate vector. Treat coordinate permutations as equivalent when the probe is transformed with the system.

Acceptance: Record the allowed observations and symmetry group before testing. Distinguish eigenvalue agreement, dynamical equivalence and physical interpretation. Require an independent prediction before extending any finite analogy to a physical model.

## Test which measurements distinguish equivalent spectral models (2026-12-29)

Status: Proposed; implementation and validation pending.

Priority P2. Existing priorities, holds and approval requirements remain in force.

Owned work: Extend the existing two-matrix probe example to a three-dimensional symmetric operator with a repeated eigenvalue. Rotate the operator relative to a fixed probe while preserving eigenvalues. Compare the moments of the probe response with a control that rotates both together.

Acceptance: Compute the response using spectral projectors so a basis change inside a repeated eigenspace cannot change it. Predeclare a second probe and test whether it separates models indistinguishable to the first. Report remaining equivalences and counterexamples. This finite experiment carries no claim about physical reality.

## Distinguish observation limits from a physical endpoint (2027-01-01)

Proposed review only. NOT_RUN. Existing priorities, holds and approval requirements remain in force.

Future work outside V12. Extend the finite observable-history test using [vacuum collapse](https://github.com/openai/math/blob/a2bbc6fd79ca59f967fa6599169d1e688ca75185/CONTENTS.md#family-390) and [Newtonian computation](https://github.com/openai/math/blob/a2bbc6fd79ca59f967fa6599169d1e688ca75185/CONTENTS.md#family-391) as separate motivations. Freeze a finite observation map and horizon. Compare two toy histories with the same visible prefix where one continues outside the sensor range and the other terminates in the model.

Acceptance: Require identical verdicts on identical observations. Predeclare a wider sensor or longer horizon that separates the histories, or report non-identifiability. Distinguish an observation cutoff, coordinate failure and actual termination. Finite traces establish neither cosmic censorship failure nor universal computation. Preserve the frozen paper and V12 schedule.

## Test whether finite local derivatives identify a remote observable (2027-01-01)

Proposed review only. NOT_RUN. Existing priorities, holds and approval requirements remain in force.

P2 future work outside V12. Extend the fixed observation-map experiment with a finite family of bandlimited signals. For M≥1 compare zero with sin(ωt/M)^M for ω>0. Both have identical derivatives of orders 0 through M−1 at zero, yet differ at t=Mπ/(2ω). These periodic controls are bounded and outside the finite-energy class.

Acceptance: Verify bandwidth by expanding the finite exponential sum. Freeze a common horizon for each pair and a precision budget. Require an ambiguous verdict on the shared local measurements and separation with the declared remote probe. For a finite-energy variant reserve part of the bandwidth for a sinc envelope and check the probe remains nonzero. Preserve the frozen submission. No physical substrate claim.
