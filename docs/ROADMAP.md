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
| Tier statistics on a deterministic MIND sort (`std/sort`): one sort per FIM array, selection for top-1% mass and T1/T3, the same bits on every CPU, GPU, TPU and NPU host — see [docs/deterministic_sort_tier_stats_2026-11-29.md](deterministic_sort_tier_stats_2026-11-29.md) | Waits on MIND `std/sort` (float keys, 64-bit lengths, selection). Cross-check only, after the V12 verdicts; the V12 scripts stay locked | Unscheduled |
| 4D + Lorentz-signature spacetime emergence | Parent framework, open theoretical question | Indefinite |
| Real α-drift on UVES + HIRES + SDSS DR18 | Already in `docs/preregistration_v2.md` §2.C | Separate cosmology paper |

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

## Hadwiger 3D geometric proof reconstruction (2026-11-30)

Status: planned, not started. Based on recent research (verify claims, revision and artifact rights before reproduction). Exploratory mathematical-method transfer only: investigate affine normalization and convex support-function representations for already defined information-geometric objects. Establish convexity and dimension first; compare normalized versus original metrics, invariance, extremal configurations and controlled limits. Use synthetic convex/nonconvex controls and reject unjustified geometry or spacetime claims. No Hadwiger implication for emergent physics, gravity or simulation. Preserve existing scientific priorities and falsifiability gates.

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

## Invariant subspace operator-construction research (2026-12-02)

Status: BACKLOG / NOT_RUN — actionable queued work within existing scientific priorities. Based on recent research. Pin exact revision, scope, attribution and rights; independently audit reported results before use. Investigate only generic mathematical transfer of nested finite-dimensional spaces, isometric embeddings, cyclicity, controlled perturbations and strong versus norm operator convergence to already defined mathematical models. Establish uniform bounds, dense union and topology; test finite approximants with misleading limiting behavior, nonnormal operators and unsupported spectral claims. A counterexample to the invariant subspace problem supplies no physical law, emergent spacetime, quantum dynamics or evidence for simulation. Require separately justified model relevance and falsifiable predictions before any physical interpretation. Preserve existing priorities and avoid new infrastructure.


## Relational time and emergent metric signature research (2026-12-05)

Status: Proposed; implementation and validation pending. Existing technical and release requirements remain in force. Default off.

Owned work: Primary scientific intake: independent reproduction of coarse-grained entropy clocks and conditional quantum clocks, and piecewise-flat metric signature sampling. Define substrate without hidden time, Lorentzian labels, preferred slicing or target dimension; audit update/training iteration and external sampling labels. Ordinary Fisher information is positive semidefinite; a Lorentzian metric requires an independently justified indefinite construction, not a sign flip. Reuse current information-geometry/null-cone research. Reproduce exact source ensemble before sweeping priors, cutoff, dimensions, topology, degeneracy and mesh size; compare 3+1, 2+2, Euclidean and null outcomes; add justified Regge dynamics and measures, no interpreting complex weights as probabilities. Derive causal partial order, light cones, emergent speed, continuum limit, locality and effective Lorentz symmetry with error bounds. Compare causal-set, tensor-network/random-graph and imposed-geometry baselines; freeze falsifiers, held-out dimension/signature and clock regimes, distinguish conditional fit from emergence. Test multiple internal clocks, entropy estimator dependence, reversibility, clock failure and recurrence; physical time disappearance or simulation hypothesis not established. Define differentiating observable before candidate search. Reconcile active research branch without overwriting it; no scientific status change. This entry is the research plan of the Stage 3 row "4D + Lorentz-signature spacetime emergence"; the submission text stays frozen. One gate before this work: the full source texts, the data bytes, the license and the hashes are recorded. The replication campaign is defined in this repository: frozen source, data, estimator, independent references, units, uncertainty and acceptance before any search; all refusals and negative outcomes are retained.

Acceptance: the source ensemble is reproduced within a preregistered uncertainty before any sweep; held-out dimension, signature and clock regimes; matched baselines. Exact canonical outputs have the same SHA-256 on CPU, GPU, TPU and NPU; a substrate with no run record is UNVERIFIED; stochastic results are qualified apart.

## Accelerator execution qualification (2026-12-06)

Status: BACKLOG / NOT_RUN. Qualify heterogeneous neural computation using fixed topology, inputs, seeds and numerical contracts; compare device placement against independent CPU oracle, measure transfer overhead and preserve explicit unsupported status.

Acceptance: merge overlap with existing contracts; independent reference, negative controls, distinct offline/emulated/physical results, pinned configuration and reproducible output. Fail closed on unsupported capabilities or unsafe conditions. Pure MIND where supported, explicit platform/compiler blockers. No implementation, hardware access, spend or deployment authorized by this entry.

## CCTG — Computational Complexity and Tensor Geometry (research review, 2026-12-08)

- [ ] Investigate tensor-network contraction and geometry for simulation workloads, comparing exact versus approximate compression and preserving preregistered falsification criteria; no physical inference from arithmetic exponents.
- [ ] Review the constructive 9/4 upper bound, the claimed matching lower bound, the polynomial-packing construction and the tensor spectrum geometry (recent research). Pin sources and separate checked lemmas from claims.
- [ ] Gate adoption on exact-domain correctness, arithmetic model/field assumptions, numerical stability where applicable, measured resource costs and reproducible evidence. The claimed bound concerns formal exact dense square arithmetic circuits, not measured hardware time or all workloads. No production change or universal speedup is implied; retain baseline and reject regressions.

## Equivariant and hierarchical relational architectures (2026-12-08)

Status: Proposed research for later review; implementation and validation pending. Default off; existing acceptance gates and roadmap priorities remain unchanged.

Study G-equivariant layers for justified domain symmetries, generator-tied weights, sparse representation actions, invariant readouts and hierarchical hypergraph message passing. Compare matched parameter/compute/data budgets, equivariance error, generalization, stability and ablations against ordinary graph/transformer layers; start with small groups. No assumption that sporadic group structure is a neural architecture.

Acceptance: bounded fixtures, independently checked correctness, deterministic canonical outputs on each actually tested supported backend, matched baselines and reported negative results; no performance or novelty claim without evidence. Review existing implementation and dependencies before assigning work.
