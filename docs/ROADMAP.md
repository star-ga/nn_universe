# nn_universe — Master Roadmap

## Active research program — 2026-11-28

Research is ongoing; the manuscript is a draft and has not been submitted to arXiv. The historical NeurIPS packaging and camera-ready language below records earlier planning, not confirmation of submission or acceptance. Venue status and unpublished artifacts are reconciled before any release.

The active scientific plan is [Formal computational cosmology research program](UNIVERSE_RESEARCH_MASTER_PLAN_2026-11-28.md). It defines the P0 mathematical correction gates and WP0–WP8 through formal computational models, causal geometry, quantum mechanics, gravity, matter, observational discrimination and publication. The [null-cone information geometry research proposal](null_cone_information_geometry_2026-11-28.md) is a separate ongoing research lane. Correct the mathematical foundations before treating the existing scaling claim as theorem support for physics. Preserve locked preregistrations and historic results; new experiments require separate protocols. No submission, paid compute or public proof claim is authorized by these notes.

Execution protocol and compute gates: [CLI_RESEARCH_EXECUTION_SPEC.md](CLI_RESEARCH_EXECUTION_SPEC.md). The CPU mathematical controls come first; legacy V12 orchestration is blocked pending qualification.

## Historical roadmap (retained for provenance)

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
| Anonymity | Anonymous author block | applied in the current tree |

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

## Spectral universality and computational quantum chaos — proposed WP2/WP4 lane (2026-11-28)

After WP0 correction gates, compare Poisson, picket-fence, GOE/GUE, symmetry-resolved integrable and chaotic Hamiltonians, reversible circuits, causal DAG full-trajectory and boundary Fisher operators. Specify observation law, reference metric, symmetry sector, degeneracies, unfolding, finite-size corrections and independent realizations. Measure adjacent-gap ratios, pair correlation, number variance and spectral form factor with uncertainty and held-out sizes. Standard attention is not eigendecomposition; causal square attention is triangular. Non-Hermitian operators, singular values and PSD covariance spectra require distinct benchmarks. Correct historical V4 independent symmetric-entry sensitivity: derivative of a simple eigenvalue is 2P_ij off diagonal and P_ii on diagonal (P is eigenprojector); top-k sum needs a spectral gap at the cutoff. V12 eigenvector amplitudes are a different observable. Test exact small matrices, wrong symmetry and unfolding controls, and matched non-neural systems. No gravity, holography, RH or simulation conclusion from spectral similarity. CPU first; preregister separately from locked V12 and qualify before paid compute. Reference data: the Odlyzko zeta-zero tables (benchmark). Based on recent research (verify claims, revision and artifact rights before reproduction). Status: proposed, not started.

## Blind structure discovery and model inference — research backlog (2026-11-30)

Extend WP2/WP3/WP7 and the existing boundary-information research, not the locked V12 protocol. Study a controlled inverse problem: recover restricted hidden computational laws from accessible observations. Start with public mathematical toy generators (binary stochastic DAGs, cellular automata, reversible networks, then explicitly specified quantum circuits), with independently generated held-out rules, observation maps, noise and intervention budgets. Arecibo bit-grid reconstruction is a calibration example, not evidence of emergent spacetime. Compare exact small-system enumeration, normalized correlation, symbolic search and minimum description length with explicit model/residual codes. Require matched non-neural controls, unknown dimensions and topology, ambiguity/abstention, out-of-distribution prediction and interventions where defined. Prove identifiability only within specified model classes and equivalence relations; include distinct generators with identical observation laws and account for finite-sample uncertainty. No recovery of a unique substrate or external simulator from observational equivalence; no physical claim from synthetic success. CPU-first; preregister separately and resolve WP0 corrections before physical interpretation. Retain negative results and link independently validated conclusions to the evolving draft only after review. No publication or paid compute is authorized. Status: proposed, not started.

**Finite reference case for blind structure discovery (2026-12-20, proposed, NOT_RUN).** For the existing Stage 3 finite-model comparison, enumerate all four rules on bits (x,h) with x' either x or x XOR h and h' either h or 0. Reveal only x. Reset to (0,0) before each trial. Without intervention all four predict the same trace. With a single permitted flip of h before the first update, the observations at times 0,1,2 are 000 for both x'=x rules, 010 for XOR with retained h, and 011 for XOR with cleared h. Require the observer to return the full compatible class, including both indistinguishable rules for 000. Check all 16 rule/state transitions via an independent truth table before freezing the fixture. These are analytic expectations for the specified observation protocol. Keep the existing prerequisites and all frozen experiments unchanged.
