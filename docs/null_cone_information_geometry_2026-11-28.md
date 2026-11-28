# Null-cone quantum gravity and causal information geometry — ongoing research proposal

Date: 2026-11-28. Status: proposed, no experiments run, no theory claim. A separate research lane within the ongoing nn_universe investigation. Clarification (2026-11-28): the FIM manuscript is a draft, not submitted to arXiv; research is unfinished. Results from this lane may inform the evolving draft after independent validation.

## External sources
- Based on recent research: a null-cone quantization proposal and a published counterargument to inspect, not an established refutation.

Pin versions, exact equations, assumptions and licenses before implementing. The proposal concerns null-cone observables, composition and gravitational dynamics. The connection to Fisher tiers is our proposed experiment, not a result of either source.

## Existing work and scope
Reuse V6 depth sweeps, V8 tensor-network experiments, V5/V7 lattice-gauge controls, and V12 partition-invariant metrics. The empirical FIM hierarchy is panel-bounded; the sqrt(depth) law has narrower architectural scope. Neither establishes emergent gravity or Lorentzian geometry.

## Research sequence
1. Audit both sources and identify exact finite mathematical objects, composition laws, states, inner products, gauge constraints, and UV/continuum obligations. Record which are actually implementable; a causal graph alone is not a quantization of gravity.
2. Build a small causal-diamond DAG toy model with fixed boundary data and independently tunable depth, width and connectivity. Use existing tensor-network infrastructure; compare layered chains, trees, rewired DAGs and spatially parallel controls with matched parameter counts, initialization, output dimension and probe budget. Freeze random seeds and experiment definitions before runs.
3. Specify a normalized parameterized likelihood and compute classical Fisher F_ij = E[(partial_i log p)(partial_j log p)]. For actual quantum states use a separately defined quantum Fisher metric (SLD convention), documenting pure/mixed state, measurement and normalization. Never equate the two without proof. Distinguish empirical gradient outer products from the true Fisher. Check derivatives against exact small cases; record zero eigenvalues and gauge redundancy rather than hiding them with regularization.
4. Pre-register factorial depth/width/boundary sweeps and candidate laws before running: log tier ratio versus sqrt(depth), log depth, depth and null constant; evaluate held-out sizes and seeds. Record Gini, normalized effective rank, top-1-percent mass, full-spectrum small cases and uncertainty; diagonal metrics depend on parameterization, so use matched coordinates and reparameterization controls. Compare boundary area proxies against node count and causal depth; distinguish graph proxies from physical area.
5. Test finite refinement and convergence with explicit regulator and dimension; vary cutoff and clock definition. Check normalization, positivity, composition consistency and gauge invariance where applicable. Do not claim UV finiteness from finite simulations.
6. Only if evidence supports a distinct effect, investigate reconstruction of causal order, dimension and Lorentzian signature. A light-cone-shaped graph with imposed geometry does not demonstrate emergence. Entropy-area scaling and Einstein dynamics require independent derivations, not fitted correlations.

## Falsification and acceptance
- If matched noncausal controls reproduce the effect or depth alone explains it, report no causal-specific signal.
- If hierarchy disappears under legitimate coordinate changes, narrow to coordinate-dependent statement.
- If sqrt(depth) fails on held-out families, report failure, not post-hoc fit.
- If normalization, derivative, positivity, composition or refinement checks fail, stop the physical interpretation.
- Preserve raw arrays, seeds, configuration, exact source revisions, environment, resource receipts and failed runs. Separate toy numerical results from mathematical proofs and physical predictions.
- CPU pilot first; no paid compute without approval. Do not alter locked V12 predictions retroactively. The evolving paper draft may incorporate independently validated findings, with scope and limitations explicitly stated. Existing anonymity and publication governance remain in force unless separately clarified by the owner; architecture review and publication clearance are required.

Deliverable after review: a separate preregistration and small reproducible pilot, not a new gravity claim.
