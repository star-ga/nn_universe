# V12 results — cluster follow-up (Stage 1, item H)

**Run:** 20–21 Dec 2026 (UTC 05:50–10:04Z on 21 Dec). **Preregistration:** `docs/preregistration_v3.md`, locked before the first GPU job in commit `14ecc04` (`docs/v12_preregistration_lock.sha256`; SHA-256 of the preregistration file `532bf32c924fb377444ccdd58996ac7a29995d3713ee4f6a2d6d2a07f4ecb1d5`). **No prediction, falsifier or decision rule was changed.** Where the locked decision code and the preregistration text give different answers, both are reported below and neither is resolved.

**Raw data:** `experiments/v12_cluster_followup/results/` (one JSON per run, plus an order-statistic sketch `*_raw_fim_sketch.npz` of every raw FIM array with the SHA-256 of the raw array), run logs kept with the private run record. The locked pipeline output is `v12_aggregate.json` and `v12_decision_verdict.json`; `v12_prereg_eval.json` reads each item against its own text (`report_v12.py`).

## Hardware, software, cost

| | |
|---|---|
| GPU host | 1× NVIDIA H100 80GB HBM3 (driver 595.112.07), container limits 251 GB RAM, 22.1 vCPU (cgroup) |
| Why not H200 | Two H200 SECURE pods never started their container within 15 min (runtime null); no H200 or H100 COMMUNITY host with ≥ 240 GB RAM was free. The preregistered alternative "H100 80GB" was used. |
| Software | Python 3.12.3, torch 2.8.0+cu128 (CUDA 12.8, cuDNN 9.10.2), torchvision 0.23.0, transformers 5.3.0, numpy 2.1.2 |
| Precision | Models in fp16 as scripted; gradient squares in fp32 (fix `ace4f71`, below) |
| Item-1 host | CPU-only workstation (Intel i7-5930K), numpy, one thread |

## Fixes and deviations made before the lock (commit `ace4f71`)

The pre-compute audit found defects that made the scripts crash or produce invalid numbers. They were fixed **before** the lock, with no change to any prediction or rule:

1. Items 2, 3, 4 squared fp16 gradients in fp16. A square below 6e-8 underflows; the recorded bottom-50 % mean of g² is 1.2e-7 (Pythia-1.4B, V9.8) and 3.8e-8 (GPT-2-large, V9.6b), so the bottom tier would have been quantised away. Now `p.grad.float() ** 2`, as in the V11 scripts.
2. Items 2, 4: the flat accumulator offset skipped parameters without a gradient (an unrouted MoE expert), shifting every later parameter. Fixed.
3. Item 3: a relative import crashed after the FIM was computed and before the JSON was written. Fixed.
4. Item 3: `IMAGENET1K_SWAG_E2E_V1` asserts 512 px input and crashed on the 224 px probes. Replaced by `IMAGENET1K_SWAG_LINEAR_V1`, the V9.7 checkpoint the script says it re-evaluates.

Deviations during the run (all recorded in the run logs):

- **Item-2 probe source.** The dataset `monology/pile-uncopyrighted` no longer has a `validation` split (only `train`), so the script's first path fails. The script's own second path was used: `PILE_VAL_CACHE` = the repository's `val.jsonl.zst` (179,996 documents, decompressed unchanged). Every item-2 JSON records `probe_distribution = pile_val_local_cache` and `loss_type = next_token_cross_entropy`.
- **Item-3 vision probes.** No ImageNet validation set was available on the pod; the script's documented fallback was used (`probe_distribution = gaussian_fallback`).
- **Item 4** was run directly with `experiments/v12_probe_convergence_large.py` (the preregistered script). The driver `scripts/run_v12_cluster.sh` maps item 4 to `experiments/v6_0_mechanism/probe_convergence.py`, which takes no V12 arguments.
- **OLMoE.** The manifest names the INT4 variant for a 12 GB card; on the 80 GB card the fp16 entry of the same registry (`olmoe_1b7b_pile_loss`) was planned.
- **Raw arrays.** All raw arrays were written on the pod (about 70 GB). They could not be copied back (too large to keep); each one is kept as a sketch: SHA-256 of the raw file, n, counts of zero / negative / non-finite entries, fp64 sum and sum of squares, 65,537 exact order statistics, top-0.1 % sum. The GOE raw array is in the results folder.
- **Mamba-790M, item 2, seed 1** failed once with CUDA OOM (07:10Z, while the item-5 jobs still held memory) and was re-run unchanged at 08:05Z; both attempts are in the run log.

## Verdicts

Hosts: items 2–5 on the H100 pod above; item 1 on a CPU-only workstation. "Seeds" are probe-randomisation seeds. Intervals for item 3 are percentile bootstrap 95 % intervals of the mean over seeds (B = 10,000, RNG seed 0). All T1/T3 values are top-1 % mean / bottom-50 % mean of the FIM diagonal.

### Item 1 — partition-invariant table across the 13-substrate panel: **NOT RUN**

The locked script `experiments/v12_partition_invariant/run.py` imports 13 functions that do not exist in this repository. Run on a CPU-only workstation for every manifest substrate (seed 0), 14 of 15 substrates stop at import. Only `random_matrix_GOE` runs: T1/T3 = 55.9, Gini = 0.631, r_eff/n = 0.336, top-1 % mass = 0.086 (CPU, seed 0, single run). GOE satisfies neither the "deep" nor the "rest" triple of the preregistration.

**Locked decision code: PASS — not valid for item 1.** `check_item_1` scores every substrate in the aggregate, not the 13-substrate panel. Its PASS comes from the item-2, 3 and 5 substrates (8 of 9 substrates consistent). The panel itself was not measured, so the preregistered item-1 test did not take place. This is a defect of the decision code, reported here and not changed.

### Item 2 — FIM diagonal under next-token cross-entropy on Pile validation text: **PASS ON MEASURED SUBSET** (locked code: PASS)

Falsifier: any LM below T1/T3 = 100. Every measured seed is far above 100 (minimum 585). The secondary prediction (0.3–1.0 dex below the earlier Gaussian-probe value) holds for all three models; the earlier values come from other scripts (V9.8, V9.10, V11), so the difference is indicative.

| Model | Seeds | T1/T3 per seed | log10 mean | earlier Gaussian-probe log10 | difference (dex) | Gini | r_eff/n | top-1 % |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | 0, 1, 2 | 637, 585, 617 | 2.79 | 3.63 | 0.84 | 0.827 | 2.66e-04 | 0.640 |
| Pythia-2.8B | 0, 1, 2 | 681, 638, 685 | 2.82 | 3.30 | 0.48 | 0.839 | 1.41e-04 | 0.680 |
| Mamba-790M | 0, 1, 2 | 8.57e+03, 9.04e+03, 9.43e+03 | 3.95 | 4.91 | 0.96 | 0.983 | 5.62e-07 | 0.960 |

**Not measured:** Pythia-6.9B and OLMoE-1B-7B. Their statistics phase needs about 32 bytes per parameter of host RAM (about 220 GB) and did not fit beside the other jobs on the 251 GB host; one Pythia-6.9B seed was started late and stopped before any result, because it could not finish inside the cost cap. The item-2 falsifier is therefore tested on 3 of the 5 preregistered models only.

### Item 3 — 5 probe seeds at production scale: **PASS** (locked code: PASS)

Falsifier: a 5-seed interval that crosses T1/T3 = 100. No interval crosses 100.

| Model | Seeds | mean T1/T3 | bootstrap 95 % interval | CV | probes |
|---|---|---|---|---|---|
| ResNet-50 | 5 | 2.91e+07 | [2.76e+07, 3.06e+07] | 6.44 % | gaussian_fallback |
| ViT-L/16 (SWAG linear) | 5 | 1.53e+03 | [1.47e+03, 1.61e+03] | 5.91 % | gaussian_fallback |
| GPT-2-large | 5 | 759 | [758, 760] | 0.14 % | gaussian_text |
| Mamba-790M | 5 | 2.01e+06 | [2.01e+06, 2.01e+06] | 0.04 % | gaussian_text |

The secondary prediction "CV ≤ 5 % at billion-parameter scale" holds for GPT-2-large and Mamba-790M; ResNet-50 (6.4 %) and ViT-L/16 (5.9 %) are above 5 % but are not billion-parameter models. Caveats: the vision probes are Gaussian (no ImageNet images on the host); under them 31 % of the ResNet-50 FIM entries are exactly zero, which drives its very large T1/T3. Mamba-790M (fp16, Gaussian text, 64 tokens) has Gini 1.000 and top-1 % mass 0.999. The locked code tests the seed range (min < 100 < max), not a bootstrap interval; both give the same answer here.

### Item 4 — probe convergence on Pythia-2.8B: **FAIL** per the preregistration text (locked code: PASS, script field `STABLE_BY_400`)

Rule (preregistration_v3): |T1/T3(200) − T1/T3(1600)| / T1/T3(1600) > 5 % falsifies. Gaussian-text probes, 64 tokens, seed 42, one run.

| n | 50 | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|---|
| T1/T3 | 2.05e+03 | 1.94e+03 | 1.8e+03 | 1.68e+03 | 1.56e+03 | 1.67e+03 |
| rel. diff. to n=1600 | 23.2 % | 16.2 % | 8.1 % | 0.7 % | 6.6 % | 0.0 % |

Note: `decision_rules.py` also accepts "stable by n = 400" (the rule in `docs/cluster_roadmap_v12.md`), while the locked preregistration text uses n = 200. Both readings are shown; the preregistration text governs.

### Item 5 — 300M-parameter random-feature ridge control: **PASS** (locked code: PASS)

T1/T3 = 1.1802 (maximum over seeds 0–4; all five agree to 4 digits). Prediction T1/T3 < 6: met. Falsifier T1/T3 > 100: not met. Every FIM entry lies between 0.36 and 0.64 (sketch order statistics), Gini 0.028, r_eff/n 0.998, top-1 % mass 0.011.

## Overall

Locked pipeline (`decision_rules.py`, unchanged): **PASS_ALL** (5 pass, 0 fail, 0 not run).

Against the preregistration text: item 1 NOT RUN; item 2 PASS ON MEASURED SUBSET; item 3 PASS; item 4 FAIL; item 5 PASS. Item 4 meets its preregistered falsifier: at n = 200, T1/T3 differs from the n = 1600 value by more than 5 %; T1/T3(200) = 1803 against T1/T3(1600) = 1667 (8.1 %); the sequence is not monotone (1557 at n = 800, 6.6 % off), so 200 probes are not converged within 5 % at 2.8B parameters for this probe set (one run, seed 42). The locked code reports PASS for item 4 because it also accepts "stable by n = 400"; the preregistration text governs, so the locked PASS_ALL overstates the result. No other measured item met its falsifier. The locked PASS for item 1 is not evidence (see item 1). The preregistered overall rule needs all five items; it cannot give PASS_ALL while item 1 and the two large item-2 models are not measured.

## What these results do not show

- Item 1 is open: the partition-invariant panel was not measured.
- Item 2 does not cover Pythia-6.9B or OLMoE-1B-7B (see the item-2 section).
- Item 3 is probe-seed variation of fixed checkpoints, not training-seed variation; the vision probes are Gaussian, not ImageNet images.
- No result here concerns cosmology, spacetime or any physical interpretation; these are measurements of FIM-diagonal statistics of the listed models under the stated probes.
