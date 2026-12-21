"""V12 report helper: runs the LOCKED aggregate + decision scripts unchanged, then reads each preregistration_v3
item against its own text (docs/preregistration_v3.md) where the locked code differs from that text.

    python3 experiments/v12_cluster_followup/report_v12.py

Writes v12_aggregate.json, v12_decision_verdict.json (locked scripts) and v12_prereg_eval.json (this file) next to
results/. No decision rule is changed; every difference between code and text is reported, not resolved.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
ITEM1 = ["mlp_trained_w200", "cnn_trained_w200", "vit_trained_w200", "mlp_untrained_w200", "boolean_circuit",
         "linear_regression", "logistic_regression", "kernel_ridge", "gaussian_process", "u1_lattice_L8",
         "su2_lattice_L3", "ising_chain_N256", "harmonic_chain_N256", "cellular_automaton_R110", "random_matrix_GOE"]
ITEM2 = ["pythia14b_pile_loss", "pythia28b_pile_loss", "pythia69b_pile_loss", "olmoe_1b7b_pile_loss",
         "mamba_790m_pile_loss"]
ITEM3 = ["resnet50_imagenet1k", "vit_l_16", "gpt2_large", "mamba_790m_hf"]
BOOT_B, BOOT_SEED = 10_000, 0


def runs() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in sorted(RES.glob("*_item[0-9].json")):
        d = json.loads(f.read_text())
        if "substrate" in d:
            out.setdefault(d["substrate"], []).append(d)
    return out


def boot_ci(x: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOT_SEED)
    means = rng.choice(x, size=(BOOT_B, x.size), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def item1(r):
    have = [s for s in ITEM1 if s in r]
    return {"panel_substrates_with_result": have, "panel_substrates_missing": [s for s in ITEM1 if s not in r],
            "text_verdict": "NOT_RUN" if len(have) < len(ITEM1) else "SEE_TABLE",
            "note": "locked check_item_1 scores every substrate in the aggregate, not only this panel"}


def item2(r):
    rows, fails = [], []
    for s in ITEM2:
        for d in r.get(s, []):
            rows.append({k: d.get(k) for k in ("substrate", "seed", "t1_t3", "log10_t1_t3", "gini", "effective_rank_n",
                                               "top_1pct_mass", "probe_distribution", "quantization", "n_params")})
            if not (d.get("t1_t3") is not None and np.isfinite(d["t1_t3"]) and d["t1_t3"] > 100):
                fails.append((s, d.get("seed"), d.get("t1_t3")))
    missing = [s for s in ITEM2 if s not in r]
    verdict = "FAIL" if fails else ("PASS_ON_MEASURED_SUBSET" if missing else "PASS")
    return {"rows": rows, "models_missing": missing, "falsifier_hits": fails, "text_verdict": verdict if rows else "NOT_RUN"}


def item3(r):
    out, any_cross = {}, False
    for s in ITEM3:
        v = np.array([d["t1_t3"] for d in r.get(s, []) if d.get("t1_t3") is not None and np.isfinite(d["t1_t3"])])
        if v.size == 0:
            out[s] = {"n_seeds": 0}
            continue
        ci = boot_ci(v) if v.size >= 2 else None
        cross = ci is not None and ci[0] < 100 < ci[1]
        any_cross |= cross
        out[s] = {"n_seeds": int(v.size), "seeds": sorted(d["seed"] for d in r[s]), "t1_t3": v.tolist(),
                  "mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else None,
                  "cv": float(v.std(ddof=1) / v.mean()) if v.size > 1 else None,
                  "boot95_mean_ci": ci, "ci_crosses_100": cross,
                  "probe_distribution": sorted({d.get("probe_distribution") for d in r[s]})}
    measured = [s for s in ITEM3 if out[s].get("n_seeds", 0) >= 3]
    verdict = "NOT_RUN" if not measured else ("FAIL" if any_cross else
                                              ("PASS" if len(measured) == len(ITEM3) else "PASS_ON_MEASURED_SUBSET"))
    return {"models": out, "bootstrap": f"percentile, B={BOOT_B}, rng seed {BOOT_SEED}, mean of seed T1/T3",
            "text_verdict": verdict}


def item4():
    files = sorted(RES.glob("probe_convergence_*.json"))
    if not files:
        return {"text_verdict": "NOT_RUN"}
    d = json.loads(files[0].read_text())
    snaps = {int(k): v["t1_t3"] for k, v in d["snapshots"].items()}
    ref = snaps[max(snaps)]
    rel = {n: abs(t - ref) / abs(ref) for n, t in sorted(snaps.items())}
    return {"file": files[0].name, "t1_t3_by_n": snaps, "rel_err_vs_max_n": rel,
            "code_verdict_field": d.get("convergence_verdict"),
            "text_rule": "|T(200)-T(1600)|/T(1600) > 5% falsifies",
            "text_verdict": "PASS" if rel.get(200, 1.0) <= 0.05 else "FAIL"}


def item5(r):
    v = [(d["seed"], d["t1_t3"]) for d in r.get("rff_kernel_ridge_300m", [])]
    if not v:
        return {"text_verdict": "NOT_RUN"}
    t = np.array([x[1] for x in v])
    return {"seed_t1_t3": v, "max": float(t.max()), "prediction_below_6": bool(t.max() < 6),
            "falsifier_above_100": bool(t.max() > 100), "text_verdict": "FAIL" if t.max() > 100 else "PASS"}


def main() -> None:
    agg, ver = HERE / "v12_aggregate.json", HERE / "v12_decision_verdict.json"
    py = sys.executable
    subprocess.run([py, str(ROOT / "experiments/v12_partition_invariant/aggregate.py"), "--results-dir", str(RES),
                    "--out", str(agg)], check=True)
    subprocess.run([py, str(ROOT / "experiments/v12_partition_invariant/decision_rules.py"), "--aggregate", str(agg),
                    "--probe-convergence-dir", str(RES), "--out", str(ver)], check=True)
    r = runs()
    ev = {"item_1": item1(r), "item_2": item2(r), "item_3": item3(r), "item_4": item4(), "item_5": item5(r),
          "locked_decision_verdict": json.loads(ver.read_text())}
    (HERE / "v12_prereg_eval.json").write_text(json.dumps(ev, indent=1, default=float) + "\n")
    for k in ("item_1", "item_2", "item_3", "item_4", "item_5"):
        print(f"{k}: text {ev[k]['text_verdict']} | locked code "
              f"{[v['verdict'] for kk, v in ev['locked_decision_verdict']['items'].items() if kk.startswith(k)][0]}")
    print("locked overall:", ev["locked_decision_verdict"]["overall_verdict"])


if __name__ == "__main__":
    main()
