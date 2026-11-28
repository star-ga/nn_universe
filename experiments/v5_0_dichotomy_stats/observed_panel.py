"""Observation-level replay of the historical V5 selection. Never impute rows."""
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "v4_0_uniqueness/v4_learning_baselines_results.json",
    "v4_0_uniqueness/v4_0_uniqueness_results.json",
    "v4_0_uniqueness/v4_0_trained_vs_untrained.json",
    "v5_0_lattice_qcd/v5_0_lattice_u1_results.json",
    "v7_0_lattice_su2/v7_0_lattice_su2_results.json",
)


def panel():
    rows, sources = [], {}
    for suffix in FILES:
        path = "experiments/" + suffix
        raw = (ROOT / path).read_bytes()
        data = json.loads(raw)
        sources[path] = hashlib.sha256(raw).hexdigest()

        def add(family, group, seed, pointer, ratio, **extra):
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f"unclassified historical ratio at {path}#{pointer}")
            rows.append(dict(family=family, group=group, seed=seed, source=path,
                             pointer=pointer, stored_ratio=ratio, **extra))

        if "baselines" in data:
            for name, info in data["baselines"].items():
                if name == "neural_network":  # V5 uses the paired width sweep instead
                    continue
                for j, row in enumerate(info["per_seed"]):
                    status = "tier_means_unavailable"
                    if "tier3_mean" in row:
                        status = "positive_over_zero" if row["tier3_mean"] == 0 and row["tier1_mean"] > 0 else "means_consistent"
                        if row["tier3_mean"] > 0 and not math.isclose(row["tier1_mean"] / row["tier3_mean"], row["tier_ratio"]):
                            status = "stored_ratio_differs_from_means"
                    add(name, "deep" if name == "boolean_circuit" else "control",
                        row["seed"], f"/baselines/{name}/per_seed/{j}/tier_ratio",
                        row["tier_ratio"], protocol_check=status)
        elif "widths" in data["config"]:
            for i, item in enumerate(data["results"]):
                for state in ("trained", "untrained"):
                    for j, (seed, value) in enumerate(zip(data["config"]["seeds"], item[state]["per_seed"], strict=True)):
                        add("mlp", "deep", seed, f"/results/{i}/{state}/per_seed/{j}", value,
                            state=state, width=item["width"], protocol_check="tier_means_unavailable")
        else:
            name = "u1_lattice" if "lattice_u1" in suffix else "su2_lattice"
            for j, item in enumerate(data["results"]):
                add(name, "control", item["seed"], f"/results/{j}/fim_tier1_tier3",
                    item["fim_tier1_tier3"], protocol_check="means_consistent" if math.isclose(item["fim_tier1_mean"]/item["fim_tier3_mean"], item["fim_tier1_tier3"]) else "stored_ratio_differs_from_means")
    return sources, rows


def group_metrics(rows):
    d, c = ([r["stored_ratio"] for r in rows if r["group"] == label] for label in ("deep", "control"))
    u = float(mannwhitneyu(d, c).statistic)
    return dict(deep_n=len(d), control_n=len(c), U=u, auc=u/(len(d)*len(c)),
                deep_min=min(d), control_max=max(c),
                thresholds={str(t):dict(deep_above=sum(x > t for x in d),
                                        control_above=sum(x > t for x in c)) for t in (10,30,100,300,1000)})


def family_analysis(rows):
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    labels = {k: v[0]["group"] for k, v in families.items()}
    scores = {k: float(np.median(np.log([r["stored_ratio"] for r in v]))) for k,v in families.items()}
    deep = [k for k,v in labels.items() if v == "deep"]
    def statistic(selected):
        return sum((scores[d] > scores[c]) + .5*(scores[d] == scores[c])
                   for d in selected for c in scores if c not in selected)
    stats = [statistic(sel) for sel in itertools.combinations(scores, len(deep))]
    # Resample entire seed blocks within each fixed family. For MLP a block
    # includes BOTH training states and ALL widths. Equal weight per family.
    rng = np.random.default_rng(4300)
    grouped = defaultdict(list)
    for k, obs in sorted(families.items()):
        seed_ids = sorted({r["seed"] for r in obs})
        block_rates = [np.mean([r["stored_ratio"] > 100 for r in obs if r["seed"] == s]) for s in seed_ids]
        rates = rng.choice(block_rates, (10000,len(seed_ids))).mean(axis=1)
        grouped[labels[k]].append(rates if labels[k] == "deep" else 1-rates)
    balanced = (np.mean(grouped["deep"],axis=0)+np.mean(grouped["control"],axis=0))/2
    # Each fold learns a cutoff using exclusively the other architecture families.
    folds = {}
    for k, obs in families.items():
        train = [r for r in rows if r["family"] != k]
        lo = max(r["stored_ratio"] for r in train if r["group"] == "control")
        hi = min(r["stored_ratio"] for r in train if r["group"] == "deep")
        if lo >= hi:
            raise ValueError("training panel has no perfect separating interval")
        cutoff = math.sqrt(lo*hi)
        folds[k] = dict(cutoff=cutoff,n=len(obs),correct=sum((r["stored_ratio"]>cutoff)==(labels[k]=="deep") for r in obs))
    return dict(family_median_logs=scores,deep_families=deep,
                family_permutation_assignments=len(stats),family_U=statistic(deep),
                conditional_one_sided_tail=sum(x>=statistic(deep) for x in stats)/len(stats),
                conditional_assumption="Family labels exchangeable; selected systems are not a random sample.",
                balanced_accuracy_seed_block_percentile_95=np.quantile(balanced,[.025,.975]).tolist(),
                interval_scope="Fixed families, independent seed blocks within family; excludes between-family uncertainty.",
                leave_one_family_out=folds, prospective=False)


def save(filename, content):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name(filename))
    path = parser.parse_args().out
    with path.open("x") as f:
        json.dump(content, f, indent=2, allow_nan=False)
        f.write("\n")
