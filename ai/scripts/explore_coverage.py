"""Audit source/split coverage and exercise the existing BACE-1 RF baseline.

Run from ai/: python scripts/explore_coverage.py
Source nearest-neighbor summaries sample up to 1,000 query molecules (seed 42),
using ALL reference molecules. Holdout-to-BACE-training similarity is exhaustive.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.ensemble import RandomForestRegressor

from baseline.baseline_bioactivity import MAX_FEATURES_OPTIONS, N_BITS, N_ESTIMATORS, RANDOM_STATE, score_model
from evaluation import evaluation_metrics
from featurize.graph import ATOM_TYPES
from pipeline.combined_loader import TOX_TASKS, overlap_counts
from pipeline.split import murcko_scaffold, scaffold_split

AI = Path(__file__).resolve().parents[1]
NAMES = ["bace1", "egfr", "tox21", "clintox", "bace_reference"]


def metric_row(truth, predictions):
    active = truth >= 6
    reg = evaluation_metrics(truth, predictions, task_type="regression") if len(truth) >= 2 else {"rmse": float(np.sqrt(np.mean((truth - predictions) ** 2))), "r2": float("nan")}
    auc = evaluation_metrics(active.astype(int), predictions, task_type="classification")["roc_auc"]
    return {"n": len(truth), "positive_n": int(active.sum()), "negative_n": int((~active).sum()),
            "rmse": reg["rmse"], "r2": reg["r2"], "roc_auc": auc}


def nearest(smiles, references, fingerprints):
    reference_fps = [fingerprints[s] for s in references]
    reference_index = {s: i for i, s in enumerate(references)}
    rows = []
    for s in smiles:
        values = np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprints[s], reference_fps))
        same = reference_index.get(s)
        including = values.max()
        if same is not None:
            values[same] = -1
        index = int(values.argmax())
        rows.append({"smiles": s, "exact_smiles_in_reference": same is not None,
                     "nearest_including_identical": including,
                     "nearest_excluding_identical": values[index], "nearest_other_smiles": references[index]})
    return pd.DataFrame(rows)


def audit_charge_conventions(sources, mols, split, output_dir):
    """Diagnostic copies only: do not replace training identity or labels."""
    uncharger = rdMolStandardize.Uncharger()
    neutral_mols = {s: uncharger.uncharge(m) for s, m in mols.items()}
    neutral_keys = {s: Chem.MolToSmiles(m) for s, m in neutral_mols.items()}
    counts, overlaps = [], []
    keys = {}
    for name, frame in sources.items():
        keys[name] = {neutral_keys[s] for s in frame.smiles}
        counts.append({"dataset": name, "model_molecules": len(frame),
                       "charged_model_molecules": sum(Chem.GetFormalCharge(mols[s]) != 0 for s in frame.smiles),
                       "changed_by_diagnostic_uncharger": sum(neutral_keys[s] != s for s in frame.smiles),
                       "charged_after_diagnostic": sum(Chem.GetFormalCharge(neutral_mols[s]) != 0 for s in frame.smiles),
                       "unique_diagnostic_neutral_keys": len(keys[name])})
    for left, right in combinations(NAMES, 2):
        overlaps.append({"left": left, "right": right,
                         "shared_current_model_smiles": len(set(sources[left].smiles) & set(sources[right].smiles)),
                         "shared_diagnostic_neutral_keys": len(keys[left] & keys[right])})
    diagnostic = split[["smiles", "split"]].copy()
    diagnostic["diagnostic_neutral_key"] = diagnostic.smiles.map(neutral_keys)
    cross = diagnostic.groupby("diagnostic_neutral_key").split.nunique()
    cross_keys = set(cross[cross > 1].index)
    diagnostic.loc[diagnostic.diagnostic_neutral_key.isin(cross_keys)].to_csv(
        output_dir / "neutralized_split_collisions.csv", index=False)
    pd.DataFrame(counts).to_csv(output_dir / "charge_convention_diagnostic.csv", index=False)
    pd.DataFrame(overlaps).to_csv(output_dir / "neutralized_overlap_diagnostic.csv", index=False)
    return {"cross_split_diagnostic_neutral_groups": len(cross_keys),
            "cross_split_model_molecules": int(diagnostic.diagnostic_neutral_key.isin(cross_keys).sum())}


def run(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = {name: pd.read_csv(data_dir / f"clean_{name}.csv") for name in NAMES}
    combined = pd.read_csv(data_dir / "combined.csv")
    split = scaffold_split(combined)
    split.to_csv(output_dir / "combined_splits.csv", index=False)
    if split.smiles.duplicated().any():
        raise RuntimeError("Compound identity appears twice")
    nonempty = split.loc[split.scaffold.ne("")]
    if nonempty.groupby("scaffold").split.nunique().gt(1).any():
        raise RuntimeError("Nonempty scaffold crosses splits")
    overlap_counts(combined).to_csv(output_dir / "training_source_overlap.csv")
    exact_rows, scaffold_rows = [], []
    scaffold_sets = {name: {murcko_scaffold(s) for s in df.smiles} - {""} for name, df in sources.items()}
    for left, right in combinations(NAMES, 2):
        common = set(sources[left].smiles) & set(sources[right].smiles)
        exact_rows.append({"left": left, "right": right, "left_n": len(sources[left]), "right_n": len(sources[right]),
                           "shared_model_smiles": len(common), "fraction_left": len(common) / len(sources[left]),
                           "fraction_right": len(common) / len(sources[right])})
        shared = scaffold_sets[left] & scaffold_sets[right]
        scaffold_rows.append({"left": left, "right": right, "shared_nonempty_scaffolds": len(shared),
                              "left_nonempty_scaffolds": len(scaffold_sets[left]), "right_nonempty_scaffolds": len(scaffold_sets[right])})
    pd.DataFrame(exact_rows).to_csv(output_dir / "source_overlap_with_reference.csv", index=False)
    pd.DataFrame(scaffold_rows).to_csv(output_dir / "source_scaffold_overlap.csv", index=False)

    all_smiles = sorted(set().union(*(set(df.smiles) for df in sources.values())))
    mols = {s: Chem.MolFromSmiles(s) for s in all_smiles}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    # Same parameters as featurize.fingerprint; chirality remains the existing default.
    fingerprints = {s: generator.GetFingerprint(mols[s]) for s in all_smiles}
    charge_audit = audit_charge_conventions(sources, mols, split, output_dir)
    (output_dir / "charge_diagnostic_summary.json").write_text(json.dumps(charge_audit, indent=2) + "\n")
    profiles = {s: {"hac": m.GetNumHeavyAtoms(), "unknown_element": any(a.GetSymbol() not in ATOM_TYPES for a in m.GetAtoms()),
                    **{f"has_{e}": any(a.GetSymbol() == e for a in m.GetAtoms()) for e in ["N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si"]}}
                for s, m in mols.items()}
    split_profiles = pd.DataFrame([profiles[s] for s in split.smiles], index=split.index)
    split = pd.concat([split, split_profiles], axis=1)
    source_coverage, task_coverage = [], []
    for part, frame in split.groupby("split", sort=False):
        for source in NAMES[:-1]:
            sub = frame.loc[frame[f"in_{source}"]]
            source_coverage.append({"split": part, "dataset": source, "n": len(sub),
                                    "hac_median": sub.hac.median(), "hac_p05": sub.hac.quantile(.05),
                                    "hac_p95": sub.hac.quantile(.95), "unknown_element_n": int(sub.unknown_element.sum())})
        for task in ["pIC50_BACE1", "pIC50_EGFR", *TOX_TASKS]:
            sub = frame.loc[frame[task].notna()]
            positive = sub[task].ge(6) if task.startswith("pIC50") else sub[task].eq(1)
            task_coverage.append({"split": part, "task": task, "n_labeled": len(sub),
                                  "positive_n": int(positive.sum()), "negative_n": int((~positive).sum()),
                                  "hac_median": sub.hac.median(), "unknown_element_n": int(sub.unknown_element.sum())})
    pd.DataFrame(source_coverage).to_csv(output_dir / "split_source_coverage.csv", index=False)
    pd.DataFrame(task_coverage).to_csv(output_dir / "split_task_coverage.csv", index=False)

    rng = np.random.default_rng(RANDOM_STATE)
    nn_rows, nn_summaries = [], []
    queries = {name: sorted(rng.choice(df.smiles.to_numpy(), size=min(1000, len(df)), replace=False)) for name, df in sources.items()}
    for left in NAMES:
        for right in NAMES:
            if left == right:
                continue
            nn = nearest(queries[left], sources[right].smiles.tolist(), fingerprints)
            nn.insert(0, "query_source", left)
            nn.insert(1, "reference_source", right)
            nn_rows.append(nn)
            values = nn.nearest_excluding_identical
            nn_summaries.append({"query_source": left, "reference_source": right, "query_n": len(nn),
                                 "query_population_n": len(sources[left]), "reference_n": len(sources[right]),
                                 "sampled_exact_overlap_n": int(nn.exact_smiles_in_reference.sum()),
                                 "excluding_identical_p05": values.quantile(.05), "excluding_identical_median": values.median(),
                                 "excluding_identical_p95": values.quantile(.95), "including_identical_median": nn.nearest_including_identical.median()})
            print(f"Similarity {left} -> {right}: {len(nn)} queries, median {values.median():.3f}", flush=True)
    pd.concat(nn_rows, ignore_index=True).to_csv(output_dir / "source_nearest_neighbors.csv", index=False)
    nn_summary = pd.DataFrame(nn_summaries)
    nn_summary.to_csv(output_dir / "source_similarity_summary.csv", index=False)

    bace = split.loc[split.pIC50_BACE1.notna()].reset_index(drop=True)
    X = np.empty((len(bace), N_BITS), dtype=np.uint8)
    for i, s in enumerate(bace.smiles):
        DataStructs.ConvertToNumpyArray(fingerprints[s], X[i])
    y = bace.pIC50_BACE1.to_numpy(dtype=float)
    active = bace.active_BACE1.to_numpy()
    indices = {part: np.flatnonzero(bace.split.eq(part)) for part in ("train", "val", "test")}
    candidates, best, best_option, best_rmse = [], None, None, float("inf")
    for option in MAX_FEATURES_OPTIONS:
        model = RandomForestRegressor(n_estimators=N_ESTIMATORS, max_features=option, n_jobs=-1, random_state=RANDOM_STATE)
        model.fit(X[indices["train"]], y[indices["train"]])
        metrics = score_model(model, X, y, active, indices["val"])
        candidates.append({"max_features": option, **metrics})
        print(f"RF max_features={option}: validation {metrics}", flush=True)
        if metrics["rmse"] < best_rmse:
            best, best_option, best_rmse = model, option, metrics["rmse"]
    pd.DataFrame(candidates).to_csv(output_dir / "baseline_candidates.csv", index=False)
    baseline_summary = {"split": "production scaffold_split, seed=None", "n_bits": N_BITS, "n_estimators": N_ESTIMATORS,
                        "random_state": RANDOM_STATE, "best_max_features": best_option,
                        "counts": {part: len(idx) for part, idx in indices.items()}, "metrics": {}, "training_mean_reference": {}}
    predictions, grouped_metrics = [], []
    train_smiles = bace.loc[indices["train"], "smiles"].tolist()
    hac_cuts = np.unique(np.quantile(bace.loc[indices["train"], "hac"], [.25, .5, .75]))
    baseline_summary["training_hac_quartile_cuts"] = hac_cuts.tolist()
    for part in ("val", "test"):
        idx = indices[part]
        pred = best.predict(X[idx])
        if not np.isfinite(pred).all():
            raise RuntimeError("Nonfinite model predictions")
        baseline_summary["metrics"][part] = metric_row(y[idx], pred)
        mean = np.full(len(idx), y[indices["train"]].mean())
        baseline_summary["training_mean_reference"][part] = metric_row(y[idx], mean)
        nn = nearest(bace.loc[idx, "smiles"].tolist(), train_smiles, fingerprints).set_index("smiles")
        rows = bace.loc[idx].copy()
        rows["prediction"] = pred
        rows["nearest_bace_training_similarity"] = rows.smiles.map(nn.nearest_excluding_identical)
        rows["split"] = part
        rows = rows.merge(sources["bace1"][["smiles", "pIC50_spread", "n_meas"]], on="smiles", validate="one_to_one")
        predictions.append(rows)
        groups = {
            "hac_train_quartiles": pd.cut(rows.hac, [-np.inf, *hac_cuts, np.inf]).astype(str),
            "similarity_descriptive_bins": pd.cut(rows.nearest_bace_training_similarity, [0, .4, .6, .8, 1.000001], right=False,
                                                  labels=["[0,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1]"]).astype(str),
            "graph_unknown_element": rows.unknown_element.astype(str),
            "measurement_spread_ge_1": rows.pIC50_spread.ge(1).astype(str),
            **{f"contains_{e}": rows[f"has_{e}"].astype(str) for e in ["N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si"]},
        }
        for family, values in groups.items():
            for label in sorted(values.unique()):
                sub = rows.loc[values.eq(label)]
                grouped_metrics.append({"split": part, "group_family": family, "group": label,
                                        **metric_row(sub.pIC50_BACE1.to_numpy(), sub.prediction.to_numpy()),
                                        "nearest_similarity_median": sub.nearest_bace_training_similarity.median()})
    pd.concat(predictions, ignore_index=True).to_csv(output_dir / "bace_holdout_predictions.csv", index=False)
    pd.DataFrame(grouped_metrics).to_csv(output_dir / "bace_group_metrics.csv", index=False)
    (output_dir / "baseline_summary.json").write_text(json.dumps(baseline_summary, indent=2, allow_nan=True) + "\n")
    fig, ax = plt.subplots(figsize=(7, 6))
    matrix = nn_summary.pivot(index="query_source", columns="reference_source", values="excluding_identical_median").reindex(index=NAMES, columns=NAMES)
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=35, ha="right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set(xlabel="All reference molecules", ylabel="Up to 1,000 sampled query molecules", title="Median nearest ECFP4 similarity, excluding identical SMILES")
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            if pd.notna(matrix.iloc[i, j]):
                ax.text(j, i, f"{matrix.iloc[i,j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Tanimoto similarity")
    fig.tight_layout()
    fig.savefig(output_dir / "source_similarity.png", dpi=170)
    plt.close(fig)
    plot = pd.DataFrame(grouped_metrics)
    plot = plot.loc[plot.group_family.eq("similarity_descriptive_bins")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for part in ("val", "test"):
        p = plot.loc[plot.split.eq(part)].sort_values("group")
        ax.plot(p.group, p.rmse, marker="o", label=part)
        for x, row in enumerate(p.itertuples()):
            ax.annotate(f"n={row.n}", (x, row.rmse), xytext=(0, 6 if part == "test" else -14), textcoords="offset points", ha="center", fontsize=8)
    ax.set(xlabel="Nearest BACE training ECFP4 similarity (descriptive bins)", ylabel="pIC50 RMSE", title="Fixed holdout; bins are not applicability-domain thresholds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "baseline_similarity_error.png", dpi=170)
    plt.close(fig)
    print(json.dumps(baseline_summary, indent=2))
    print(pd.DataFrame(exact_rows).to_string(index=False))
    print(f"Wrote coverage evidence to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=AI / "data" / "exploration_snapshot")
    parser.add_argument("--output-dir", type=Path, default=AI / "outputs" / "dataset_exploration" / "coverage")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
