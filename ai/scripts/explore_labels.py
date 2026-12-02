"""Audit repeated measurements and toxicity labels without changing policies.

Run from ai/: python scripts/explore_labels.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipeline.preprocess import standardize_smiles
from pipeline.toxicity_loader import DATASETS

AI = Path(__file__).resolve().parents[1]


def map_structures(df, column):
    lookup = {s: standardize_smiles(s) for s in df[column].dropna().unique()}
    return df.assign(smiles=df[column].map(lookup)).dropna(subset=["smiles"])


def label_row(name, stage, unit, task, values):
    return {"dataset": name, "stage": stage, "unit": unit, "task": task, "n": len(values),
            "labeled_n": int(values.notna().sum()), "missing_n": int(values.isna().sum()),
            "negative_n": int(values.eq(0).sum()), "positive_n": int(values.eq(1).sum()),
            "positive_fraction_labeled": values.eq(1).sum() / values.notna().sum() if values.notna().any() else float("nan"),
            "invalid_nonbinary_n": int((values.notna() & ~values.isin([0, 1])).sum())}


def run(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    bio_summaries, repeats, assay_rows, examples, labels = [], [], [], [], []
    for name in ("bace1", "egfr"):
        quality = pd.read_csv(data_dir / f"quality_{name}.csv", low_memory=False)
        df = map_structures(quality, "canonical_smiles")
        df["pIC50"] = pd.to_numeric(df.pchembl_value)
        mutation_present = "assay_variant_mutation" in df
        if not mutation_present:
            df["assay_variant_mutation"] = pd.NA
        groups = df.groupby("smiles")
        summary = groups.agg(n_meas=("pIC50", "size"), n_assays=("assay_chembl_id", "nunique"),
                             pIC50_min=("pIC50", "min"), pIC50_max=("pIC50", "max"),
                             pIC50_median=("pIC50", "median"), raw_smiles_n=("canonical_smiles", "nunique"))
        summary["spread"] = summary.pIC50_max - summary.pIC50_min
        summary["crosses_threshold_6"] = summary.pIC50_min.lt(6) & summary.pIC50_max.ge(6)
        within = df.groupby(["smiles", "assay_chembl_id"]).pIC50.agg(["min", "max", "size"])
        within["spread"] = within["max"] - within["min"]
        summary["max_within_assay_spread"] = within.groupby(level=0).spread.max()
        summary.insert(0, "dataset", name)
        repeats.append(summary.reset_index())
        repeat = summary.n_meas.gt(1)
        cross_assay = summary.n_assays.gt(1)
        bio_summaries.append({
            "dataset": name, "quality_activity_rows": len(quality), "valid_activity_rows": len(df),
            "unique_model_molecules": len(summary), "repeat_molecules": int(repeat.sum()),
            "across_assay_molecules": int(cross_assay.sum()), "spread_ge_1_molecules": int(summary.spread.ge(1).sum()),
            "spread_ge_1_across_assays": int((summary.spread.ge(1) & cross_assay).sum()),
            "max_within_assay_spread_ge_1": int(summary.max_within_assay_spread.ge(1).sum()),
            "crosses_threshold_6_molecules": int(summary.crosses_threshold_6.sum()),
            "repeat_spread_median": summary.loc[repeat, "spread"].median(), "max_spread": summary.spread.max(),
            "mutation_field_present": mutation_present,
            "mutation_annotated_rows": int(df.assay_variant_mutation.notna().sum()),
            "single_protein_format_rows": int(df.bao_label.eq("single protein format").sum()),
            "unannotated_mutation_rows": int(df.assay_variant_mutation.isna().sum()),
        })
        assays = df.groupby("assay_chembl_id").agg(
            rows=("pIC50", "size"), molecules=("smiles", "nunique"),
            description=("assay_description", "first"), bao_label=("bao_label", "first"),
            mutation=("assay_variant_mutation", "first"))
        assays.insert(0, "dataset", name)
        assay_rows.append(assays.reset_index().sort_values("rows", ascending=False))
        high = summary.loc[summary.spread.ge(1)].sort_values("spread", ascending=False).head(20).index
        example = df.loc[df.smiles.isin(high), ["smiles", "activity_id", "molecule_chembl_id", "pIC50",
                                              "assay_chembl_id", "assay_description", "bao_label", "assay_variant_mutation"]].copy()
        example.insert(0, "dataset", name)
        examples.append(example)
        clean = pd.read_csv(data_dir / f"clean_{name}.csv")
        labels.append(label_row(name, "quality_before_structure_processing", "activity_rows", "active_ge_6", quality.pchembl_value.ge(6).astype(int)))
        labels.append(label_row(name, "actual_clean", "unique_model_molecules", "active_ge_6", clean.active))
    bio_summary = pd.DataFrame(bio_summaries)
    bio_summary.to_csv(output_dir / "repeat_summary.csv", index=False)
    repeat_table = pd.concat(repeats, ignore_index=True)
    repeat_table.to_csv(output_dir / "bioactivity_repeats.csv", index=False)
    pd.concat(assay_rows, ignore_index=True).to_csv(output_dir / "assay_summary.csv", index=False)
    pd.concat(examples, ignore_index=True).to_csv(output_dir / "high_spread_examples.csv", index=False)

    duplicate_summaries, duplicate_groups, overall = [], [], []
    for name, spec in DATASETS.items():
        raw = pd.read_csv(data_dir / f"raw_{name}.csv")
        clean = pd.read_csv(data_dir / f"clean_{name}.csv")
        df = map_structures(raw, "smiles")
        grouped = df.groupby("smiles", sort=False)
        sizes = grouped.size()
        dup = sizes[sizes.gt(1)].index
        conflict_groups, complement_groups = set(), set()
        for task in spec["tasks"]:
            lost = conflicts = complementary = missing_only = consistent = 0
            for smiles in dup:
                values = grouped.get_group(smiles)[task]
                observed = sorted(values.dropna().unique())
                conflict = len(observed) > 1
                complement = len(observed) == 1 and values.isna().any()
                label_lost = len(observed) == 1 and (spec["keep"] is False or pd.isna(values.iloc[0]))
                conflicts += conflict
                complementary += complement
                missing_only += len(observed) == 0
                consistent += len(observed) == 1
                lost += label_lost
                if conflict:
                    conflict_groups.add(smiles)
                if complement:
                    complement_groups.add(smiles)
                duplicate_groups.append({"dataset": name, "smiles": smiles, "task": task,
                                         "source_rows": len(values), "observed_values": ";".join(map(str, observed)),
                                         "missing_rows": int(values.isna().sum()), "conflict": conflict,
                                         "complementary_missingness": complement, "first_label": values.iloc[0],
                                         "nonconflicting_label_lost_by_policy": label_lost})
            duplicate_summaries.append({"dataset": name, "task": task, "policy": str(spec["keep"]),
                                        "duplicate_structure_groups": len(dup), "conflicting_groups": conflicts,
                                        "consistent_observed_groups": consistent, "all_missing_groups": missing_only,
                                        "complementary_missingness_groups": complementary,
                                        "nonconflicting_molecule_endpoint_labels_lost": lost})
            labels.append(label_row(name, "original", "source_rows", task, raw[task]))
            labels.append(label_row(name, "actual_clean", "unique_model_molecules", task, clean[task]))
        overall.append({"dataset": name, "raw_rows": len(raw), "valid_rows": len(df),
                        "unique_model_structures_before_dedup": len(sizes), "duplicate_structure_groups": len(dup),
                        "rows_in_duplicate_groups": int(sizes.loc[dup].sum()),
                        "duplicate_groups_with_any_endpoint_conflict": len(conflict_groups),
                        "duplicate_groups_with_complementary_missingness": len(complement_groups),
                        "actual_clean_molecules": len(clean)})
    pd.DataFrame(duplicate_summaries).to_csv(output_dir / "toxicity_duplicate_summary.csv", index=False)
    pd.DataFrame(duplicate_groups).to_csv(output_dir / "toxicity_duplicate_groups.csv", index=False)
    pd.DataFrame(overall).to_csv(output_dir / "toxicity_duplicate_overall.csv", index=False)
    label_table = pd.DataFrame(labels)
    label_table.to_csv(output_dir / "label_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = [0, .1, .25, .5, 1, 1.5, 2, 3, 4, 6, 10]
    for name in ("bace1", "egfr"):
        values = repeat_table.loc[repeat_table.dataset.eq(name) & repeat_table.n_meas.gt(1), "spread"]
        ax.hist(values, bins=bins, density=False, histtype="step", linewidth=1.7, label=name)
    ax.set(xlabel="Repeated-measurement pIC50 max minus min", ylabel="Unique model molecules", title="Spread is a review flag, not an exclusion threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "repeat_spread.png", dpi=170)
    plt.close(fig)
    plot = label_table.loc[label_table.stage.eq("actual_clean")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    names = plot.dataset + ": " + plot.task
    axes[0].barh(names, plot.labeled_n)
    axes[0].set_xlabel("Labeled model molecules")
    axes[1].barh(names, plot.positive_fraction_labeled * 100)
    axes[1].set_xlabel("Positive fraction among labeled (%)")
    fig.tight_layout()
    fig.savefig(output_dir / "label_coverage.png", dpi=170)
    plt.close(fig)
    print(bio_summary.to_string(index=False))
    print(pd.DataFrame(overall).to_string(index=False))
    print(pd.DataFrame(duplicate_summaries).to_string(index=False))
    print(f"Wrote label evidence to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=AI / "data" / "exploration_snapshot")
    parser.add_argument("--output-dir", type=Path, default=AI / "outputs" / "dataset_exploration" / "labels")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
