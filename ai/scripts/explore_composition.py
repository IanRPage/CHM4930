"""Profile unique model molecules and audit unchanged preprocessing.

Run from ai/: python scripts/explore_composition.py
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from featurize.graph import ATOM_TYPES
from pipeline.preprocess import to_mol
from pipeline.toxicity_loader import DATASETS

AI = Path(__file__).resolve().parents[1]
NAMES = ["bace1", "egfr", "tox21", "clintox", "bace_reference"]


def elements(mol):
    return Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def profile(smiles):
    mol = to_mol(smiles)
    counts = elements(mol)
    unknown = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() not in ATOM_TYPES)
    return {
        "smiles": smiles, "hac": mol.GetNumHeavyAtoms(), "mw": Descriptors.MolWt(mol),
        "rings": mol.GetRingInfo().NumRings(), "charge": Chem.GetFormalCharge(mol),
        "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
        "unknown_atoms": sum(unknown.values()), "unknown_elements": ";".join(sorted(unknown)),
        **{f"element_{key}": value for key, value in counts.items()},
    }


def describe(values):
    return dict(zip(["min", "p05", "q25", "median", "q75", "p95", "max"],
                    np.quantile(values, [0, .05, .25, .5, .75, .95, 1])))


def run(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = {name: pd.read_csv(data_dir / f"clean_{name}.csv") for name in NAMES}
    all_smiles = sorted(set().union(*(set(df["smiles"]) for df in sources.values())))
    base = pd.DataFrame([profile(s) for s in all_smiles]).fillna(0).set_index("smiles", drop=False)
    profiles, summaries, prevalence, scaffolds, tasks = [], [], [], [], []
    element_cols = sorted(c for c in base if c.startswith("element_"))
    for name, df in sources.items():
        p = base.loc[df["smiles"]].copy()
        p.insert(0, "dataset", name)
        profiles.append(p)
        summaries.append({"dataset": name, "unit": "unique_model_molecules", "n": len(p),
                          **{f"hac_{k}": v for k, v in describe(p.hac).items()},
                          "mw_median": p.mw.median(), "rings_median": p.rings.median(),
                          "charged_n": int(p.charge.ne(0).sum()), "unknown_element_n": int(p.unknown_atoms.gt(0).sum())})
        total_atoms = p[element_cols].to_numpy().sum()
        for col in element_cols:
            prevalence.append({"dataset": name, "element": col[8:], "n_molecules": len(p),
                               "containing_n": int(p[col].gt(0).sum()), "containing_fraction": p[col].gt(0).mean(),
                               "atom_count": int(p[col].sum()), "heavy_atom_fraction": p[col].sum() / total_atoms,
                               "mean_count_per_molecule": p[col].mean()})
        ring = p.loc[p.scaffold.ne("")]
        counts = ring.scaffold.value_counts()
        scaffolds.append({"dataset": name, "n_molecules": len(p), "acyclic_n": int(p.scaffold.eq("").sum()),
                          "unique_nonempty_scaffolds": len(counts), "largest_nonempty_scaffold_n": int(counts.max()) if len(counts) else 0,
                          "largest_nonempty_fraction_all_molecules": counts.max() / len(p) if len(counts) else 0})
        labels = ["pIC50"] if name in ("bace1", "egfr", "bace_reference") else DATASETS[name]["tasks"]
        for task in labels:
            labeled = df.loc[df[task].notna(), "smiles"]
            tp = base.loc[labeled]
            tasks.append({"dataset": name, "task": task, "n_labeled_molecules": len(tp),
                          "hac_median": tp.hac.median(), "hac_p05": tp.hac.quantile(.05), "hac_p95": tp.hac.quantile(.95),
                          "unknown_element_n": int(tp.unknown_atoms.gt(0).sum()),
                          **{f"contains_{c[8:]}_fraction": tp[c].gt(0).mean() for c in element_cols}})

    pd.concat(profiles).to_csv(output_dir / "molecule_profiles.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "source_summary.csv", index=False)
    ep = pd.DataFrame(prevalence)
    ep.to_csv(output_dir / "element_prevalence.csv", index=False)
    pd.DataFrame(scaffolds).to_csv(output_dir / "scaffold_summary.csv", index=False)
    pd.DataFrame(tasks).to_csv(output_dir / "task_profiles.csv", index=False)

    audit_rows, preprocessing = [], []
    for name in NAMES:
        bio = name in ("bace1", "egfr")
        raw = pd.read_csv(data_dir / f"{'quality' if bio else 'raw'}_{name}.csv", low_memory=False)
        col = "canonical_smiles" if bio else ("mol" if name == "bace_reference" else "smiles")
        inputs = raw[col].dropna().astype(str).drop_duplicates()
        local = []
        for smiles in inputs:
            row = {"dataset": name, "input_stage": "quality_activity_rows" if bio else "source_rows", "raw_smiles": smiles}
            try:
                with rdBase.BlockLogs():
                    original = Chem.MolFromSmiles(smiles)
                if original is None:
                    raise ValueError("invalid raw structure")
                model = to_mol(smiles)
                before, after = elements(original), elements(model)
                original_smiles, model_smiles = Chem.MolToSmiles(original), Chem.MolToSmiles(model)
                fragments = len(Chem.GetMolFrags(original))
                lost = original.GetNumHeavyAtoms() - model.GetNumHeavyAtoms()
                unsupported = sorted({a.GetSymbol() for a in model.GetAtoms() if a.GetSymbol() not in ATOM_TYPES})
                row.update(valid=True, raw_canonical=original_smiles, model_smiles=model_smiles,
                           raw_hac=original.GetNumHeavyAtoms(), model_hac=model.GetNumHeavyAtoms(), hac_loss=lost,
                           raw_fragments=fragments, model_fragments=len(Chem.GetMolFrags(model)),
                           raw_charge=Chem.GetFormalCharge(original), model_charge=Chem.GetFormalCharge(model),
                           charge_changed=Chem.GetFormalCharge(original) != Chem.GetFormalCharge(model),
                           canonical_changed=original_smiles != model_smiles,
                           fragment_removed=fragments > len(Chem.GetMolFrags(model)),
                           removed_elements=json.dumps(dict(before - after), sort_keys=True),
                           unknown_elements=";".join(unsupported))
            except ValueError as error:
                row.update(valid=False, error=str(error))
            local.append(row)
        a = pd.DataFrame(local)
        valid = a.loc[a.valid].copy()
        collisions = valid.groupby("model_smiles").raw_canonical.nunique()
        collision_keys = set(collisions[collisions > 1].index)
        a["parent_collision"] = a.get("model_smiles", pd.Series(index=a.index, dtype=str)).isin(collision_keys)
        preprocessing.append({"dataset": name, "input_stage": "quality_activity_rows" if bio else "source_rows",
                              "source_rows": len(raw), "missing_structure_rows": int(raw[col].isna().sum()),
                              "unique_input_strings": len(a), "invalid_unique_strings": int((~a.valid).sum()),
                              "valid_unique_strings": len(valid), "multi_component_unique_strings": int(valid.raw_fragments.gt(1).sum()),
                              "fragment_removed_unique_strings": int(valid.fragment_removed.sum()),
                              "hac_decreased_unique_strings": int(valid.hac_loss.gt(0).sum()),
                              "max_hac_loss": valid.hac_loss.max(), "charge_changed_unique_strings": int(valid.charge_changed.sum()),
                              "canonical_changed_unique_strings": int(valid.canonical_changed.sum()),
                              "colliding_model_structure_groups": len(collision_keys)})
        audit_rows.append(a)
    audit = pd.concat(audit_rows, ignore_index=True)
    audit.to_csv(output_dir / "preprocessing_all.csv", index=False)
    flagged = audit.loc[(~audit.valid) | audit.fragment_removed.fillna(False) | audit.parent_collision |
                        audit.unknown_elements.fillna("").ne("")]
    flagged.to_csv(output_dir / "flagged_structures.csv", index=False)
    pd.DataFrame(preprocessing).to_csv(output_dir / "preprocessing_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, base.hac.max() + 1, 61)
    for name, p in zip(NAMES, profiles):
        ax.hist(p.hac, bins=bins, density=True, histtype="step", linewidth=1.6, label=name)
    ax.set(xlabel="Heavy atom count (non-H)", ylabel="Density", title="Unique model molecules; identical bins and axes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "hac_distribution.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([p.hac for p in profiles], tick_labels=NAMES, orientation="horizontal")
    ax.set(xlabel="Heavy atom count (non-H)", title="Model-level HAC; outliers retained")
    fig.tight_layout()
    fig.savefig(output_dir / "hac_boxplot.png", dpi=170)
    plt.close(fig)
    shown = ep.loc[ep.containing_n.gt(0)].pivot(index="dataset", columns="element", values="containing_fraction").fillna(0).reindex(NAMES)
    fig, ax = plt.subplots(figsize=(max(9, .5 * len(shown.columns)), 4))
    image = ax.imshow(shown.to_numpy() * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(shown.columns)), shown.columns)
    ax.set_yticks(range(len(shown)), shown.index)
    for y in range(len(shown)):
        for x in range(len(shown.columns)):
            value = shown.iloc[y, x] * 100
            ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=7, color="white" if value > 55 else "black")
    fig.colorbar(image, ax=ax, label="Molecules containing element (%)")
    fig.tight_layout()
    fig.savefig(output_dir / "element_prevalence.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    losses = [a.loc[a.valid & a.fragment_removed.fillna(False), "hac_loss"].to_numpy() for a in audit_rows]
    ax.boxplot([v if len(v) else [np.nan] for v in losses], tick_labels=NAMES, orientation="horizontal")
    ax.set(xlabel="Raw HAC minus model HAC", title="Only inputs with fragment removal; unique input strings")
    fig.tight_layout()
    fig.savefig(output_dir / "fragment_hac_loss.png", dpi=170)
    plt.close(fig)
    print(summary.to_string(index=False))
    print(pd.DataFrame(preprocessing).to_string(index=False))
    print(f"Wrote composition evidence to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=AI / "data" / "exploration_snapshot")
    parser.add_argument("--output-dir", type=Path, default=AI / "outputs" / "dataset_exploration" / "composition")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
