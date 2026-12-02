"""Explore the independent official EPA snapshot without changing training data.

Run from ai/: python scripts/explore_epa.py
Requires the snapshot produced by PYTHONPATH=src python -m pipeline.epa_loader.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.combined_loader import COMBINED_CSV_PATH, SOURCE_FLAGS, TOX_TASKS
from pipeline.epa_loader import DATA_DIR, sha256

AI = Path(__file__).resolve().parents[1]


def collapse_labels(records, identity="smiles"):
    """Consensus per identity/endpoint; contradictory observations remain missing."""
    valid = records.loc[records[identity].notna()]
    cells = valid.groupby([identity, "aeid", "endpoint"], sort=False).agg(
        sample_records=("active", "size"), known_samples=("active", "count"),
        distinct_labels=("active", "nunique"), minimum_label=("active", "min"),
        source_substances=("dsstox_substance_id", "nunique"),
        source_samples=("sample_id", "nunique"),
    ).reset_index()
    cells["unknown_samples"] = cells.sample_records - cells.known_samples
    cells["active"] = cells.minimum_label.where(cells.distinct_labels.eq(1))
    cells["label_status"] = np.select(
        [cells.distinct_labels.eq(0), cells.distinct_labels.gt(1)],
        ["not_applicable", "conflicting"], default="observed",
    )
    return cells.drop(columns="minimum_label")


def _qc_call(values):
    calls = set(values.dropna())
    if "caution" in calls:
        return "caution"
    if calls == {"pass"}:
        return "pass_reported"
    return "not_reported" if not calls else "other_or_mixed"


def _markdown_table(frame):
    def value(item):
        if pd.isna(item):
            return "—"
        if isinstance(item, (float, np.floating)):
            return f"{item:.3f}"
        return str(item).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines.extend("| " + " | ".join(value(item) for item in row) + " |"
                 for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def run(data_dir, output_dir, baseline_path):
    data_dir, output_dir, baseline_path = map(Path, (data_dir, output_dir, baseline_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_hash = sha256(baseline_path)
    baseline = pd.read_csv(baseline_path).set_index("smiles")
    if not baseline.index.is_unique:
        raise ValueError("Frozen baseline must have one row per model SMILES")
    manifest = json.loads((data_dir / "source_manifest.json").read_text())
    frames = {key: pd.read_csv(data_dir / f"{key}.csv", low_memory=False)
              for key in ("annotations", "target_mappings", "cytotox", "analytical_qc", "assay_results", "structures")}
    structures = frames["structures"]
    if structures.dsstox_substance_id.duplicated().any():
        raise ValueError("EPA structure map must have one row per substance ID")
    annotations = frames["annotations"]
    records = frames["assay_results"].merge(structures, on="dsstox_substance_id", how="left", validate="many_to_one")
    qc = frames["analytical_qc"]
    substance_qc = qc.loc[qc.qc_level.eq("substance")].groupby("dsstox_substance_id").pass_or_caution.agg(_qc_call)
    sample_qc = qc.loc[qc.qc_level.eq("sample")].groupby(["dsstox_substance_id", "spid"]).pass_or_caution.agg(_qc_call)
    records["substance_qc"] = records.dsstox_substance_id.map(substance_qc).fillna("not_reported")
    sample_keys = pd.MultiIndex.from_frame(records[["dsstox_substance_id", "sample_id"]])
    records["sample_qc"] = sample_qc.reindex(sample_keys).to_numpy()
    records["sample_qc"] = records.sample_qc.fillna("not_reported")
    records.to_csv(output_dir / "sample_results_with_structures_qc.csv", index=False)
    cells = collapse_labels(records)
    sid_cells = collapse_labels(records, "dsstox_substance_id")
    cells.to_csv(output_dir / "molecule_endpoints.csv", index=False)
    cells.loc[cells.label_status.eq("conflicting")].to_csv(output_dir / "conflicting_molecule_endpoints.csv", index=False)
    structures.loc[~structures.structure_status.eq("resolved")].to_csv(output_dir / "unresolved_structures.csv", index=False)
    annotation_columns = ["aeid", "assay_component_endpoint_name", "organism", "assay_format_type",
                          "assay_function_type", "cell_viability_assay", "burst_assay", "intended_target_family"]
    selected_annotations = annotations.loc[annotations.aeid.isin(records.aeid.unique()), annotation_columns]
    selected_annotations.to_csv(output_dir / "selected_endpoint_annotations.csv", index=False)
    frames["target_mappings"].loc[frames["target_mappings"].aeid.isin(records.aeid.unique())].to_csv(
        output_dir / "selected_target_mappings.csv", index=False)
    viability_ids = set(selected_annotations.loc[selected_annotations.cell_viability_assay.eq(1), "aeid"])
    target_ids = set(selected_annotations.loc[selected_annotations.assay_function_type.eq("enzymatic activity"), "aeid"])
    summaries = []
    for aeid, source in records.groupby("aeid", sort=True):
        molecule = cells.loc[cells.aeid.eq(aeid)]
        known = molecule.active.notna()
        positive = molecule.active.eq(1)
        caution = source.sample_qc.eq("caution") | source.substance_qc.eq("caution")
        summaries.append({"aeid": int(aeid), "endpoint": source.endpoint.iloc[0],
                          "sample_records": len(source), "substances": source.dsstox_substance_id.nunique(),
                          "active_samples": int(source.active.eq(1).sum()),
                          "inactive_samples": int(source.active.eq(0).sum()),
                          "not_applicable_samples": int(source.active.isna().sum()),
                          "resolved_model_molecules": len(molecule),
                          "observed_model_molecules": int(known.sum()),
                          "active_model_molecules": int(positive.sum()),
                          "inactive_model_molecules": int(molecule.active.eq(0).sum()),
                          "conflicting_model_molecules": int(molecule.label_status.eq("conflicting").sum()),
                          "positive_fraction_observed": float(positive.sum() / known.sum()) if known.any() else np.nan,
                          "samples_with_qc_caution": int(caution.sum()),
                          "samples_without_reported_qc": int((source.sample_qc.eq("not_reported") & source.substance_qc.eq("not_reported")).sum())})
    endpoint_summary = pd.DataFrame(summaries)
    endpoint_summary.to_csv(output_dir / "endpoint_summary.csv", index=False)
    tested_sets = {aeid: set(group.smiles) for aeid, group in cells.loc[cells.active.notna()].groupby("aeid")}
    sid_sets = {aeid: set(group.dsstox_substance_id) for aeid, group in sid_cells.loc[sid_cells.active.notna()].groupby("aeid")}
    names = selected_annotations.set_index("aeid").assay_component_endpoint_name.to_dict()
    pairing_rows = []
    for target in sorted(target_ids):
        for viability in sorted(viability_ids):
            pairing_rows.append({"target_aeid": int(target), "target_endpoint": names[target],
                                 "viability_aeid": int(viability), "viability_endpoint": names[viability],
                                 "paired_observed_model_molecules": len(tested_sets.get(target, set()) & tested_sets.get(viability, set())),
                                 "paired_observed_substance_ids": len(sid_sets.get(target, set()) & sid_sets.get(viability, set()))})
    pairs = pd.DataFrame(pairing_rows)
    pairs.to_csv(output_dir / "paired_endpoint_counts.csv", index=False)
    cytotox = frames["cytotox"].merge(structures, on="dsstox_substance_id", how="left", validate="one_to_one")
    # EPA documents 1000 uM as a default for insufficient burst activity.
    # Retain it in raw data, but exclude every sentinel-valued/untested row
    # from continuous-potency exploration rather than relabel it as safe.
    cytotox["default_1000_um"] = cytotox.cytotox_median_um.eq(1000)
    cytotox["informative_burst_point"] = (~cytotox.default_1000_um & cytotox.ntested.gt(0)
                                         & cytotox.cytotox_median_um.gt(0)
                                         & cytotox.cytotox_median_raw.notna())
    cytotox.to_csv(output_dir / "cytotox_with_structures.csv", index=False)
    all_epa_smiles = set(structures.smiles.dropna())
    all_observed = set(cells.loc[cells.active.notna(), "smiles"])
    viability_observed = set(cells.loc[cells.aeid.isin(viability_ids) & cells.active.notna(), "smiles"])
    informative_burst = set(cytotox.loc[cytotox.informative_burst_point, "smiles"].dropna())
    overlaps = []
    for flag in SOURCE_FLAGS:
        existing = set(baseline.index[baseline[flag]])
        overlaps.append({"source": flag.removeprefix("in_"), "current_molecules": len(existing),
                         "epa_registered_structure_overlap": len(existing & all_epa_smiles),
                         "selected_observed_endpoint_overlap": len(existing & all_observed),
                         "selected_observed_viability_overlap": len(existing & viability_observed),
                         "informative_burst_point_overlap": len(existing & informative_burst)})
    overlaps = pd.DataFrame(overlaps)
    overlaps.to_csv(output_dir / "source_overlap.csv", index=False)
    bio = baseline[["pIC50_BACE1", "pIC50_EGFR"]].notna().any(axis=1)
    tox = baseline[TOX_TASKS].notna().any(axis=1)
    bio_smiles = set(baseline.index[bio])
    tox_smiles = set(baseline.index[tox])
    bio_without_tox = bio_smiles - tox_smiles
    endpoint_overlap_rows = []
    for aeid in sorted(names):
        observed = tested_sets.get(aeid, set())
        endpoint_overlap_rows.append({"aeid": int(aeid), "endpoint": names[aeid],
            "current_BACE1_pIC50_overlap": len(observed & set(baseline.index[baseline.pIC50_BACE1.notna()])),
            "current_EGFR_pIC50_overlap": len(observed & set(baseline.index[baseline.pIC50_EGFR.notna()])),
            "current_tox_observed_overlap": len(observed & tox_smiles),
            "current_bio_without_tox_overlap": len(observed & bio_without_tox),
            "is_viability_endpoint": aeid in viability_ids})
    endpoint_overlap = pd.DataFrame(endpoint_overlap_rows)
    endpoint_overlap.to_csv(output_dir / "endpoint_existing_label_overlap.csv", index=False)
    new_bridges = baseline.loc[baseline.index.isin(bio_without_tox & viability_observed)].reset_index()
    new_bridges = new_bridges.merge(cells.loc[cells.aeid.isin(viability_ids) & cells.active.notna()], on="smiles", validate="one_to_many")
    new_bridges.to_csv(output_dir / "current_bio_new_viability_pairs.csv", index=False)
    candidates = structures.loc[structures.smiles.notna() & ~structures.smiles.isin(baseline.index)].copy()
    candidates["has_selected_observed_endpoint"] = candidates.smiles.isin(all_observed)
    candidates["has_informative_burst_point"] = candidates.smiles.isin(informative_burst)
    candidates.to_csv(output_dir / "new_structure_candidates.csv", index=False)
    structure_counts = {str(key): int(value) for key, value in structures.structure_status.value_counts().items()}
    summary = {"release": manifest["release"], "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_sha256": baseline_hash, "baseline_molecules": len(baseline),
        "annotation_endpoints": int(annotations.aeid.nunique()),
        "annotation_viability_endpoints": int(annotations.loc[annotations.cell_viability_assay.eq(1), "aeid"].nunique()),
        "selected_aeids": sorted(int(x) for x in records.aeid.unique()),
        "selected_sample_records": len(records), "selected_substances": int(records.dsstox_substance_id.nunique()),
        "structure_requested_substances": len(structures), "structure_status_counts": structure_counts,
        "unique_registered_model_molecules": len(all_epa_smiles),
        "selected_observed_model_molecules": len(all_observed),
        "selected_conflicting_molecule_endpoint_cells": int(cells.label_status.eq("conflicting").sum()),
        "selected_not_applicable_sample_records": int(records.active.isna().sum()),
        "cytotox_substances": len(cytotox), "cytotox_untested_substances": int(cytotox.ntested.eq(0).sum()),
        "cytotox_default_1000_um_substances": int(cytotox.default_1000_um.sum()),
        "cytotox_informative_burst_substances": int(cytotox.informative_burst_point.sum()),
        "current_bio_without_original_tox_molecules": len(bio_without_tox),
        "current_bio_with_new_selected_viability_molecules": len(bio_without_tox & viability_observed),
        "current_bio_with_selected_viability_molecules": len(bio_smiles & viability_observed),
        "current_bio_with_informative_burst_point_molecules": len(bio_smiles & informative_burst),
        "new_registered_model_molecules": len(all_epa_smiles - set(baseline.index)),
        "new_model_molecules_with_selected_observed_endpoint": len(all_observed - set(baseline.index)),
        "label_compatibility": "EPA activity/AC50/burst points are separate experimental endpoints, not current pIC50 or ClinTox labels",
        "scope_limits": manifest["limitations"]}
    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(endpoint_summary))
    for column, label, color in [("inactive_samples", "Inactive", "#4575b4"),
                                 ("active_samples", "Active", "#d73027"),
                                 ("not_applicable_samples", "Not applicable", "#aaaaaa")]:
        bottom = (endpoint_summary.inactive_samples if column == "active_samples" else
                  endpoint_summary.inactive_samples + endpoint_summary.active_samples if column == "not_applicable_samples" else 0)
        axis.bar(positions, endpoint_summary[column], bottom=bottom, label=label, color=color)
    axis.set_xticks(positions, endpoint_summary.endpoint, rotation=25, ha="right")
    axis.set_yscale("symlog", linthresh=10)
    axis.set_ylabel("Sample records (symlog scale)")
    axis.set_title("Official EPA selected endpoints: sample-level outcomes")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "endpoint_coverage.png", dpi=150)
    plt.close(figure)
    if len(pairs):
        matrix = pairs.pivot(index="target_endpoint", columns="viability_endpoint", values="paired_observed_model_molecules")
        figure, axis = plt.subplots(figsize=(9, 4))
        image = axis.imshow(matrix.to_numpy(), cmap="Blues")
        axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=20, ha="right")
        axis.set_yticks(range(len(matrix.index)), matrix.index)
        maximum = matrix.to_numpy().max()
        for row in range(len(matrix.index)):
            for column in range(len(matrix.columns)):
                value = matrix.iloc[row, column]
                axis.text(column, row, str(value), ha="center", va="center",
                          color="white" if value > maximum / 2 else "black")
        axis.set_title("Observed enzyme + viability pairs (unique model molecules)")
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(output_dir / "target_viability_pairs.png", dpi=150)
        plt.close(figure)
    values = cytotox.loc[cytotox.informative_burst_point, "cytotox_median_um"]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(np.log10(values), bins=35, color="#4575b4")
    axis.set_xlabel("log10 cytotoxicity-burst point (uM)")
    axis.set_ylabel("Substances")
    axis.set_title("Derived burst points: excludes 1000-uM defaults and untested rows")
    figure.tight_layout()
    figure.savefig(output_dir / "informative_burst_distribution.png", dpi=150)
    plt.close(figure)
    if sha256(baseline_path) != baseline_hash:
        raise RuntimeError("Frozen baseline changed during EPA exploration")
    summary["baseline_unchanged_during_exploration"] = True
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    report = f"""# EPA 数据探索报告

- 数据：{manifest['release']}；官方 PubChem 导出日期 2026-08-18；结构来自 DSSTox 2025-12-09。
- 本次范围：完整注释、细胞毒性 burst 汇总和 analytical QC，以及所选的 {len(summary['selected_aeids'])} 个结果终点。不是 1,647 个终点的完整结果矩阵。
- 冻结训练集未修改，SHA-256：`{baseline_hash}`。

## 数据规模

- 注释终点：{summary['annotation_endpoints']}；其中标注为细胞活力实验：{summary['annotation_viability_endpoints']}。
- 所选实验：{summary['selected_sample_records']} 条样本记录、{summary['selected_substances']} 个 DTXSID。
- 结构请求：{len(structures)} 个；状态分布：{structure_counts}。
- 所选实验有无冲突二分类标签的模型分子：{len(all_observed)}。
- 分子 × 终点冲突：{summary['selected_conflicting_molecule_endpoint_cells']}；冲突标签不参与配对。

## 终点覆盖与质量

{_markdown_table(endpoint_summary)}

`active` 保留官方判定：outcome 1→0，2→1，3→NaN；已核对 HITC 阈值 0.90。负 HITC 表示不适用的响应，不能变成阴性标签。同一模型分子 × 终点的相反样本标签保留为缺失。样本或物质 analytical QC 的 caution 单独计数，未自动删除；pass_reported 也不代表曲线质量已全面合格。

## 当前数据的实际连接

{_markdown_table(overlaps)}

{_markdown_table(endpoint_overlap)}

已有 pIC50 且原来没有任何现有毒性标签的 {len(bio_without_tox)} 个分子中，有 **{summary['current_bio_with_new_selected_viability_molecules']} 个**获得所选 EPA 细胞活力实验的无冲突结果。明细在 `current_bio_new_viability_pairs.csv`。这是新增 EPA 辅助终点，不是补齐原有 Tox21/ClinTox 列。

## EPA 内部靶点—细胞活力配对

{_markdown_table(pairs)}

这里同时报告 DTXSID 级与现有标准化 SMILES 级配对；不同物质可以因去盐规则映射为同一模型结构。仅计算两侧均有无冲突已知标签的配对。

## 细胞毒性汇总的默认值

{len(cytotox)} 个物质中，{summary['cytotox_default_1000_um_substances']} 个 `cytotox_median_um` 为 1000；{summary['cytotox_untested_substances']} 个没有 burst 实验。官方说明中，低于 5% burst 命中率或命中数不足时会填入 1000 µM 默认值，因此不能当作真实测得的高毒性阈值或“无毒”。本次连续值分布仅保留 {summary['cytotox_informative_burst_substances']} 个非默认、有测试且有原始中位数的汇总点。

## 阶段判断

BACE-1/EGFR 酶实验和细胞活力可以构成新的辅助任务候选，但各酶实验的实际可用规模需分别判断。AC50 不改名为当前 pIC50，细胞活力或 burst point 不改名为临床毒性。所选 PubChem 导出不含 mc6 curve-fit caution flags，当前数量是探索覆盖量，不是训练准入量。本次未训练模型，也没有向当前冻结数据回填标签。

## 图表与溯源

- `endpoint_coverage.png`：样本层面的阳性、阴性和不适用结果。
- `target_viability_pairs.png`：酶—细胞活力配对数。
- `informative_burst_distribution.png`：排除默认值的 burst point 分布。
- `data/epa/source_manifest.json`：来源 URL、版本、SHA-256 和 ZIP 成员 CRC。
- 官方版本：https://doi.org/10.23645/epacomptox.6062623.v14
- DSSTox：https://doi.org/10.23645/epacomptox.5588566.v8
- 默认值与指标定义：https://clowder.edap-cluster.com/files/697b7530e4b0731a6170449e
"""
    (output_dir / "report.md").write_text(report)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(endpoint_summary.to_string(index=False))
    print(overlaps.to_string(index=False))
    print(pairs.to_string(index=False))
    print(f"Report and tables: {output_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=AI / "outputs" / "epa_exploration")
    parser.add_argument("--baseline", type=Path, default=COMBINED_CSV_PATH)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.baseline)


if __name__ == "__main__":
    main()
