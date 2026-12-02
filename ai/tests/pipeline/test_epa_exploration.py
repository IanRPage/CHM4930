import importlib.util
from pathlib import Path

import pandas as pd


spec = importlib.util.spec_from_file_location(
    "explore_epa", Path(__file__).resolve().parents[2] / "scripts" / "explore_epa.py")
explore_epa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(explore_epa)


def test_conflicting_replicates_and_not_applicable_records_stay_missing():
    records = pd.DataFrame({
        "smiles": ["CCO", "CCO", "CCO", "CCN", "CCN", "CCC", "CCC"],
        "aeid": [395] * 7, "endpoint": ["NVS_ENZ_hBACE"] * 7,
        "active": [0., 1., None, 1., None, None, None],
        "sample_id": ["S1", "S2", "S3", "S4", "S5", "S6", "S7"],
        "dsstox_substance_id": ["A", "B", "B", "C", "C", "D", "D"],
    })
    cells = explore_epa.collapse_labels(records).set_index("smiles")
    assert pd.isna(cells.loc["CCO", "active"])
    assert cells.loc["CCO", "label_status"] == "conflicting"
    assert cells.loc["CCO", "source_substances"] == 2
    assert cells.loc["CCO", "unknown_samples"] == 1
    assert cells.loc["CCN", "active"] == 1.
    assert cells.loc["CCN", "known_samples"] == 1
    assert cells.loc["CCN", "unknown_samples"] == 1
    assert pd.isna(cells.loc["CCC", "active"])
    assert cells.loc["CCC", "label_status"] == "not_applicable"


def test_one_conflicted_endpoint_does_not_erase_another_endpoint():
    records = pd.DataFrame({
        "smiles": ["CCO", "CCO", "CCO"], "aeid": [395, 395, 1187],
        "endpoint": ["NVS_ENZ_hBACE", "NVS_ENZ_hBACE", "TOX21_p53_BLA_p1_viability"],
        "active": [0., 1., 0.], "sample_id": ["S1", "S2", "S3"],
        "dsstox_substance_id": ["A", "A", "A"],
    })
    cells = explore_epa.collapse_labels(records).set_index("aeid")
    assert pd.isna(cells.loc[395, "active"])
    assert cells.loc[1187, "active"] == 0.
