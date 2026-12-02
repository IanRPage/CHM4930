import pandas as pd
import pytest

from pipeline.epa_loader import parse_assay_results, resolve_structures


def workbook(tmp_path, samples, unit="MICROMOLAR"):
    columns = ["PUBCHEM_RESULT_TAG", "PUBCHEM_EXT_DATASOURCE_REGID",
               "PUBCHEM_ACTIVITY_OUTCOME", "PUBCHEM_ACTIVITY_URL", "AC50", "HITC", "BMD"]
    rows = [["RESULT_UNIT", None, None, None, unit, "NONE", unit]]
    rows.extend(samples)
    path = tmp_path / "assay.xlsx"
    pd.DataFrame(rows, columns=columns).to_excel(path, sheet_name="Results", index=False)
    return path


def sample(tag, outcome, hitc, sid="DTXSID7020005", sample_id="S1"):
    return [tag, sample_id, outcome,
            f"https://comptox.epa.gov/dashboard/chemical/invitrodb/{sid}", 30., hitc, 600.]


def test_activity_boundary_and_not_applicable_preserve_sample_evidence(tmp_path):
    path = workbook(tmp_path, [sample(1, 1, .899999, sample_id="S1"),
                               sample(2, 2, .9, sample_id="S2"),
                               sample(3, 3, -.3, sample_id="S3")])
    result = parse_assay_results(path, 395, "NVS_ENZ_hBACE")
    assert result.active.iloc[:2].tolist() == [0., 1.]
    assert pd.isna(result.active.iloc[2])
    assert result.hitc.iloc[2] == -.3
    assert result.sample_id.tolist() == ["S1", "S2", "S3"]
    assert result.dsstox_substance_id.nunique() == 1
    # Even inactive/not-applicable fits have exported AC50 values: preserve,
    # rather than interpreting their presence as a measured active potency.
    assert result.ac50_um.tolist() == [30., 30., 30.]


@pytest.mark.parametrize("outcome,hitc", [(1, -.1), (1, .9), (2, .8999)])
def test_inconsistent_binary_calls_are_rejected(tmp_path, outcome, hitc):
    path = workbook(tmp_path, [sample(1, outcome, hitc)])
    with pytest.raises(ValueError, match="disagrees"):
        parse_assay_results(path, 395, "NVS_ENZ_hBACE")


def test_non_micromolar_values_are_not_silently_relabelled(tmp_path):
    path = workbook(tmp_path, [sample(1, 2, .95)], unit="NANOMOLAR")
    with pytest.raises(ValueError, match="micromolar"):
        parse_assay_results(path, 395, "NVS_ENZ_hBACE")


@pytest.mark.parametrize("rows", [
    [sample(1, 2, .95), sample(1, 1, .1, sample_id="S2")],
    [sample("malformed", 2, .95)],
    [sample(1, 4, .95)],
    [sample(1, 2, .95, sid="unresolved-name")],
])
def test_malformed_result_identity_or_calls_fail_visibly(tmp_path, rows):
    path = workbook(tmp_path, rows)
    with pytest.raises(ValueError):
        parse_assay_results(path, 395, "NVS_ENZ_hBACE")


def test_structure_resolution_keeps_missing_invalid_and_ambiguous_ids():
    raw = pd.DataFrame({"DTXSID": ["A", "A", "B", "C", "C", "D", "E", "E"],
                        "SMILES": ["CCO", "OCC.Cl", None, "CCO", "CCN",
                                   "not_a_structure", "CCO", "not_a_structure"]})
    result = resolve_structures(raw, ["A", "B", "C", "D", "E", "F"]).set_index("dsstox_substance_id")
    assert result.loc["A", "smiles"] == "CCO"
    assert result.loc["A", "structure_status"] == "resolved"
    assert result.loc["B", "structure_status"] == "missing_smiles"
    assert result.loc["C", "structure_status"] == "ambiguous"
    assert result.loc["D", "structure_status"] == "invalid_smiles"
    assert result.loc["E", "structure_status"] == "ambiguous"
    assert result.loc["F", "structure_status"] == "not_in_structure_release"
    assert result.loc[["B", "C", "D", "E", "F"], "smiles"].isna().all()


def test_structure_identity_preserves_charge_and_stereochemistry():
    raw = pd.DataFrame({"DTXSID": ["charged", "left", "right"],
                        "SMILES": ["C[NH3+].[Cl-]", "N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O"]})
    result = resolve_structures(raw, raw.DTXSID).set_index("dsstox_substance_id")
    assert result.loc["charged", "smiles"] == "C[NH3+]"
    assert result.loc["left", "smiles"] != result.loc["right", "smiles"]
