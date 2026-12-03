import dataclasses

import pandas as pd
import pytest
import torch
from conftest import SEEDS, settings

from baseline.results import file_sha256
from mufu.contract import ACTIVE_COLUMNS, PIC50_COLUMNS, TOX_COLUMNS
from mufu.data.dataset import MuFuDataset
from mufu.ensemble import predict_with_ensemble_intervals
from mufu_server import infer
from mufu_server.config import COVERAGE
from mufu_server.infer import MC_SEED, InvalidSmiles, check_response, load_predictor


# infer() runs check_response, so only the server-set values are checked here
def test_infer_reports_canonical_smiles_and_metadata(predictor, ensemble_dir):
    response = predictor.infer("OCC")

    sha8 = file_sha256(ensemble_dir / "mufu_ensemble.json")[:8]
    assert response["smiles"] == "CCO"
    assert response["model_version"] == f"mufu_ensemble@{sha8}"
    assert response["n_samples"] == 4
    assert response["coverage"] == COVERAGE
    assert response["nearest_train_tanimoto"] == 1.0
    assert response["applicability_domain"] == "in_domain"

    out_of_domain = predictor.infer("c1ccc2ccccc2c1")
    assert out_of_domain["nearest_train_tanimoto"] < 0.4
    assert out_of_domain["applicability_domain"] == "out_of_domain"


def test_infer_matches_the_ensemble_prediction(predictor):
    frame = pd.DataFrame({"smiles": ["CCCN"]})
    for column in (*PIC50_COLUMNS, *ACTIVE_COLUMNS, *TOX_COLUMNS):
        frame[column] = float("nan")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(MC_SEED)
        expected = predict_with_ensemble_intervals(
            predictor.members, MuFuDataset(frame), predictor.params
        )

    response = predictor.infer("CCCN")
    egfr = response["bioactivity"]["EGFR"]
    assert egfr["pic50"] == expected["pIC50_EGFR"][0]
    assert egfr["pic50_lo"] == expected["pIC50_EGFR_lo95"][0]
    assert egfr["pic50_hi"] == expected["pIC50_EGFR_hi95"][0]
    assert egfr["p_active"] == expected["active_EGFR"][0]
    assert response["toxicity"]["SR-p53"] == expected["SR-p53"][0]


@pytest.mark.parametrize(
    ("break_files", "error", "match"),
    [
        (lambda d: (d / "mufu_seed_1.pt").unlink(), FileNotFoundError, "seed_1"),
        (lambda d: (d / "mufu_ensemble.json").unlink(), FileNotFoundError, "ensemble"),
        (
            lambda d: (d / "mufu_train_fps.npy").unlink(),
            FileNotFoundError,
            "mufu_train_fps.npy",
        ),
        (
            lambda d: (d / "mufu_seed_2.pt").open("ab").write(b"0"),
            ValueError,
            "refit",
        ),
        (
            lambda d: (d / "mufu_train_fps.npy").open("ab").write(b"0"),
            ValueError,
            "train_fps",
        ),
    ],
)
def test_load_predictor_rejects_missing_or_stale_files(
    ensemble_copy, encoder, break_files, error, match
):
    break_files(ensemble_copy)
    with pytest.raises(error, match=match):
        load_predictor(settings(ensemble_copy), smiles_encoder=encoder, seeds=SEEDS)


@pytest.mark.parametrize(
    ("runtime", "device", "deps_available", "expected_flags"),
    [
        ("pytorch", "cpu", None, (False, False)),
        ("onnx", "cpu", None, (True, True)),
        ("auto", "cpu", True, (True, False)),
        ("auto", "cpu", False, (False, False)),
        ("auto", "cuda", None, (False, False)),
    ],
)
def test_fetch_version_keeps_each_tag_in_its_own_folder(
    monkeypatch, tmp_path, runtime, device, deps_available, expected_flags
):
    downloads = []

    def check_deps():
        assert deps_available is not None, "unexpected ONNX dependency check"
        return deps_available

    def load(directory, *_, include_onnx, require_onnx):
        assert (include_onnx, require_onnx) == expected_flags
        if directory not in [d[2] for d in downloads]:
            raise FileNotFoundError

    def download(*args, include_onnx, require_onnx):
        assert (include_onnx, require_onnx) == expected_flags
        downloads.append(args)

    monkeypatch.setattr(infer, "load_tagged_version", load)
    monkeypatch.setattr(infer, "download_version", download)
    monkeypatch.setattr(infer, "_onnx_deps_available", check_deps)

    for tag in ("v1.0.0", "v1.0.0", "v1.1.0"):
        pinned = settings(
            tmp_path,
            hf_repo="org/mufu",
            model_version=tag,
            runtime=runtime,
            device=device,
        )
        assert infer.fetch_version(pinned) == tmp_path / tag
    assert [d[:3] for d in downloads] == [
        ("org/mufu", "v1.0.0", tmp_path / "v1.0.0"),
        ("org/mufu", "v1.1.0", tmp_path / "v1.1.0"),
    ]

    with pytest.raises(ValueError, match="vMAJOR"):
        infer.fetch_version(
            settings(tmp_path, hf_repo="org/mufu", model_version="../x")
        )


def test_infer_is_reproducible(predictor):
    assert predictor.infer("c1ccccc1O") == predictor.infer("c1ccccc1O")


@pytest.mark.parametrize("smiles", ["not-a-smiles", "C1CC", "[Xx]"])
def test_invalid_smiles_raise(predictor, smiles):
    with pytest.raises(InvalidSmiles):
        predictor.infer(smiles)


def test_predictor_needs_the_served_coverage(predictor):
    conformal = dataclasses.replace(predictor.params.conformal, coverages=(0.9, 0.8))
    params = dataclasses.replace(predictor.params, conformal=conformal)
    with pytest.raises(ValueError, match="coverage"):
        dataclasses.replace(predictor, params=params)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda r: r["bioactivity"]["EGFR"].update(pic50=None),
        lambda r: r["bioactivity"]["EGFR"].update(
            pic50_lo=r["bioactivity"]["EGFR"]["pic50"] + 1
        ),
        lambda r: r["bioactivity"]["EGFR"].update(pic50_lo=-400.0),
        lambda r: r["bioactivity"]["BACE1"].update(p_active=1.5),
        lambda r: r["toxicity"].update({"NR-AR": float("nan")}),
        lambda r: r["toxicity"].pop("CT_TOX"),
        lambda r: r.update(n_samples=1),
        lambda r: r.update(coverage=1.0),
        lambda r: r.update(smiles=""),
    ],
)
def test_check_response_rejects_contract_breaks(predictor, corrupt):
    response = predictor.infer("CCO")
    corrupt(response)
    with pytest.raises(ValueError, match="invalid response"):
        check_response(response)


def test_check_response_allows_null_outputs(predictor):
    response = predictor.infer("CCO")
    response["bioactivity"]["EGFR"].update(pic50=None, pic50_lo=None, pic50_hi=None)
    response["bioactivity"]["EGFR"]["p_active"] = None
    response["toxicity"]["CT_TOX"] = None
    check_response(response)


def test_infer_batch_skips_failures_and_aligns_with_input(predictor):
    results = predictor.infer_batch(["CCO", "not-a-smiles", "CCN"])
    assert results[1] is None
    single = predictor.infer("CCO")
    assert results[0]["smiles"] == single["smiles"]
    assert results[0]["nearest_train_tanimoto"] == single["nearest_train_tanimoto"]
    assert results[2]["smiles"] == "CCN"
