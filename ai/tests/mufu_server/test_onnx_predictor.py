import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from encoders.smiles_encoder import SmilesEncoder
from mufu.contract import ACTIVE_COLUMNS, PIC50_COLUMNS, TOX_COLUMNS
from mufu_server.config import Settings
from mufu_server.infer import OnnxPredictor, Predictor, load_predictor


@pytest.mark.parametrize(
    ("mode", "device", "bundle_present", "missing_dep", "expected_type"),
    [
        ("auto", "cpu", True, None, OnnxPredictor),
        ("auto", "cpu", True, "onnx", Predictor),
        ("auto", "cpu", True, "onnxruntime", Predictor),
        ("auto", "cpu", False, None, Predictor),
        ("auto", "cuda", True, None, Predictor),
        ("pytorch", "cpu", True, None, Predictor),
    ],
)
def test_load_predictor_selects_runtime(
    monkeypatch,
    ensemble_copy,
    predictor,
    encoder,
    mode,
    device,
    bundle_present,
    missing_dep,
    expected_type,
):
    if bundle_present:
        (ensemble_copy / "onnx").mkdir()
    for name in ("onnx", "onnxruntime"):
        monkeypatch.setitem(
            sys.modules, name, None if name == missing_dep else object()
        )

    def unexpected_dependency_check():
        pytest.fail("ONNX dependencies should not be checked")

    if mode != "auto" or device != "cpu" or not bundle_present:
        monkeypatch.setattr(
            "mufu_server.infer._onnx_deps_available", unexpected_dependency_check
        )

    monkeypatch.setattr(
        "mufu_server.infer.member_paths",
        lambda directory, *_: [directory / m.path.name for m in predictor.members],
    )
    monkeypatch.setattr("mufu.onnx_bundle.load_bundle", lambda *_: {})
    monkeypatch.setitem(
        sys.modules,
        "mufu.onnx_runtime",
        SimpleNamespace(
            OnnxRuntime=lambda *args, **kwargs: SimpleNamespace(sessions=range(5))
        ),
    )
    monkeypatch.setattr(
        "mufu_server.infer.load_members",
        lambda paths, encoder, *, device: predictor.members,
    )

    settings = Settings(ensemble_copy, api_key="test", runtime=mode, device=device)
    loaded = load_predictor(settings, smiles_encoder=encoder)

    assert type(loaded) is expected_type


def test_onnx_predictor_uses_shared_response_and_row_mapping(predictor):
    class StubRuntime:
        sessions = range(5)

        def predict_dataset(self, dataset):
            return {
                **{
                    col: np.full(len(dataset), 0.5)
                    for col in (*ACTIVE_COLUMNS, *TOX_COLUMNS)
                },
                **{
                    col + suffix: np.full(len(dataset), value)
                    for col in PIC50_COLUMNS
                    for suffix, value in (("", 6.0), ("_lo95", 5.0), ("_hi95", 7.0))
                },
            }

    adapted = OnnxPredictor(StubRuntime(), predictor.params, predictor.model_version)
    expected = adapted.infer("OCC")
    assert expected["smiles"] == "CCO"
    assert adapted.infer_batch(["CCO", "not-smiles", "OCC"]) == [
        expected,
        None,
        expected,
    ]


def test_missing_bundle_precedes_encoder_loading(tmp_path, monkeypatch):
    monkeypatch.setattr("mufu_server.infer.member_paths", lambda *args: [])
    monkeypatch.setattr(
        "mufu_server.infer.load_ensemble_params", lambda *args: SimpleNamespace()
    )

    def must_not_load(**kwargs):
        pytest.fail("encoder loaded before validating ONNX bundle")

    monkeypatch.setattr("mufu_server.infer.SmilesEncoder", must_not_load)
    settings = Settings(
        tmp_path, api_key="test", runtime="onnx", model_version="v1.1.2"
    )
    with pytest.raises(FileNotFoundError, match="missing ONNX bundle"):
        load_predictor(settings)


def test_onnx_batch_replay_after_single_and_batch_requests(
    tmp_path, monkeypatch, predictor
):
    class PaddingSensitiveEncoder(SmilesEncoder):
        def __init__(self, **kwargs):
            super().__init__(max_cache_size=2, **kwargs)

        def _encode(self, smiles):
            return torch.full((len(smiles),), max(map(len, smiles)) / 100)

    model = nn.Linear(1, 1)
    model.config = SimpleNamespace(hidden_size=1)
    monkeypatch.setattr(
        "encoders.smiles_encoder.AutoModel.from_pretrained", lambda *a, **kw: model
    )
    monkeypatch.setattr(
        "encoders.smiles_encoder.AutoTokenizer.from_pretrained", lambda *a, **kw: None
    )
    monkeypatch.setattr("mufu_server.infer.SmilesEncoder", PaddingSensitiveEncoder)
    monkeypatch.setattr("mufu_server.infer.member_paths", lambda *args: [])
    monkeypatch.setattr(
        "mufu_server.infer.load_ensemble_params", lambda *args: predictor.params
    )
    monkeypatch.setattr("mufu.onnx_bundle.load_bundle", lambda *args: {})

    class StubRuntime:
        sessions = range(5)

        def __init__(self, directory, bundle, params, encoder, *, mc_seed):
            self.encoder = encoder

        def predict_dataset(self, dataset):
            padding = self.encoder(dataset.smiles).numpy()
            return {
                **{
                    col: np.full(len(dataset), 0.5)
                    for col in (*ACTIVE_COLUMNS, *TOX_COLUMNS)
                },
                **{
                    col + suffix: value + padding
                    for col in PIC50_COLUMNS
                    for suffix, value in (("", 6.0), ("_lo95", 5.0), ("_hi95", 7.0))
                },
            }

    monkeypatch.setitem(
        sys.modules, "mufu.onnx_runtime", SimpleNamespace(OnnxRuntime=StubRuntime)
    )
    settings = Settings(
        tmp_path, api_key="test", runtime="onnx", model_version="v1.1.2"
    )
    adapted = load_predictor(settings)
    original = ["CCO", "CCCCCCO"]
    first = adapted.infer_batch(original)
    adapted.infer_batch(["CCN", "CCCN"])
    adapted.infer_batch(["CCCl", "CCBr"])
    for smiles in original:
        adapted.infer(smiles)
    assert adapted.infer_batch(original) == first
