from dataclasses import replace

import numpy as np
import pytest
import torch

from mufu import onnx_runtime
from mufu.ensemble import EnsembleParams
from mufu.mc_dropout import ConformalParams
from mufu.onnx_bundle import BASE_INPUTS, MC_OUTPUT, OUTPUTS, SEEDS, graph_name
from mufu.onnx_runtime import validate_mc_spread


@pytest.mark.parametrize("defect", ["constant", "one_target", "nan", "inf"])
def test_mc_probe_rejects_invalid_draws(defect):
    draws = np.random.default_rng(0).random((50, 3, 2))
    if defect == "constant":
        draws[:] = 1
    elif defect == "one_target":
        draws[:, :, 0] = 1
    else:
        draws[0, 0, 1] = np.nan if defect == "nan" else np.inf
    match = "nonfinite" if defect in {"nan", "inf"} else "collapsed"
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match=match):
        validate_mc_spread(draws)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    masks = [{"name": "keep_0", "axis": "B", "width": 1, "dropout_rate": 0.5}]
    bundle = {
        "masks": masks,
        "members": [
            {kind: {"path": graph_name(seed, kind)} for kind in ("deterministic", "mc")}
            for seed in SEEDS
        ],
    }
    opened = []

    class Graph:
        def __init__(self, seed, kind):
            self.seed = seed
            self.kind = kind
            self.calls = 0

        def run(self, outputs, inputs):
            self.calls += 1
            is_mc = self.kind == "mc"
            assert set(inputs) == set(BASE_INPUTS) | ({"keep_0"} if is_mc else set())
            length = inputs["embedding"][:, 0]
            point = length[:, None] + self.seed + np.array([0, 10])
            if is_mc:
                assert outputs == [MC_OUTPUT]
                assert inputs["keep_0"].shape == (len(length), 1)
                assert inputs["keep_0"].dtype == np.bool_
                # Two distinct draws with a known sample standard deviation.
                return [point + (-1) ** self.calls * (self.seed + 1)]
            assert outputs == list(OUTPUTS)
            return [
                point,
                np.broadcast_to((self.seed + 1) / 10, (len(length), 2)),
                np.broadcast_to((self.seed + 2) / 10, (len(length), 14)),
            ]

    def open_graph(path):
        opened.append(path)
        _, seed, kind = path.stem.split("_")
        return Graph(int(seed), kind)

    monkeypatch.setattr(onnx_runtime, "session", open_graph)
    conformal = ConformalParams(
        (0.8, 0.95), np.array([[1, 2], [2, 3]]), np.array([0, 6]), 2, (0.5,)
    )
    params = EnsembleParams(conformal, (), np.empty((0, 256), dtype=np.uint8))

    def encode(smiles):
        assert torch.is_inference_mode_enabled()
        return torch.tensor([[len(s)] for s in smiles], dtype=torch.float32)

    runtime = onnx_runtime.OnnxRuntime(tmp_path, bundle, params, encode, mc_seed=41)
    assert opened == [
        tmp_path / "onnx" / member[kind]["path"]
        for member in bundle["members"]
        for kind in ("deterministic", "mc")
    ]
    return runtime


def test_predict_dataset_aggregates_five_members(runtime, dataset):
    members = runtime.predict_members(dataset, batch_size=3)
    assert len(members) == 5
    assert all(mc.calls == 0 for _, mc in runtime.sessions)
    lengths = np.array([len(s) for s in dataset.smiles])
    for seed, member in enumerate(members):
        assert member["smiles"] == list(dataset.smiles)
        np.testing.assert_array_equal(member[OUTPUTS["pic50"][0]], lengths + seed)

    prediction = runtime.predict_dataset(dataset, batch_size=3)
    assert prediction["smiles"] == list(dataset.smiles)
    assert all(mc.calls == 6 for _, mc in runtime.sessions)
    for output, value in (("active_prob", 0.3), ("tox_prob", 0.4)):
        for column in OUTPUTS[output]:
            np.testing.assert_allclose(prediction[column], value)
    # Mean within-member variance is 22 and sample variance across seeds is 2.5.
    sigma = np.sqrt(24.5)
    for j, column in enumerate(OUTPUTS["pic50"]):
        mean = lengths + 2 + 10 * j
        np.testing.assert_array_equal(prediction[column], mean)
        np.testing.assert_allclose(prediction[f"{column}_sigma"], sigma)
        for pct, q in ((80, 1 + j), (95, 2 + j)):
            scale = sigma if j == 0 else 6
            np.testing.assert_allclose(
                prediction[f"{column}_lo{pct}"], mean - q * scale
            )
            np.testing.assert_allclose(
                prediction[f"{column}_hi{pct}"], mean + q * scale
            )


def test_predict_dataset_handles_empty_input(runtime, dataset):
    empty = dataset.subset(np.zeros(len(dataset), dtype=bool))
    prediction = runtime.predict_dataset(empty)
    assert prediction["smiles"] == []
    assert all(len(column) == 0 for column in prediction.values())
    assert all(det.calls == mc.calls == 0 for det, mc in runtime.sessions)


def test_predict_dataset_rejects_mismatched_calibration(runtime, dataset):
    conformal = runtime.params.conformal
    runtime.params = replace(
        runtime.params,
        conformal=replace(conformal, q=conformal.q[:1], sigma_floor=np.zeros(1)),
    )
    with pytest.raises(ValueError, match=r"ConformalParams has 1"):
        runtime.predict_dataset(dataset)
