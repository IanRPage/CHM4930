from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch

from encoders.fingerprint_encoder import FingerprintEncoder
from encoders.gnn_encoder import GNNEncoder
from mufu.calibration import CalibrationParams
from mufu.data.dataset import MuFuDataset, collate
from mufu.export_onnx import (
    DeterministicGraph,
    EmbeddingInput,
    MonteCarloGraph,
    export_graph,
    mask_spec,
)
from mufu.mc_dropout import StochasticMuFu
from mufu.model import MuFu
from mufu.onnx_bundle import OUTPUTS, check_graph, signatures
from mufu.onnx_runtime import mc_draws, session, validate_mc_spread


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(78)
        bio = MuFu(
            EmbeddingInput(),
            FingerprintEncoder(hidden_dims=(16, 12), dropout=0.25),
            GNNEncoder(hidden_dims=(12, 9), dropout=0.2),
        ).eval()
        tox = deepcopy(bio)
        with torch.no_grad():
            # A different trunk with an identical toxicity head.
            tox.fusion.block[0].bias.add_(torch.randn_like(tox.fusion.block[0].bias))
        cal = CalibrationParams(
            torch.tensor([0.8, 1.3]),
            torch.tensor([-0.3, 0.4]),
            torch.linspace(0.7, 1.4, 14),
            torch.linspace(-0.5, 0.5, 14),
        )
    directory = tmp_path_factory.mktemp("onnx")
    det = directory / "det.onnx"
    mc = directory / "mc.onnx"
    masks = mask_spec(bio)
    export_graph(DeterministicGraph(bio, tox, cal), det, 18)
    export_graph(MonteCarloGraph(bio), mc, 18, masks)
    signature = signatures(masks)
    check_graph(det, signature["inputs"], signature["outputs"], 18)
    check_graph(mc, signature["mc_inputs"], signature["mc_outputs"], 18)
    return bio, tox, cal, masks, session(det), session(mc)


def probe(smiles, width):
    from mufu.onnx_bundle import BASE_INPUTS

    dataset = MuFuDataset(
        pd.DataFrame(
            {
                "smiles": smiles,
                **{col: np.nan for cols in OUTPUTS.values() for col in cols},
            }
        )
    )
    data = collate([dataset[i] for i in range(len(dataset))])
    embedding = torch.randn(
        len(dataset), width, generator=torch.Generator().manual_seed(99)
    )
    graph = data["graph"]
    inputs = {
        name: tensor.numpy()
        for name, tensor in zip(
            BASE_INPUTS,
            (
                embedding,
                data["fingerprint"],
                graph.x,
                graph.edge_index,
                graph.edge_attr,
                graph.batch,
            ),
        )
    }
    return embedding, data, inputs


@pytest.mark.parametrize(
    "smiles",
    [
        ["C"],
        ["[Na+]"],
        ["C.C"],
        ["C", "[Na+]", "C.C"],
        ["CCO", "c1ccccc1", "C", "CC(C)C"],
    ],
)
def test_dynamic_point_parity(exported, smiles):
    bio, tox, cal, _, det, _ = exported
    embedding, data, inputs = probe(smiles, bio.smiles_encoder.out_dim)
    with torch.no_grad():
        outputs = bio.forward_embedded(embedding, data)
        tox_outputs = tox.forward_embedded(embedding, data)
        calibrated = cal.apply({**outputs, "tox_logits": tox_outputs["tox_logits"]})
        expected = (
            outputs["pic50"],
            calibrated["active_logits"].sigmoid(),
            calibrated["tox_logits"].sigmoid(),
        )
        assert not torch.allclose(
            expected[-1], cal.apply(outputs)["tox_logits"].sigmoid()
        )
        assert not torch.allclose(expected[1], outputs["active_logits"].sigmoid())
    for actual, baseline in zip(det.run(None, inputs), expected):
        np.testing.assert_allclose(actual, baseline, rtol=0, atol=1e-6)


def test_mc_distribution_and_replay(exported):
    bio, _, _, masks, _, mc = exported
    embedding, data, inputs = probe(["C", "CCO", "CC(C)C"], bio.smiles_encoder.out_dim)
    first = mc_draws(mc, inputs, masks, np.random.default_rng(0), 50)
    validate_mc_spread(first)
    _, _, other = probe(["[Na+]"], bio.smiles_encoder.out_dim)
    mc_draws(mc, other, masks, np.random.default_rng(0), 50)
    np.testing.assert_array_equal(
        first,
        mc_draws(mc, inputs, masks, np.random.default_rng(0), 50),
    )
    stochastic = StochasticMuFu(bio)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        baseline = torch.stack(
            [
                stochastic(embedding, data["fingerprint"], data["graph"])
                for _ in range(1000)
            ]
        ).numpy()
    draws = mc_draws(mc, inputs, masks, np.random.default_rng(0), 1000)
    expected = baseline.std(0, ddof=1)
    actual = draws.std(0, ddof=1)
    print("fixture 1000-draw MC spread relative errors", np.abs(actual / expected - 1))
    np.testing.assert_allclose(actual, expected, rtol=0.15, atol=0)
