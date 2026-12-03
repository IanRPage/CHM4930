import json
import shutil
from copy import deepcopy

import numpy as np
import onnx
import pandas as pd
import pytest
import torch

from baseline.results import file_sha256
from encoders.fingerprint_encoder import FingerprintEncoder
from encoders.gnn_encoder import GNNEncoder
from mufu import export_onnx, hub
from mufu.calibration import CalibrationParams
from mufu.data.dataset import MuFuDataset, collate
from mufu.ensemble import EnsembleParams, save_ensemble
from mufu.export_onnx import (
    DeterministicGraph,
    EmbeddingInput,
    MonteCarloGraph,
    export_bundle,
    export_graph,
    export_member,
    mask_spec,
)
from mufu.mc_dropout import ConformalParams, StochasticMuFu, save_conformal
from mufu.model import MuFu
from mufu.onnx_bundle import (
    ENCODER,
    MANIFEST,
    OUTPUTS,
    SEEDS,
    check_graph,
    load_bundle,
    raw_sha256,
    signatures,
    write_manifest,
)
from mufu.onnx_runtime import mc_draws, session, validate_mc_spread
from mufu_server.config import Settings
from mufu_server.infer import fetch_version


@pytest.fixture(scope="module")
def exported_graphs(tmp_path_factory):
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
    return bio, tox, cal, masks, det, mc


@pytest.fixture(scope="module")
def exported(exported_graphs):
    bio, tox, cal, masks, det, mc = exported_graphs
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


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory, exported_graphs):
    directory = tmp_path_factory.mktemp("checkpoints")
    bio, tox, cal, _, _, _ = exported_graphs
    provenance = {"base_commit": "a" * 40, "ai_tree": "b" * 40, "data_sha256": "d" * 64}
    (directory / "run.json").write_text(
        json.dumps({"run_id": "mufu_test", "split_id": "default", **provenance})
    )
    params = {
        "smiles_encoder": f"{ENCODER['model']}@{ENCODER['revision']}",
        "smiles_freeze": True,
        "fp_hidden_dims": (16, 12),
        "fp_dropout": 0.25,
        "gnn_hidden_dims": (12, 9),
        "gnn_dropout": 0.2,
    }
    conformal = ConformalParams(
        (0.95,), np.ones((2, 1)), np.zeros(2), 50, StochasticMuFu(bio).dropout_rates
    )
    members = []
    for seed in SEEDS:
        path = directory / f"mufu_seed_{seed}.pt"
        torch.save(
            {
                **provenance,
                "seed": seed,
                "params": params,
                "model": bio.state_dict(),
                "family_states": {"tox": tox.state_dict()},
                "calibration": cal.state_dict(),
            },
            path,
        )
        save_conformal(conformal, path)
        members.append((path.name, file_sha256(path)))
    save_ensemble(
        EnsembleParams(conformal, tuple(members), np.zeros((1, 256), dtype=np.uint8)),
        directory,
        "mufu",
    )
    return directory


def reuse_graphs(exported_graphs, monkeypatch):
    _, _, _, masks, det, mc = exported_graphs

    def copy_graph(module, path, opset, specs):
        assert opset == 18
        if isinstance(module, MonteCarloGraph):
            assert specs == masks
            shutil.copyfile(mc, path)
        else:
            assert isinstance(module, DeterministicGraph)
            assert specs == ()
            shutil.copyfile(det, path)

    # All fixture members have the same weights. Reuse the compiled graphs
    # while exercising checkpoint loading, runtime probes and bundle validation.
    monkeypatch.setattr(export_onnx, "export_graph", copy_graph)
    monkeypatch.setattr(hub, "verify_code_identity", lambda *args, **kwargs: None)


@pytest.fixture(scope="module")
def valid_bundle(checkpoints, exported_graphs):
    with pytest.MonkeyPatch.context() as monkeypatch:
        reuse_graphs(exported_graphs, monkeypatch)
        assert export_bundle(checkpoints) == checkpoints / "onnx"
    return checkpoints


@pytest.mark.parametrize("missing", ["bundle", "graph"])
def test_fetch_onnx_tag_repairs_incomplete_cache(
    valid_bundle, tmp_path, monkeypatch, missing
):
    settings = Settings.from_env(
        {
            "MUFU_CHECKPOINT_DIR": str(tmp_path),
            "MUFU_API_KEY": "test",
            "MUFU_MODEL_VERSION": "v1.0.0",
            "MUFU_HF_REPO": "test/mufu",
            "MUFU_RUNTIME": "onnx",
        }
    )
    directory = shutil.copytree(valid_bundle, tmp_path / settings.model_version)
    (directory / "version.json").write_text(
        json.dumps(
            {
                "tag": settings.model_version,
                "base_commit": "a" * 40,
                "ai_tree": "b" * 40,
            }
        )
    )
    bundle = directory / "onnx"
    state = json.loads((bundle / MANIFEST).read_text())
    graph = bundle / state["members"][0]["deterministic"]["path"]
    if missing == "bundle":
        shutil.rmtree(bundle)
    else:
        graph.unlink()

    downloads = []

    def download(repo_id, *, revision, local_dir):
        downloads.append((repo_id, revision, local_dir))
        shutil.copytree(valid_bundle / "onnx", local_dir / "onnx", dirs_exist_ok=True)

    monkeypatch.setattr(hub, "snapshot_download", download)
    assert fetch_version(settings) == directory
    assert graph.is_file()
    assert fetch_version(settings) == directory
    assert downloads == [(settings.hf_repo, settings.model_version, directory)]


def test_export_bundle_replaces_only_after_validation(
    valid_bundle, exported_graphs, tmp_path, monkeypatch
):
    reuse_graphs(exported_graphs, monkeypatch)
    directory = shutil.copytree(valid_bundle, tmp_path / "checkpoints")
    destination = directory / "onnx"
    original = load_bundle(directory)
    assert [member["seed"] for member in original["members"]] == list(SEEDS)
    assert original["run_id"] == "mufu_test"
    old_file = destination / "old-file"
    old_file.touch()
    validate = export_onnx.load_bundle

    def reject_stage(checkpoint_dir, model_name, *, bundle_dir):
        assert bundle_dir != destination
        assert old_file.is_file()
        assert validate(checkpoint_dir, model_name, bundle_dir=bundle_dir) == original
        raise ValueError("rejected staged bundle")

    with monkeypatch.context() as stage_patch:
        stage_patch.setattr(export_onnx, "load_bundle", reject_stage)
        with pytest.raises(ValueError, match="rejected staged bundle"):
            export_bundle(directory)
    assert old_file.exists()
    assert not list(directory.glob(".onnx-*"))

    assert export_bundle(directory) == destination
    assert not old_file.exists()
    assert load_bundle(directory) == original
    assert not list(directory.glob(".onnx-*"))


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("wrong_hash", "ONNX graph hash mismatch"),
        ("escaped_path", "unexpected ONNX graph path"),
        ("duplicate_seed", "expected five ordered ONNX members"),
        ("external_data", "external tensor data is forbidden"),
        ("wrong_opset", "mismatched ONNX opset"),
        ("wrong_schema", "incompatible ONNX bundle metadata"),
        ("wrong_provenance", "incompatible ONNX bundle metadata"),
        ("wrong_source", "ONNX checkpoint binding mismatch"),
        ("wrong_ensemble", "ensemble sidecar hash mismatch"),
        ("wrong_mask", "invalid MC mask or tensor signature"),
        ("wrong_dropout", "MC mask rates differ from ensemble calibration"),
        ("extra_file", "unexpected files in ONNX bundle"),
        ("wrong_dtype", "invalid tensor type"),
        ("wrong_dimension", "invalid dimension"),
    ],
)
def test_load_bundle_rejects_invalid_artifacts(valid_bundle, tmp_path, defect, message):
    bundle = shutil.copytree(valid_bundle / "onnx", tmp_path / "onnx")
    state = json.loads((bundle / MANIFEST).read_text())
    entry = state["members"][0]["deterministic"]
    graph = bundle / entry["path"]
    if defect == "missing_graph":
        graph.unlink()
    elif defect == "wrong_hash":
        entry["raw_sha256"] = "0" * 64
    elif defect == "escaped_path":
        entry["path"] = f"../{graph.name}"
    elif defect == "duplicate_seed":
        state["members"][1] = state["members"][0]
    elif defect == "wrong_schema":
        state["schema_version"] += 1
    elif defect == "wrong_provenance":
        state["training_provenance"]["split_id"] = "other"
    elif defect == "wrong_source":
        state["members"][0]["source_raw_sha256"] = "0" * 64
    elif defect == "wrong_ensemble":
        state["ensemble_raw_sha256"] = "0" * 64
    elif defect == "wrong_mask":
        state["masks"][0]["width"] = 0
    elif defect == "wrong_dropout":
        state["masks"][0]["dropout_rate"] = 0.9
        state["signatures"] = signatures(state["masks"])
    elif defect == "extra_file":
        (bundle / "unexpected").touch()
    else:
        model = onnx.load(graph)
        if defect == "external_data":
            tensor = next(t for t in model.graph.initializer if t.raw_data)
            onnx.external_data_helper.set_external_data(tensor, "weights.bin")
            tensor.ClearField("raw_data")
        elif defect == "wrong_opset":
            next(op for op in model.opset_import if op.domain == "").version = 20
        elif defect == "wrong_dtype":
            model.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.INT64
        else:
            model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 1
        onnx.save(model, graph)
        entry["raw_sha256"] = raw_sha256(graph)
    write_manifest(bundle, state)
    with pytest.raises(ValueError, match=message):
        load_bundle(valid_bundle, bundle_dir=bundle)


@pytest.mark.parametrize(
    ("defect", "error", "message"),
    [
        ("missing", FileNotFoundError, "missing ONNX graph"),
        ("symlink", ValueError, "unsafe ONNX graph symlink"),
        ("dangling_symlink", ValueError, "unsafe ONNX graph symlink"),
        ("directory", ValueError, "ONNX graph is not a regular file"),
    ],
)
def test_load_bundle_rejects_invalid_graph_paths(
    valid_bundle, tmp_path, defect, error, message
):
    bundle = shutil.copytree(valid_bundle / "onnx", tmp_path / "onnx")
    state = json.loads((bundle / MANIFEST).read_text())
    graph = bundle / state["members"][0]["deterministic"]["path"]
    graph.unlink()
    if defect == "symlink":
        graph.symlink_to(valid_bundle / "onnx" / graph.name)
    elif defect == "dangling_symlink":
        graph.symlink_to(tmp_path / "absent.onnx")
    elif defect == "directory":
        graph.mkdir()

    with pytest.raises(error, match=message):
        load_bundle(valid_bundle, bundle_dir=bundle)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("seed", "incorrect seed or frozen encoder identity"),
        ("encoder", "incorrect seed or frozen encoder identity"),
        ("tox", "missing full tox state or calibration"),
        ("calibration", "missing full tox state or calibration"),
        ("nonfinite", "nonfinite calibration parameter: active_scale"),
    ],
)
def test_export_member_rejects_invalid_checkpoint(
    checkpoints, tmp_path, defect, message
):
    path = tmp_path / "mufu_seed_0.pt"
    checkpoint = torch.load(checkpoints / path.name, weights_only=True)
    if defect == "seed":
        checkpoint["seed"] = 1
    elif defect == "encoder":
        checkpoint["params"]["smiles_freeze"] = False
    elif defect == "tox":
        del checkpoint["family_states"]["tox"]
    elif defect == "calibration":
        del checkpoint["calibration"]
    else:
        checkpoint["calibration"]["active_scale"][0] = torch.inf
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match=message):
        export_member(path, tmp_path, 0, opset=18, expanded_gine=False)
    assert list(tmp_path.iterdir()) == [path]
