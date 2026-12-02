"""Export the calibrated MuFu trunks and their single-draw MC graphs."""

import ctypes
import errno
import subprocess
import sys
import tempfile
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch_geometric.nn import global_add_pool

from mufu.contract import MODALITIES
from mufu.experiment import load_mufu_checkpoint
from mufu.hub import load_version
from mufu.mc_dropout import StochasticMuFu
from mufu.onnx_bundle import (
    BASE_INPUTS,
    ENCODER,
    MC_OUTPUT,
    OUTPUTS,
    SCHEMA_VERSION,
    SEEDS,
    SESSION,
    graph_name,
    load_bundle,
    raw_sha256,
    signatures,
    training_provenance,
    write_manifest,
)
from mufu.onnx_runtime import mc_draws, session, validate_mc_spread
from mufu.train import load_non_smiles_state


class EmbeddingInput(nn.Module):
    # Checkpoints exclude the frozen weights. Export never needs to fetch them.
    out_dim = BASE_INPUTS["embedding"][-1]


def mask_spec(model) -> list[dict]:
    fp = model.fingerprint_encoder.net
    graph = model.graph_encoder
    sites = [
        ("B", fp[i - 3].out_features, layer.p)
        for i, layer in enumerate(fp)
        if isinstance(layer, nn.Dropout)
    ]
    sites += [
        ("N", conv.nn[2].out_features, graph.mp_dropout.p) for conv in graph.mp_layers
    ]
    head = model.regression_head.head
    sites.append(("B", head[1].in_features, head[0].p))
    return [
        {"name": f"keep_{i}", "axis": axis, "width": width, "dropout_rate": p}
        for i, (axis, width, p) in enumerate(sites)
    ]


def _masked(value, keep, p):
    return value * keep / (1 - p)


class Trunk(nn.Module):
    def __init__(self, model, *, expanded_gine=False):
        super().__init__()
        for name in ("fingerprint_encoder", "graph_encoder", "projection", "fusion"):
            setattr(self, name, getattr(model, name))
        self.expanded_gine = expanded_gine

    def forward(
        self, embedding, fingerprint, x, edge_index, edge_attr, batch, masks=()
    ):
        fp = fingerprint
        mask_index = 0
        for layer in self.fingerprint_encoder.net:
            if masks and isinstance(layer, nn.Dropout):
                fp = _masked(fp, masks[mask_index], layer.p)
                mask_index += 1
            else:
                fp = layer(fp)

        graph = self.graph_encoder
        for conv in graph.mp_layers:
            if self.expanded_gine:
                src, dst = edge_index.unbind()
                message = (x[src] + conv.lin(edge_attr)).relu()
                summed = torch.zeros_like(x).scatter_add(
                    0, dst[:, None].expand_as(message), message
                )
                x = conv.nn(summed + (1 + conv.eps) * x)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            if masks:
                x = _masked(x, masks[mask_index], graph.mp_dropout.p)
                mask_index += 1
        graph_embedding = graph.pool_norm(
            global_add_pool(x, batch, size=fingerprint.shape[0])
        )
        embeddings = {"smiles": embedding, "fingerprint": fp, "graph": graph_embedding}
        # The eager wrappers use len(tensor) for input checks, which specializes B.
        projected = [self.projection.layers[m](embeddings[m]) for m in MODALITIES]
        return self.fusion.block(torch.cat(projected, dim=1))


class DeterministicGraph(nn.Module):
    def __init__(self, bio, tox, calibration, *, expanded_gine=False):
        super().__init__()
        self.bio = Trunk(bio, expanded_gine=expanded_gine)
        self.tox = Trunk(tox, expanded_gine=expanded_gine)
        self.regression_head = bio.regression_head
        self.classification_head = bio.classification_head
        self.toxicity_head = tox.toxicity_head
        for name, tensor in calibration.state_dict().items():
            if not tensor.isfinite().all():
                raise ValueError(f"nonfinite calibration parameter: {name}")
            self.register_buffer(name, tensor)

    def forward(self, embedding, fingerprint, x, edge_index, edge_attr, batch):
        args = (embedding, fingerprint, x, edge_index, edge_attr, batch)
        bio_latent = self.bio(*args)
        active = self.classification_head(bio_latent)
        tox = self.toxicity_head(self.tox(*args))
        return (
            self.regression_head(bio_latent),
            torch.sigmoid(active * self.active_scale + self.active_shift),
            torch.sigmoid(tox * self.tox_scale + self.tox_shift),
        )


class MonteCarloGraph(nn.Module):
    def __init__(self, bio, *, expanded_gine=False):
        super().__init__()
        self.bio = Trunk(bio, expanded_gine=expanded_gine)
        self.head = bio.regression_head.head

    def forward(self, embedding, fingerprint, x, edge_index, edge_attr, batch, masks):
        latent = self.bio(
            embedding, fingerprint, x, edge_index, edge_attr, batch, masks
        )
        return self.head[1](_masked(latent, masks[-1], self.head[0].p))


def _example_inputs():
    return (
        torch.zeros(3, BASE_INPUTS["embedding"][-1]),
        torch.zeros(3, BASE_INPUTS["fingerprint"][-1]),
        torch.zeros(7, BASE_INPUTS["x"][-1]),
        torch.tensor([[0, 1, 3, 4, 5, 6, 4, 5], [1, 0, 4, 3, 4, 5, 5, 6]]),
        torch.zeros(8, BASE_INPUTS["edge_attr"][-1]),
        torch.tensor([0, 0, 1, 2, 2, 2, 2]),
    )


def export_graph(module, path: Path, opset: int, masks=()) -> None:
    tensors = _example_inputs()
    b, n, e = (
        torch.export.Dim(name, min=lower)
        for name, lower in (("B", 1), ("N", 1), ("E", 0))
    )
    shapes = ({0: b}, {0: b}, {0: n}, {1: e}, {0: e}, {0: n})
    mask_names = [m["name"] for m in masks]
    if masks:
        axes = {"B": (b, tensors[0].shape[0]), "N": (n, tensors[2].shape[0])}
        tensors += (
            tuple(
                torch.ones(axes[m["axis"]][1], m["width"], dtype=torch.bool)
                for m in masks
            ),
        )
        shapes += (tuple({0: axes[m["axis"]][0]} for m in masks),)
    with torch.no_grad():
        torch.onnx.export(
            module.eval(),
            tensors,
            path,
            dynamo=True,
            opset_version=opset,
            dynamic_shapes=shapes,
            external_data=False,
            input_names=[*BASE_INPUTS, *mask_names],
            output_names=[MC_OUTPUT] if masks else list(OUTPUTS),
        )
    onnx.checker.check_model(str(path), full_check=True)


def _probe_member(directory: Path, entry: dict, deterministic, masks) -> None:
    embedding, fingerprint, x, edge_index, edge_attr, batch = _example_inputs()
    generator = torch.Generator().manual_seed(0)
    embedding = torch.randn(embedding.shape, generator=generator)
    x = torch.randn(x.shape, generator=generator)
    mixed = (embedding, fingerprint, x, edge_index, edge_attr, batch)
    zero_edges = (
        embedding[:1],
        fingerprint[:1],
        x[:1],
        edge_index[:, :0],
        edge_attr[:0],
        batch[:1],
    )
    det = session(directory / entry["deterministic"]["path"])
    mc = session(directory / entry["mc"]["path"])
    for tensors in (mixed, zero_edges):
        inputs = {name: tensor.numpy() for name, tensor in zip(BASE_INPUTS, tensors)}
        with torch.no_grad():
            expected = deterministic(*tensors)
        actual = det.run(list(OUTPUTS), inputs)
        for name, got, want in zip(OUTPUTS, actual, expected):
            np.testing.assert_allclose(
                got,
                want.numpy(),
                rtol=0,
                atol=1e-4 if name == "pic50" else 1e-5,
                equal_nan=False,
            )
        validate_mc_spread(mc_draws(mc, inputs, masks, np.random.default_rng(0), 50))


def export_member(source, directory, seed, *, opset, expanded_gine):
    bio, meta = load_mufu_checkpoint(source, EmbeddingInput())
    checkpoint = meta["checkpoint"]
    params = checkpoint.get("params", {})
    if (
        checkpoint.get("seed") != seed
        or params.get("smiles_encoder") != f"{ENCODER['model']}@{ENCODER['revision']}"
        or params.get("smiles_freeze") is not True
    ):
        raise ValueError(f"{source.name}: incorrect seed or frozen encoder identity")
    tox_state = (meta["family_states"] or {}).get("tox")
    if not tox_state or meta["calibration"] is None:
        raise ValueError(f"{source.name}: missing full tox state or calibration")
    tox = deepcopy(bio)
    load_non_smiles_state(tox, tox_state)
    masks = mask_spec(bio)
    entry = {
        "seed": seed,
        "source": source.name,
        "source_raw_sha256": raw_sha256(source),
        "dropout_rates": list(StochasticMuFu(bio).dropout_rates),
    }
    deterministic = DeterministicGraph(
        bio,
        tox,
        meta["calibration"],
        expanded_gine=expanded_gine,
    )
    for kind, graph, specs in (
        ("deterministic", deterministic, ()),
        ("mc", MonteCarloGraph(bio, expanded_gine=expanded_gine), masks),
    ):
        name = graph_name(seed, kind)
        path = directory / name
        export_graph(graph, path, opset, specs)
        entry[kind] = {"path": name, "raw_sha256": raw_sha256(path)}
    _probe_member(directory, entry, deterministic, masks)
    return entry, masks


def _replace_bundle(stage: Path, destination: Path) -> None:
    if not destination.exists():
        stage.rename(destination)
        return
    # POSIX rename cannot replace a nonempty directory. Swap both names atomically
    # and let the temporary directory clean up the previous bundle.
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = bytes(stage), bytes(destination)
    if sys.platform == "darwin":
        result = libc.renamex_np(src, dst, 2)  # RENAME_SWAP
    elif sys.platform == "linux":
        result = libc.renameat2(-100, src, -100, dst, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError(errno.ENOTSUP, "atomic ONNX bundle replacement unavailable")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, f"atomic ONNX bundle replacement failed: {destination}")


def export_bundle(
    checkpoint_dir: Path,
    model_name="mufu",
    *,
    opset=18,
    expanded_gine=False,
) -> Path:
    version_info = load_version(
        checkpoint_dir,
        model_name,
        verify_git=True,
        include_onnx=False,
    )
    run_id, provenance = training_provenance(checkpoint_dir)
    destination = checkpoint_dir / "onnx"
    with tempfile.TemporaryDirectory(prefix=".onnx-", dir=checkpoint_dir) as tmp:
        stage = Path(tmp) / "onnx"
        stage.mkdir()
        members = []
        masks = None
        for seed, ckpt in zip(SEEDS, version_info.files):
            member, member_masks = export_member(
                ckpt, stage, seed, opset=opset, expanded_gine=expanded_gine
            )
            if masks is not None and masks != member_masks:
                raise ValueError("ONNX members have different MC mask signatures")
            masks = member_masks
            members.append(member)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "model_name": model_name,
            "run_id": run_id,
            "training_provenance": provenance,
            "export": {
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).parent,
                    text=True,
                ).strip(),
                "exporter_raw_sha256": raw_sha256(Path(__file__)),
                "versions": {
                    name: version(name)
                    for name in (
                        "torch",
                        "torch-geometric",
                        "numpy",
                        "onnx",
                        "onnxscript",
                        "onnxruntime",
                        "transformers",
                        "rdkit",
                    )
                },
                "expanded_gine": expanded_gine,
            },
            "opset": opset,
            "encoder": ENCODER,
            "session": SESSION,
            "mc_mode": "explicit_masks",
            "masks": masks,
            "signatures": signatures(masks),
            "members": members,
            "ensemble_raw_sha256": raw_sha256(version_info.files[-2]),
        }
        write_manifest(stage, manifest)
        load_bundle(checkpoint_dir, model_name, bundle_dir=stage)
        _replace_bundle(stage, destination)
    return destination
