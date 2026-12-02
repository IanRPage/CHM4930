"""Manifest and integrity checks for the five-member ONNX bundle."""

import hashlib
import json
from pathlib import Path

from encoders.smiles_encoder import DEFAULT_MODEL_NAME, DEFAULT_REVISION
from featurize.fingerprint import FINGERPRINT_BITS
from featurize.graph import EDGE_FEATURE_DIM, NODE_FEATURE_DIM
from mufu.contract import ACTIVE_COLUMNS, PIC50_COLUMNS, TOX_COLUMNS
from mufu.ensemble import load_ensemble_params, member_paths, sidecar_path
from mufu.mc_dropout import load_conformal

SCHEMA_VERSION = 1
SEEDS = tuple(range(5))
MANIFEST = "manifest.json"
ENCODER = {"model": DEFAULT_MODEL_NAME, "revision": DEFAULT_REVISION, "freeze": True}
SESSION = {"provider": "CPUExecutionProvider", "intra_op_num_threads": 1}
BASE_INPUTS = {
    "embedding": ["float32", "B", 768],
    "fingerprint": ["float32", "B", FINGERPRINT_BITS],
    "x": ["float32", "N", NODE_FEATURE_DIM],
    "edge_index": ["int64", 2, "E"],
    "edge_attr": ["float32", "E", EDGE_FEATURE_DIM],
    "batch": ["int64", "N"],
}
OUTPUTS = {
    "pic50": PIC50_COLUMNS,
    "active_prob": ACTIVE_COLUMNS,
    "tox_prob": TOX_COLUMNS,
}
MC_OUTPUT = "pic50_sample"


def raw_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signatures(masks: list[dict]) -> dict:
    return {
        "inputs": BASE_INPUTS,
        "outputs": {
            name: {"tensor": ["float32", "B", len(cols)], "columns": list(cols)}
            for name, cols in OUTPUTS.items()
        },
        "mc_inputs": {
            **BASE_INPUTS,
            **{m["name"]: ["bool", m["axis"], m["width"]] for m in masks},
        },
        "mc_outputs": {
            MC_OUTPUT: {
                "tensor": ["float32", "B", len(PIC50_COLUMNS)],
                "columns": list(PIC50_COLUMNS),
            }
        },
    }


def graph_name(seed: int, kind: str) -> str:
    return f"seed_{seed}_{kind}.onnx"


def training_provenance(checkpoint_dir: Path) -> tuple[str, dict]:
    for path in (checkpoint_dir / "run.json", checkpoint_dir.parent / "run.json"):
        if path.is_file():
            state = json.loads(path.read_text())
            return state["run_id"], {
                key: state.get(key, "")
                for key in (
                    "base_commit",
                    "ai_tree",
                    "patch_sha256",
                    "data_sha256",
                    "split_id",
                    "split_sha256",
                )
            }
    raise FileNotFoundError(f"missing run.json for ONNX bundle in {checkpoint_dir}")


def _tensors(message):
    import onnx

    if isinstance(message, onnx.TensorProto):
        yield message
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else (value,):
                yield from _tensors(child)


def check_graph(path: Path, inputs: dict, outputs: dict, opset: int) -> None:
    import onnx

    model = onnx.load(path, load_external_data=False)
    if any(
        t.external_data or t.data_location == onnx.TensorProto.EXTERNAL
        for t in _tensors(model)
    ):
        raise ValueError(f"{path.name}: external tensor data is forbidden")
    if [o.version for o in model.opset_import if o.domain == ""] != [opset]:
        raise ValueError(f"{path.name}: mismatched ONNX opset")
    types = {
        "float32": onnx.TensorProto.FLOAT,
        "int64": onnx.TensorProto.INT64,
        "bool": onnx.TensorProto.BOOL,
    }
    dynamic = {}
    for values, expected in (
        (model.graph.input, inputs),
        (model.graph.output, {k: v["tensor"] for k, v in outputs.items()}),
    ):
        if {v.name for v in values} != set(expected):
            raise ValueError(f"{path.name}: mismatched ONNX input or output names")
        for value in values:
            dtype, *dims = expected[value.name]
            tensor = value.type.tensor_type
            if tensor.elem_type != types[dtype] or len(tensor.shape.dim) != len(dims):
                raise ValueError(f"{path.name}: invalid tensor type for {value.name}")
            for actual, dim in zip(tensor.shape.dim, dims):
                if isinstance(dim, int):
                    valid = actual.HasField("dim_value") and actual.dim_value == dim
                else:
                    valid = (
                        actual.dim_param != ""
                        and dynamic.setdefault(dim, actual.dim_param)
                        == actual.dim_param
                    )
                if not valid:
                    raise ValueError(f"{path.name}: invalid dimension for {value.name}")
    if len(set(dynamic.values())) != len(dynamic):
        raise ValueError(
            f"{path.name}: batch, node and edge dimensions must be independent"
        )


def write_manifest(directory: Path, manifest: dict) -> None:
    (directory / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")


def load_bundle(
    checkpoint_dir: Path,
    model_name: str = "mufu",
    *,
    bundle_dir: Path | None = None,
) -> dict:
    directory = bundle_dir or checkpoint_dir / "onnx"
    path = directory / MANIFEST
    if directory.is_symlink() or path.is_symlink():
        raise ValueError(f"symlink in ONNX bundle path: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"missing ONNX bundle manifest: {path}")
    state = json.loads(path.read_text())
    run_id, provenance = training_provenance(checkpoint_dir)
    if (
        state["schema_version"] != SCHEMA_VERSION
        or state["model_name"] != model_name
        or state["run_id"] != run_id
        or state["training_provenance"] != provenance
        or state["encoder"] != ENCODER
        or state["opset"] not in (18, 20)
        or state["mc_mode"] != "explicit_masks"
        or state["session"] != SESSION
    ):
        raise ValueError(f"{path}: incompatible ONNX bundle metadata")

    paths = member_paths(checkpoint_dir, model_name, SEEDS)
    params = load_ensemble_params(paths, checkpoint_dir, model_name)
    if state["ensemble_raw_sha256"] != raw_sha256(
        sidecar_path(checkpoint_dir, model_name)
    ):
        raise ValueError("ONNX bundle ensemble sidecar hash mismatch")
    masks = state["masks"]
    if (
        [m["name"] for m in masks] != [f"keep_{i}" for i in range(len(masks))]
        or any(
            m["axis"] not in ("B", "N")
            or type(m["width"]) is not int
            or m["width"] <= 0
            or not 0 <= m["dropout_rate"] < 1
            for m in masks
        )
        or state["signatures"] != signatures(masks)
    ):
        raise ValueError(f"{path}: invalid MC mask or tensor signature")
    rates = list(params.conformal.dropout_rates)
    # StochasticMuFu lists the shared graph dropout once. The mask signature lists
    # a separate mask for each call to it.
    graph_rates = [m["dropout_rate"] for m in masks if m["axis"] == "N"]
    batch_rates = [m["dropout_rate"] for m in masks if m["axis"] == "B"]
    if (
        not graph_rates
        or not batch_rates
        or len(set(graph_rates)) != 1
        or batch_rates[:-1] + graph_rates[:1] + batch_rates[-1:] != rates
    ):
        raise ValueError(f"{path}: MC mask rates differ from ensemble calibration")
    if [m["seed"] for m in state["members"]] != list(SEEDS):
        raise ValueError(f"{path}: expected five ordered ONNX members")

    listed = {MANIFEST}
    for member, source in zip(state["members"], paths):
        if (
            member["source"] != source.name
            or member["source_raw_sha256"] != raw_sha256(source)
            or member["dropout_rates"] != rates
            or list(load_conformal(source).dropout_rates) != rates
        ):
            raise ValueError(f"{source.name}: ONNX checkpoint binding mismatch")
        for kind in ("deterministic", "mc"):
            entry = member[kind]
            name = graph_name(member["seed"], kind)
            if entry["path"] != name:
                raise ValueError(
                    f"{path}: unexpected ONNX graph path {entry['path']!r}"
                )
            graph = directory / name
            if graph.is_symlink():
                raise ValueError(f"unsafe ONNX graph symlink: {graph}")
            if not graph.exists():
                raise FileNotFoundError(f"missing ONNX graph: {graph}")
            if not graph.is_file():
                raise ValueError(f"ONNX graph is not a regular file: {graph}")
            if entry["raw_sha256"] != raw_sha256(graph):
                raise ValueError(f"{graph.name}: ONNX graph hash mismatch")
            prefix = "mc_" if kind == "mc" else ""
            check_graph(
                graph,
                state["signatures"][prefix + "inputs"],
                state["signatures"][prefix + "outputs"],
                state["opset"],
            )
            listed.add(name)
    if {entry.name for entry in directory.iterdir()} != listed:
        raise ValueError(f"{directory}: unexpected files in ONNX bundle")
    return state


def bundle_files(directory: Path, state: dict) -> list[tuple[str, Path]]:
    names = [MANIFEST] + [
        m[kind]["path"] for m in state["members"] for kind in ("deterministic", "mc")
    ]
    return [(f"onnx/{name}", directory / "onnx" / name) for name in names]
