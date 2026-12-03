"""Check point predictions, validation intervals, and the HTTP contract."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from rdkit import Chem
from torch.utils.data import DataLoader

from baseline.benchmark import (
    COMBINED_CSV_PATH,
    load_benchmark_split,
    resolve_run_dir,
    split_sha256,
)
from baseline.results import file_sha256
from encoders.smiles_encoder import SmilesEncoder
from mufu.contract import ACTIVE_COLUMNS, PIC50_COLUMNS, TOX_COLUMNS
from mufu.data.dataset import MuFuDataset, collate, split_datasets
from mufu.ensemble import (
    average_predictions,
    load_ensemble_params,
    load_members,
    member_paths,
    predict_with_ensemble_intervals,
)
from mufu.mc_dropout import empirical_coverage
from mufu.onnx_bundle import SEEDS, load_bundle, raw_sha256, training_provenance
from mufu.onnx_runtime import OnnxRuntime, flatten, mc_draws, validate_mc_spread
from mufu.train import predict
from mufu_server.app import create_app
from mufu_server.config import Settings
from mufu_server.infer import MC_SEED, OnnxPredictor

FIXED = (
    "C",
    "[Na+]",
    "C.C",
    "CCO",
    "OCC",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "N[C@@H](C)C(=O)O",
)
COLUMNS = (*PIC50_COLUMNS, *ACTIVE_COLUMNS, *TOX_COLUMNS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def probes(smiles):
    dataset = MuFuDataset(
        pd.DataFrame({"smiles": smiles, **dict.fromkeys(COLUMNS, np.nan)})
    )
    require(len(dataset) == len(smiles), "a fixed parity probe failed featurization")
    return dataset


def point_parity(dataset, members, runtime):
    worst = {}
    for size in (1, 8, 17, 64):
        torch_preds = [
            predict(
                m.model,
                dataset,
                batch_size=size,
                family_states=m.family_states,
                calibration=m.calibration,
            )
            for m in members
        ]
        onnx_preds = runtime.predict_members(dataset, batch_size=size)
        torch_preds.append(average_predictions(torch_preds))
        onnx_preds.append(average_predictions(onnx_preds))
        for label, expected, actual in zip(
            (*SEEDS, "ensemble"), torch_preds, onnx_preds
        ):
            require(
                actual["smiles"] == expected["smiles"], "prediction row order differs"
            )
            for col in COLUMNS:
                errors = np.abs(actual[col] - expected[col])
                require(
                    np.isfinite(errors).all(), f"nonfinite predictions: {label}, {col}"
                )
                row = int(np.argmax(errors))
                group = "pIC50" if col in PIC50_COLUMNS else "probability"
                measurement = (
                    float(errors[row]),
                    label,
                    col,
                    dataset.smiles[row],
                    size,
                )
                if group not in worst or measurement[0] > worst[group][0]:
                    worst[group] = measurement
    failures = []
    for group, limit in (("pIC50", 1e-4), ("probability", 1e-5)):
        error, label, col, smiles, size = worst[group]
        print(
            f"{group} max abs={error:.9g} seed={label} column={col} SMILES={smiles} "
            f"batch_size={size} limit={limit:g}",
            flush=True,
        )
        if error > limit:
            failures.append(group)
    require(not failures, f"point parity failed for {failures}")


def mc_probe(runtime):
    dataset = probes(FIXED)
    batch = next(iter(DataLoader(dataset, batch_size=len(dataset), collate_fn=collate)))
    inputs = flatten(runtime.encoder, batch)
    for seed, (_, graph) in zip(SEEDS, runtime.sessions):
        draws = mc_draws(
            graph, inputs, runtime.masks, np.random.default_rng(MC_SEED), 50
        )
        validate_mc_spread(draws)
        print(f"seed {seed} probe MC mean spreads {draws.std(0, ddof=1).mean(0)}")
    first = runtime.predict_dataset(dataset)
    runtime.predict_dataset(probes(["CCC"]))
    again = runtime.predict_dataset(dataset)
    require(
        all(np.array_equal(first[key], again[key]) for key in first),
        "ONNX request does not repeat exactly",
    )


def interval_parity(dataset, members, params, runtime):
    conformal = params.conformal
    require(conformal.n_samples == 50, "expected T=50 in the saved ensemble sidecar")
    print(f"val_calib rows={len(dataset)} batch_size=64 T=50", flush=True)
    expected = predict_with_ensemble_intervals(members, dataset, params, batch_size=64)
    actual = runtime.predict_dataset(dataset, batch_size=64)
    failures = []
    for preds in (expected, actual):
        require(preds["smiles"] == list(dataset.smiles), "interval row order differs")
        for j, col in enumerate(PIC50_COLUMNS):
            valid = dataset.masks["mask_bio"][:, j].numpy()
            center = preds[col][valid]
            for pct in (90, 95):
                lo, hi = (preds[f"{col}_{end}{pct}"][valid] for end in ("lo", "hi"))
                require(
                    np.isfinite([center, lo, hi]).all()
                    and ((lo <= center) & (center <= hi)).all(),
                    f"invalid labeled intervals for {col} {pct}%",
                )
    rows1 = empirical_coverage(expected, dataset, (0.90, 0.95))
    rows2 = empirical_coverage(actual, dataset, (0.90, 0.95))
    for before, after in zip(rows1.itertuples(), rows2.itertuples()):
        coverage_delta = abs(before.empirical - after.empirical)
        width_delta = abs(after.mean_width / before.mean_width - 1)
        name = f"{before.target} {before.nominal:.0%}"
        print(
            f"{name} n={before.n} coverage torch={before.empirical:.6f} "
            f"onnx={after.empirical:.6f} delta={coverage_delta:.6f} "
            f"width torch={before.mean_width:.6f} onnx={after.mean_width:.6f} "
            f"relative_delta={width_delta:.3%}",
            flush=True,
        )
        if coverage_delta > max(0.02, 1 / before.n) or width_delta > 0.03:
            failures.append(name)
    require(not failures, f"interval parity failed for {failures}")


def http_contract(directory, tag):
    contract = {}
    for mode in ("pytorch", "onnx", "auto"):
        settings = Settings.from_env(
            {
                "MUFU_CHECKPOINT_DIR": str(directory),
                "MUFU_API_KEY": "parity-probe",
                "MUFU_MODEL_VERSION": tag,
                "MUFU_RUNTIME": mode,
                "MUFU_DEVICE": "cpu",
            }
        )
        app = create_app(settings)
        with TestClient(app, headers={"X-API-Key": settings.api_key}) as client:
            require(
                app.state.loaded.wait(timeout=120), f"{mode} model startup timed out"
            )
            require(
                app.state.load_error is None, f"{mode} startup: {app.state.load_error}"
            )
            if mode == "auto":
                require(
                    isinstance(app.state.predictor, OnnxPredictor),
                    "auto did not select OnnxPredictor",
                )
            require(
                client.get("/health").json()
                == {"status": "ready", "model_version": tag},
                f"{mode} health response changed",
            )

            def post(route, smiles, status=200, *, mode=mode):
                response = client.post(route, json={"smiles": smiles})
                require(
                    response.status_code == status,
                    f"{mode} {route}: expected {status}, got {response.text}",
                )
                return response.json()

            start = perf_counter()
            canonical = post("/predict", "OCC")
            single_ms = (perf_counter() - start) * 1000
            # Featurization preserves the input atom order in the graph, so the
            # MC interval can differ between aliases of the same canonical SMILES.
            require(
                canonical["smiles"] == post("/predict", "CCO")["smiles"] == "CCO",
                f"{mode} canonical SMILES mismatch",
            )
            post("/predict", "not-smiles", 422)
            mixed = [
                "C",
                "CCO",
                " ",
                "[Na+]",
                "not-smiles",
                "CCO",
                "C.C",
                "c1ccccc1",
            ] * 4
            start = perf_counter()
            batch = post("/predict/batch", mixed)
            batch_ms = (perf_counter() - start) * 1000
            invalid = [i for i, s in enumerate(mixed) if s in (" ", "not-smiles")]
            require(
                [e["index"] for e in batch["errors"]] == invalid
                and [i for i, r in enumerate(batch["results"]) if r is None] == invalid
                and len(batch["results"]) == 32,
                f"{mode} mixed batch row mapping",
            )
            require(
                batch["results"][1]["smiles"] == batch["results"][5]["smiles"] == "CCO",
                f"{mode} repeated molecules lost",
            )
            all_invalid = post("/predict/batch", [" ", "not-smiles"])
            require(
                all_invalid["results"] == [None, None]
                and [e["index"] for e in all_invalid["errors"]] == [0, 1],
                f"{mode} all-invalid response",
            )
            post("/predict/batch", [], 422)
            post("/predict/batch", ["C"] * 33, 422)
            post("/predict/batch", ["CCN", "C"])
            require(
                post("/predict/batch", mixed) == batch
                and post("/predict", "OCC") == canonical,
                f"{mode} requests failed exact replay",
            )
            contract[mode] = canonical, batch
            print(
                f"{mode} HTTP passed; single={single_ms:.1f} ms "
                f"mixed batch (32)={batch_ms:.1f} ms",
                flush=True,
            )
    left, right = contract["pytorch"], contract["onnx"]
    require(left[1]["errors"] == right[1]["errors"], "HTTP error contract differs")
    for torch_row, onnx_row in zip(
        [left[0], *left[1]["results"]], [right[0], *right[1]["results"]]
    ):
        if torch_row is None:
            require(onnx_row is None, "HTTP null placement differs")
            continue
        for key in torch_row.keys() - {"bioactivity", "toxicity"}:
            require(torch_row[key] == onnx_row[key], f"HTTP field {key} differs")
        for target, bio in torch_row["bioactivity"].items():
            other = onnx_row["bioactivity"][target]
            require(
                abs(bio["pic50"] - other["pic50"]) <= 1e-4
                and abs(bio["p_active"] - other["p_active"]) <= 1e-5,
                f"HTTP bioactivity point parity failed for {target}",
            )
        require(
            all(
                abs(p - onnx_row["toxicity"][col]) <= 1e-5
                for col, p in torch_row["toxicity"].items()
            ),
            "HTTP toxicity parity failed",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    directory = (args.run_dir or resolve_run_dir()) / "checkpoints"
    bundle = load_bundle(directory)
    run_id, provenance = training_provenance(directory)
    frame = load_benchmark_split(split_id="default")
    require(
        provenance["split_id"] == "default"
        and provenance["split_sha256"] == split_sha256(frame)
        and provenance["data_sha256"] == file_sha256(COMBINED_CSV_PATH),
        "bundle provenance does not match the local default benchmark",
    )
    print(
        f"{run_id} data={provenance['data_sha256']} split={provenance['split_sha256']} "
        f"manifest sha256={raw_sha256(directory / 'onnx' / 'manifest.json')}",
        flush=True,
    )
    canonical = set()
    for smiles in frame["smiles"]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None and mol.GetNumAtoms():
            canonical.add(Chem.MolToSmiles(mol))
    require(len(canonical) >= 64, "fewer than 64 valid distinct benchmark molecules")
    dataset = probes((*FIXED, *sorted(canonical)[:64]))
    print(f"point parity probe SMILES rows={len(dataset)}", flush=True)
    encoder = SmilesEncoder(freeze=True)
    paths = member_paths(directory, "mufu", SEEDS)
    members = load_members(paths, encoder)
    params = load_ensemble_params(paths, directory, "mufu")
    onnx_encoder = SmilesEncoder(freeze=True, cache_embeddings=False)
    runtime = OnnxRuntime(directory, bundle, params, onnx_encoder, mc_seed=MC_SEED)
    point_parity(dataset, members, runtime)
    mc_probe(runtime)
    interval_parity(split_datasets(frame)["val_calib"], members, params, runtime)
    http_contract(directory, run_id)


if __name__ == "__main__":
    main()
