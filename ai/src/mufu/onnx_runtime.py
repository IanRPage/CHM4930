"""CPU ONNX inference using the frozen PyTorch SMILES encoder."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from mufu.contract import PIC50_COLUMNS
from mufu.data.dataset import MuFuDataset, collate
from mufu.ensemble import EnsembleParams, average_predictions, combined_sigma
from mufu.onnx_bundle import BASE_INPUTS, MC_OUTPUT, OUTPUTS, SESSION


def session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = SESSION["intra_op_num_threads"]
    return ort.InferenceSession(str(path), options, providers=[SESSION["provider"]])


def flatten(encoder, batch: dict) -> dict[str, np.ndarray]:
    graph = batch["graph"]
    with torch.inference_mode():
        embedding = encoder(batch["smiles"])
    return {
        name: tensor.detach().cpu().contiguous().numpy()
        for name, tensor in zip(
            BASE_INPUTS,
            (
                embedding,
                batch["fingerprint"],
                graph.x,
                graph.edge_index,
                graph.edge_attr,
                graph.batch,
            ),
        )
    }


def mc_draws(graph, inputs: dict, masks: list[dict], rng, count: int) -> np.ndarray:
    lengths = {"B": len(inputs["embedding"]), "N": len(inputs["x"])}
    draws = []
    for _ in range(count):
        keep = {
            m["name"]: rng.random((lengths[m["axis"]], m["width"]), dtype=np.float32)
            >= m["dropout_rate"]
            for m in masks
        }
        draws.append(graph.run([MC_OUTPUT], {**inputs, **keep})[0])
    return np.stack(draws)


def validate_mc_spread(draws: np.ndarray) -> None:
    # Check each target independently on the fixed export/acceptance probe.
    spread = draws.std(axis=0, ddof=1)
    if not np.isfinite(draws).all() or not np.isfinite(spread).all():
        raise ValueError("nonfinite ONNX MC draws or spread")
    if np.any(np.all(np.ptp(draws, axis=0) == 0, axis=0)):
        raise ValueError("collapsed ONNX MC dropout target")


class OnnxRuntime:
    def __init__(
        self,
        checkpoint_dir: Path,
        bundle: dict,
        params: EnsembleParams,
        encoder,
        *,
        mc_seed: int = 0,
    ):
        self.encoder = encoder
        self.params = params
        self.masks = bundle["masks"]
        self.mc_seed = mc_seed
        self.sessions = [
            tuple(
                session(checkpoint_dir / "onnx" / m[kind]["path"])
                for kind in ("deterministic", "mc")
            )
            for m in bundle["members"]
        ]

    def _predict_members(self, dataset, batch_size, *, with_mc=False):
        rng = np.random.default_rng(self.mc_seed)
        points = [[] for _ in self.sessions]
        sigmas = [[] for _ in self.sessions]
        for start in range(0, len(dataset), batch_size):
            stop = min(start + batch_size, len(dataset))
            batch = collate([dataset[row] for row in range(start, stop)])
            inputs = flatten(self.encoder, batch)
            for i, (det, mc) in enumerate(self.sessions):
                points[i].append(det.run(list(OUTPUTS), inputs))
                if with_mc:
                    draws = mc_draws(
                        mc,
                        inputs,
                        self.masks,
                        rng,
                        self.params.conformal.n_samples,
                    )
                    sigmas[i].append(draws.std(axis=0, ddof=1))

        members = []
        for point in points:
            member = {"smiles": list(dataset.smiles)}
            for i, columns in enumerate(OUTPUTS.values()):
                values = (
                    np.concatenate([batch[i] for batch in point])
                    if point
                    else np.empty((0, len(columns)), dtype=np.float32)
                )
                member.update(zip(columns, values.T))
            members.append(member)
        spread = (
            np.stack(
                [
                    np.concatenate(parts)
                    if parts
                    else np.empty((0, len(PIC50_COLUMNS)))
                    for parts in sigmas
                ]
            )
            if with_mc
            else None
        )
        return members, spread

    def predict_members(
        self, dataset: MuFuDataset, *, batch_size: int = 64
    ) -> list[dict]:
        return self._predict_members(dataset, batch_size)[0]

    def predict_dataset(self, dataset: MuFuDataset, *, batch_size: int = 64) -> dict:
        members, mc_sigma = self._predict_members(dataset, batch_size, with_mc=True)
        mean = average_predictions(members)
        mu = np.stack([np.column_stack([p[c] for c in PIC50_COLUMNS]) for p in members])
        sigma = combined_sigma(mu, mc_sigma)
        pred = np.column_stack([mean[c] for c in PIC50_COLUMNS])
        bounds = self.params.conformal.intervals(pred, sigma)
        for j, col in enumerate(PIC50_COLUMNS):
            mean[f"{col}_sigma"] = sigma[:, j]
            for cov, (lo, hi) in bounds.items():
                pct = round(cov * 100)
                mean[f"{col}_lo{pct}"] = lo[:, j]
                mean[f"{col}_hi{pct}"] = hi[:, j]
        return mean
