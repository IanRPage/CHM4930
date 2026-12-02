"""
MuFu 5-seed ensemble inference for one molecule or a batch, in the response format
of the inference server contract in `backend/docs/api.md`.

pIC50 is the ensemble mean with its combined MC-Dropout interval at `COVERAGE`;
`p_active` and toxicity average each seed's calibrated probabilities. MC passes are
seeded, so the same SMILES in the same batch always gets the same response. The draws
depend on batch composition, so a molecule's interval can differ slightly between
`infer` and `infer_batch` or between batches; both are valid samples.
"""

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

from baseline.benchmark import SEEDS
from baseline.results import file_sha256
from encoders.smiles_encoder import SmilesEncoder
from featurize.fingerprint import max_tanimoto
from mufu.contract import (
    ACTIVE_COLUMNS,
    BIO_TARGETS,
    PIC50_COLUMNS,
    TOX_COLUMNS,
)
from mufu.data.dataset import MuFuDataset
from mufu.ensemble import (
    EnsembleParams,
    Member,
    load_ensemble_params,
    load_members,
    member_paths,
    predict_with_ensemble_intervals,
    sidecar_path,
)
from mufu.hub import TAG_PATTERN, download_version, load_tagged_version
from mufu_server.config import COVERAGE, Settings

MC_SEED = 0
IN_DOMAIN_THRESHOLD = 0.6
BORDERLINE_THRESHOLD = 0.4
APPLICABILITY_DOMAINS = ("in_domain", "borderline", "out_of_domain")


def applicability_domain(similarity: float) -> str:
    if similarity >= IN_DOMAIN_THRESHOLD:
        return "in_domain"
    if similarity >= BORDERLINE_THRESHOLD:
        return "borderline"
    return "out_of_domain"


class InvalidSmiles(ValueError):
    pass


@dataclass
class Predictor:
    members: Sequence[Member]
    params: EnsembleParams
    model_version: str
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if len(self.members) < 2:
            raise ValueError("an ensemble needs at least 2 members")
        if COVERAGE not in self.params.conformal.coverages:
            raise ValueError(f"ensemble params have no {COVERAGE} coverage")

    def infer(self, smiles: str) -> dict:
        frame = pd.DataFrame({"smiles": [smiles]})
        for column in (*PIC50_COLUMNS, *ACTIVE_COLUMNS, *TOX_COLUMNS):
            frame[column] = float("nan")
        dataset = MuFuDataset(frame)
        if len(dataset) == 0:
            raise InvalidSmiles(smiles)

        preds = self._predict_dataset(dataset)

        return self._build_response(
            preds, 0, dataset.smiles[0], dataset.fingerprints[0]
        )

    def infer_batch(self, smiles_list: list[str]) -> list[dict | None]:
        """
        One response per input, in order; `None` where RDKit couldn't featurize.
        """
        n = len(smiles_list)
        frame = pd.DataFrame({"smiles": smiles_list})
        for column in (*PIC50_COLUMNS, *ACTIVE_COLUMNS, *TOX_COLUMNS):
            frame[column] = float("nan")
        # the dataset keeps `in_*` columns for the rows it didn't drop
        frame["in_row"] = range(n)
        dataset = MuFuDataset(frame)
        if len(dataset) == 0:
            return [None] * n

        preds = self._predict_dataset(dataset)

        results: list[dict | None] = [None] * n
        for row, i in enumerate(dataset.sources["in_row"]):
            results[i] = self._build_response(
                preds, row, dataset.smiles[row], dataset.fingerprints[row]
            )
        return results

    def _predict_dataset(self, dataset: MuFuDataset) -> dict:
        # RNG and encoder's embedding cache shared across threads
        with self._lock, torch.random.fork_rng(devices=[]):
            torch.manual_seed(MC_SEED)
            return predict_with_ensemble_intervals(self.members, dataset, self.params)

    def _build_response(self, preds: dict, row: int, smiles: str, fingerprint) -> dict:
        pct = round(COVERAGE * 100)
        bioactivity = {}
        for target, pic50_col, active_col in zip(
            BIO_TARGETS, PIC50_COLUMNS, ACTIVE_COLUMNS
        ):
            value, lo, hi = (
                _finite(preds[col][row])
                for col in (pic50_col, f"{pic50_col}_lo{pct}", f"{pic50_col}_hi{pct}")
            )
            if None in (value, lo, hi):
                value = lo = hi = None
            bioactivity[target] = {
                "pic50": value,
                "pic50_lo": lo,
                "pic50_hi": hi,
                "p_active": _finite(preds[active_col][row]),
            }

        tanimoto = max_tanimoto(fingerprint, self.params.train_fps)

        response = {
            "smiles": smiles,
            "model_version": self.model_version,
            "n_samples": self.params.conformal.n_samples,
            "coverage": COVERAGE,
            "nearest_train_tanimoto": tanimoto,
            "applicability_domain": applicability_domain(tanimoto),
            "bioactivity": bioactivity,
            "toxicity": {col: _finite(preds[col][row]) for col in TOX_COLUMNS},
        }
        check_response(response)
        return response


class OnnxPredictor(Predictor):
    def __init__(self, runtime, params: EnsembleParams, model_version: str):
        self.runtime = runtime
        super().__init__(runtime.sessions, params, model_version)

    def _predict_dataset(self, dataset: MuFuDataset) -> dict:
        with self._lock:
            return self.runtime.predict_dataset(dataset)


def _finite(value) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(f"invalid response: {message}")


def _probability(p) -> bool:
    return p is None or (isinstance(p, float) and 0.0 <= p <= 1.0)


# same rules as the backend's parseInferenceResponse
def check_response(response: dict) -> None:
    for key in ("smiles", "model_version"):
        _check(isinstance(response[key], str) and bool(response[key]), key)
    n_samples = response["n_samples"]
    _check(isinstance(n_samples, int) and n_samples >= 2, "n_samples")
    _check(0.0 < response["coverage"] < 1.0, "coverage")
    tanimoto = response["nearest_train_tanimoto"]
    _check(
        isinstance(tanimoto, float) and 0.0 <= tanimoto <= 1.0,
        "nearest_train_tanimoto",
    )
    domain = response["applicability_domain"]
    _check(
        domain in APPLICABILITY_DOMAINS and domain == applicability_domain(tanimoto),
        "applicability_domain",
    )
    _check(set(response["bioactivity"]) == set(BIO_TARGETS), "bioactivity targets")
    for target, bio in response["bioactivity"].items():
        value, lo, hi = bio["pic50"], bio["pic50_lo"], bio["pic50_hi"]
        if value is None:
            _check(lo is None and hi is None, f"{target} interval without pic50")
        else:
            _check(
                all(isinstance(v, float) and math.isfinite(v) for v in (value, lo, hi)),
                f"{target} pic50",
            )
            _check(lo <= value <= hi, f"{target} interval order")
            # IC50 = 10^(9 - pIC50) nM must be a finite double
            _check(9.0 - lo < 308.0, f"{target} pic50_lo")
        _check(_probability(bio["p_active"]), f"{target} p_active")
    _check(set(response["toxicity"]) == set(TOX_COLUMNS), "toxicity tasks")
    for task, p in response["toxicity"].items():
        _check(_probability(p), f"toxicity {task}")


def _onnx_deps_available() -> bool:
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def fetch_version(settings: Settings, seeds: Sequence[int] = SEEDS) -> Path:
    """
    Return `<checkpoint_dir>/<tag>`, downloading the tag if required files are missing.
    """
    tag, name = settings.model_version, settings.model_name
    if not TAG_PATTERN.fullmatch(tag):
        raise ValueError(f"MUFU_MODEL_VERSION {tag!r} isn't a vMAJOR.MINOR.PATCH tag")
    directory = settings.checkpoint_dir / tag
    require_onnx = settings.runtime == "onnx"
    include_onnx = require_onnx or (
        settings.runtime == "auto"
        and settings.device == "cpu"
        and _onnx_deps_available()
    )
    try:
        load_tagged_version(
            directory,
            tag,
            name,
            seeds,
            include_onnx=include_onnx,
            require_onnx=require_onnx,
        )
    except FileNotFoundError:
        download_version(
            settings.hf_repo,
            tag,
            directory,
            name,
            seeds,
            include_onnx=include_onnx,
            require_onnx=require_onnx,
        )
    return directory


def load_predictor(
    settings: Settings, smiles_encoder=None, seeds: Sequence[int] = SEEDS
) -> Predictor:
    name = settings.model_name
    directory = (
        fetch_version(settings, seeds) if settings.hf_repo else settings.checkpoint_dir
    )
    # file checks first, before the slow MolFormer load
    paths = member_paths(directory, name, seeds)
    params = load_ensemble_params(paths, directory, name)
    model_version = settings.model_version or (
        f"{name}_ensemble@{file_sha256(sidecar_path(directory, name))[:8]}"
    )
    if settings.runtime == "onnx" or (
        settings.runtime == "auto"
        and settings.device == "cpu"
        and (directory / "onnx").exists()
        and _onnx_deps_available()
    ):
        from mufu.onnx_bundle import SEEDS as ONNX_SEEDS
        from mufu.onnx_bundle import load_bundle

        if tuple(seeds) != ONNX_SEEDS:
            raise ValueError("ONNX requires the five ordered MuFu seeds")
        bundle = load_bundle(directory, name)
        from mufu.onnx_runtime import OnnxRuntime

        runtime = OnnxRuntime(
            directory,
            bundle,
            params,
            smiles_encoder or SmilesEncoder(freeze=True, cache_embeddings=False),
            mc_seed=MC_SEED,
        )
        return OnnxPredictor(runtime, params, model_version)
    members = load_members(
        paths, smiles_encoder or SmilesEncoder(freeze=True), device=settings.device
    )
    if uncalibrated := [m.path.name for m in members if m.calibration is None]:
        raise ValueError(f"no saved calibration: {', '.join(uncalibrated)}")
    return Predictor(
        members=members,
        params=params,
        model_version=model_version,
    )
