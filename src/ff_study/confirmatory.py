"""Locked official-test access after every registered training state is complete.

Training and scoring source identities are deliberately separate: training can
finish in its immutable snapshot while this evaluation code is reviewed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import torch

from . import data as data_module, model as model_module, records as records_module
from .data import parse_idx_pair, verify_file
from .model import ARMS, FFNetwork, ModelConfig
from .records import configuration_hash, source_fingerprint, validate_completed, write_json_atomic


_TEST = {
    "mnist": ("https://ossci-datasets.s3.amazonaws.com/mnist/",
              "9fb629c4189551a2d022fa330f9573f3", "ec29112dd5afa0611ce80d1b7f02629c"),
    "fashion_mnist": ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
                      "bef4ecab320f06d8554ea6380940ec79", "bb300cfdad3c16e7a12a480ee83cd310"),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path: Path) -> dict:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _root(project_root: Path | None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    from .runner import find_project_root
    return find_project_root()


def _loaded_source_check(root: Path) -> None:
    """Reject scoring with stale installed modules against a different source tree."""
    package = root / "src" / "ff_study"
    if not package.exists():  # Explicit synthetic project roots used by fixture tests.
        return
    from . import scoring
    modules = {"confirmatory.py": Path(__file__), "model.py": Path(model_module.__file__),
               "data.py": Path(data_module.__file__), "records.py": Path(records_module.__file__),
               "scoring.py": Path(scoring.__file__)}
    for name, loaded in modules.items():
        if _sha(package / name) != _sha(loaded):
            raise ValueError(f"Loaded scoring module differs from scoring source: {name}")


def _registration(path: Path, root: Path) -> tuple[dict, dict]:
    registration = _read(path)
    if registration.get("schema") != "ff-study-registration-v1":
        raise ValueError("Unsupported training registration schema")
    entries = registration.get("configs", [])
    if not entries:
        raise ValueError("Registration has no configurations")
    configs = {}
    datasets = set()
    for entry in entries:
        name, config = entry["id"], entry["config"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Unsafe configuration ID")
        if name in configs or config["dataset"] in datasets:
            raise ValueError("Duplicate registered configuration or dataset")
        if config.get("purpose") != "primary_training_matrix" or config["dataset"] not in _TEST:
            raise ValueError("Require registered primary benchmark configurations")
        if config.get("arms") != list(ARMS) or config.get("seeds") != list(range(5)):
            raise ValueError("Primary enrollment requires all three arms and paired seeds 0..4")
        if configuration_hash(config) != entry.get("config_sha256"):
            raise ValueError("Registered configuration checksum mismatch")
        for key in ("training_source_sha256", "train_ids_sha256", "validation_ids_sha256"):
            if not entry.get(key):
                raise ValueError(f"Missing registered identity: {key}")
        source = entry.get("training_source_path", registration.get("training_source_path"))
        if source is not None and source_fingerprint(Path(source)) != entry["training_source_sha256"]:
            raise ValueError("Registered training source checksum mismatch")
        if source is not None:
            trained_model = Path(source) / "src" / "ff_study" / "model.py"
            scoring_model = root / "src" / "ff_study" / "model.py"
            if not trained_model.is_file() or not scoring_model.is_file() or _sha(trained_model) != _sha(scoring_model):
                raise ValueError("Scoring model differs from registered training snapshot")
        for resource in entry.get("training_resources", []):
            raw_root = Path(registration.get("training_data_root", root / "data" / "raw"))
            cached = raw_root / config["dataset"] / resource["filename"]
            verified = verify_file(cached, resource["md5"])
            if verified["sha256"] != resource["sha256"]:
                raise ValueError("Registered training resource SHA-256 mismatch")
        configs[name] = entry
        datasets.add(config["dataset"])
    if datasets != set(_TEST):
        raise ValueError("Both registered benchmark datasets are required")
    return registration, configs


def _run_key(value: dict) -> tuple:
    return value["config_id"], value["arm"], value["seed"]


def _validate_training(configs: dict, matrix_paths: dict) -> tuple[list, list]:
    runs, matrices = [], []
    if set(matrix_paths) != set(configs):
        raise ValueError("Frozen matrix enrollment differs from registration")
    for name, entry in configs.items():
        config = entry["config"]
        matrix_path = Path(matrix_paths[name]).resolve()
        matrix = _read(matrix_path)
        if matrix.get("status") != "complete" or matrix.get("official_test_evaluated") is not False:
            raise ValueError("Every registered training matrix must be complete without test access")
        expected = {"config_sha256": entry["config_sha256"],
                    "source_sha256": entry["training_source_sha256"],
                    "training_source_sha256": entry["training_source_sha256"]}
        for key, value in expected.items():
            if matrix.get(key) != value:
                raise ValueError(f"Training matrix identity mismatch: {key}")
        if configuration_hash(matrix["config"]) != entry["config_sha256"]:
            raise ValueError("Training matrix configuration differs from registration")
        arrays = matrix["data_arrays"]
        for split in ("train", "validation"):
            if arrays[f"{split}_ids"]["sha256"] != entry[f"{split}_ids_sha256"]:
                raise ValueError(f"Registered {split} split checksum mismatch")
        if entry.get("data_sha256", matrix["data_sha256"]) != matrix["data_sha256"]:
            raise ValueError("Registered training data identity mismatch")
        names = [f"{arm}-seed-{seed}" for seed in config["seeds"] for arm in config["arms"]]
        if len(matrix.get("runs", [])) != len(names) or set(matrix["runs"]) != set(names):
            raise ValueError("Training matrix has missing, duplicate or extra enrolled runs")
        matrices.append({"config_id": name, "path": str(matrix_path), "sha256": _sha(matrix_path)})
        for seed in config["seeds"]:
            for arm in config["arms"]:
                directory = matrix_path.parent / f"{arm}-seed-{seed}"
                record_path = directory / "run.json"
                record = _read(record_path)
                identity = {**expected, "data_sha256": matrix["data_sha256"],
                            "arm": arm, "seed": seed, "epochs": config["epochs"]}
                validate_completed(record, identity)
                if record.get("official_test_evaluated") is not False:
                    raise ValueError("Training record must state no official test evaluation")
                if record.get("train_count") != config["train_limit"] or record.get("validation_count") != config["validation_limit"]:
                    raise ValueError("Training record data budgets differ from registration")
                model_config = ModelConfig(input_dim=arrays["train_x"]["shape"][1],
                                           hidden_sizes=tuple(config["hidden_sizes"]), lr=config["lr"],
                                           threshold=config["threshold"], epochs=config["epochs"],
                                           arm=arm, seed=seed)
                if configuration_hash(record["model_config"]) != configuration_hash(asdict(model_config)):
                    raise ValueError("Checkpoint model configuration differs from registration")
                checkpoint_name = record["checkpoint_file"]
                if Path(checkpoint_name).name != checkpoint_name:
                    raise ValueError("Checkpoint must be a file within its enrolled run")
                checkpoint = (directory / checkpoint_name).resolve()
                if _sha(checkpoint) != record["checkpoint_sha256"]:
                    raise ValueError("Checkpoint checksum mismatch")
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if payload.get("epoch") != config["epochs"]:
                    raise ValueError("Checkpoint has not reached its registered epoch budget")
                network = FFNetwork(model_config, device="cpu")
                network.load_state_dict(payload["model"], strict=True)
                if any(not bool(torch.isfinite(value).all()) for value in payload["model"].values()):
                    raise ValueError("Checkpoint parameters are nonfinite")
                if len(payload.get("optimizers", [])) != len(network.layers) or set(payload.get("generators", {})) != {
                    "negative_generator", "mining_generator", "shuffle_generator"
                }:
                    raise ValueError("Training checkpoint lacks optimizer or RNG state")
                runs.append({"config_id": name, "dataset": config["dataset"], "arm": arm, "seed": seed,
                             "epochs": config["epochs"], "model_config": record["model_config"],
                             "training_source_sha256": entry["training_source_sha256"],
                             "data_sha256": matrix["data_sha256"],
                             "run_record_path": str(record_path.resolve()), "run_record_sha256": _sha(record_path),
                             "checkpoint_path": str(checkpoint), "checkpoint_sha256": _sha(checkpoint)})
    return runs, matrices


def freeze_for_scoring(registration_path: Path, analysis_path: Path, run_root: Path,
                       output: Path, *, scoring_device: str | None = None,
                       project_root: Path | None = None) -> dict:
    """Lock all complete enrolled fits and the current scorer without test access."""
    output = Path(output)
    if output.exists():
        raise ValueError("Prescore freeze already exists; it is immutable")
    root = _root(project_root)
    _loaded_source_check(root)
    registration, configs = _registration(Path(registration_path), root)
    if _sha(Path(analysis_path)) != registration.get("analysis_sha256"):
        raise ValueError("Frozen analysis plan checksum mismatch")
    runs, matrices = _validate_training(configs, {name: Path(run_root) / name / "matrix.json" for name in configs})
    devices = {entry["config"]["device"] for entry in configs.values()}
    if scoring_device is None and len(devices) != 1:
        raise ValueError("Declare one scoring device explicitly")
    device = scoring_device or next(iter(devices))
    if device not in ("cpu", "mps"):
        raise ValueError("Unsupported scoring device")
    result = {"schema": "ff-study-prescore-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "registration_path": str(Path(registration_path).resolve()),
              "registration_sha256": _sha(Path(registration_path)),
              "analysis_path": str(Path(analysis_path).resolve()), "analysis_sha256": _sha(Path(analysis_path)),
              "scoring_source_sha256": source_fingerprint(root), "scoring_device": device,
              "matrices": matrices, "runs": runs, "official_test_opened": False}
    write_json_atomic(output, result)
    return result


def validate_prescore(registration_path: Path, prescore_path: Path, *,
                      project_root: Path | None = None) -> dict:
    """Validate the complete freeze before a scorer may invoke any test loader."""
    root = _root(project_root)
    _loaded_source_check(root)
    freeze = _read(Path(prescore_path))
    if freeze.get("schema") != "ff-study-prescore-v1" or freeze.get("official_test_opened") is not False:
        raise ValueError("Invalid prescore freeze")
    if _sha(Path(registration_path)) != freeze["registration_sha256"]:
        raise ValueError("Registration checksum differs from prescore freeze")
    if source_fingerprint(root) != freeze["scoring_source_sha256"]:
        raise ValueError("Scoring source checksum differs from prescore freeze")
    registration, configs = _registration(Path(registration_path), root)
    if _sha(Path(freeze["analysis_path"])) != freeze["analysis_sha256"] or freeze["analysis_sha256"] != registration["analysis_sha256"]:
        raise ValueError("Analysis plan checksum differs from prescore freeze")
    paths = {}
    for item in freeze["matrices"]:
        if item["config_id"] in paths or _sha(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen training matrix checksum or enrollment mismatch")
        paths[item["config_id"]] = item["path"]
    actual_runs, actual_matrices = _validate_training(configs, paths)
    expected_runs = {_run_key(item): item for item in actual_runs}
    frozen_runs = {_run_key(item): item for item in freeze["runs"]}
    if len(frozen_runs) != len(freeze["runs"]) or set(frozen_runs) != set(expected_runs):
        raise ValueError("Frozen run enrollment differs from registration")
    for key in expected_runs:
        if frozen_runs[key] != expected_runs[key]:
            raise ValueError(f"Frozen run identity or checkpoint differs: {key}")
    if actual_matrices != freeze["matrices"]:
        raise ValueError("Frozen matrix identity differs")
    device = freeze["scoring_device"]
    if device not in ("cpu", "mps") or (device == "mps" and not torch.backends.mps.is_available()):
        raise ValueError(f"Requested scoring device unavailable: {device}")
    return {"registration": registration, "prescore": freeze,
            "registration_sha256": freeze["registration_sha256"], "prescore_sha256": _sha(Path(prescore_path)),
            "scoring_source_sha256": freeze["scoring_source_sha256"], "scoring_device": device,
            "runs": actual_runs, "matrices": actual_matrices, "analysis_path": freeze["analysis_path"]}


def test_resources(dataset: str) -> list[dict]:
    """Checksums verified against torchvision and the owning Fashion-MNIST project."""
    if dataset not in _TEST:
        raise ValueError(f"Unknown official test dataset: {dataset}")
    base, images, labels = _TEST[dataset]
    return [{"filename": filename, "url": base + filename, "md5": md5}
            for filename, md5 in (("t10k-images-idx3-ubyte.gz", images),
                                  ("t10k-labels-idx1-ubyte.gz", labels))]


def _load_official_test(dataset: str, data_root: Path) -> dict:
    """Private scorer-only acquisition; callers must validate all prescore gates first."""
    directory = Path(data_root) / dataset / "official_test"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for resource in test_resources(dataset):
        path = directory / resource["filename"]
        if not path.exists():
            response = requests.get(resource["url"], timeout=(10, 60))
            response.raise_for_status()
            partial = path.with_suffix(path.suffix + ".partial")
            partial.write_bytes(response.content)
            verify_file(partial, resource["md5"])
            partial.replace(path)
        records.append({**resource, **verify_file(path, resource["md5"])})
    images, labels = parse_idx_pair(
        gzip.decompress((directory / records[0]["filename"]).read_bytes()),
        gzip.decompress((directory / records[1]["filename"]).read_bytes()),
    )
    if images.shape != (10_000, 28, 28):
        raise ValueError("Official test pool must contain 10,000 28x28 images")
    provenance = {"dataset": dataset, "official_test": True, "resources": records,
                  "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                  "normalization": "float32 pixels divided by 255",
                  "checksum_reference": "https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/mnist.py"}
    return {"images": images.reshape(-1, 784).astype(np.float32) / 255.0,
            "labels": labels.astype(np.int64), "ids": np.arange(10_000, dtype=np.int64),
            "provenance": provenance}


def score_confirmatory(registration_path: Path, prescore_path: Path, output: Path, *,
                       data_root: Path | None = None, fixture_loader=None,
                       project_root: Path | None = None) -> dict:
    """Expose official tests only after all registered states pass every gate."""
    validated = validate_prescore(registration_path, prescore_path, project_root=project_root)
    from .scoring import score_validated
    return score_validated(validated, Path(output), data_root=data_root or _root(project_root) / "data" / "raw",
                           fixture_loader=fixture_loader)


def paired_accuracy_summary(method_accuracy, baseline_accuracy, *, confidence=0.975):
    from .scoring import paired_accuracy_summary as summarize
    return summarize(method_accuracy, baseline_accuracy, confidence=confidence)
