"""Auditable training matrices and validation-only pilots with epoch checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import numpy as np

from .data import load_training
from .model import ARMS, FFNetwork, ModelConfig
from .records import configuration_hash, source_fingerprint, validate_completed, write_json_atomic


def find_project_root(start: Path | None = None) -> Path:
    """Locate the source checkout even when this package is installed in a wheel."""
    start = (start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src/ff_study/model.py").is_file():
            return candidate
    raise ValueError("Run this command from the Forward-Forward project root or a subdirectory")


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _validate_device(device: str) -> None:
    try:
        parsed = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"Requested device unavailable: {device}") from error
    if parsed.type == "cpu" and device == "cpu":
        return
    if parsed.type == "mps" and device == "mps" and torch.backends.mps.is_available():
        return
    if parsed.type == "cuda" and torch.cuda.is_available():
        index = torch.cuda.current_device() if parsed.index is None else parsed.index
        if 0 <= index < torch.cuda.device_count():
            return
    raise ValueError(f"Requested device unavailable: {device}")


def _device_environment(device: str) -> dict:
    environment = {"torch": torch.__version__, "python": platform.python_version(),
                   "platform": platform.platform(), "device": device}
    if torch.device(device).type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update({"cuda_runtime": torch.version.cuda,
                            "cuda_device_name": torch.cuda.get_device_name(device),
                            "cuda_total_memory_bytes": properties.total_memory,
                            "cuda_compute_capability": [properties.major, properties.minor]})
    return environment


def _device_memory(device: str) -> dict:
    if device == "mps":
        return {"mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
                "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory()}
    if torch.device(device).type == "cuda":
        return {"cuda_current_allocated_bytes": torch.cuda.memory_allocated(device),
                "cuda_current_reserved_bytes": torch.cuda.memory_reserved(device),
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    return {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_timed(path: Path, content: dict) -> None:
    content["updated_at_utc"] = _utc_now()
    write_json_atomic(path, content)


def _checkpoint(path: Path, network: FFNetwork, epoch: int) -> str:
    payload = {
        "epoch": epoch,
        "model": network.state_dict(),
        "optimizers": [optimizer.state_dict() for optimizer in network.optimizers],
        "generators": {name: getattr(network, name).get_state() for name in
                       ("negative_generator", "mining_generator", "shuffle_generator")},
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _restore(path: Path, network: FFNetwork, record: dict) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["epoch"] != len(record["epoch_records"]):
        raise ValueError("Checkpoint epoch disagrees with run record")
    network.load_state_dict(payload["model"])
    for optimizer, state in zip(network.optimizers, payload["optimizers"], strict=True):
        optimizer.load_state_dict(state)
    for name, state in payload["generators"].items():
        getattr(network, name).set_state(state)


def run_pilot(config: dict, output: Path, *, data: dict | None = None,
              data_root: Path | None = None, stop_after_epoch: int | None = None,
              progress=None) -> dict:
    """Run fixed validation-only arms; never acquire or evaluate official tests."""
    if config.get("purpose") != "validation_only_pilot":
        raise ValueError("Pilot purpose must explicitly be validation_only_pilot")
    return _run_training(config, output, data=data, data_root=data_root,
                         stop_after_epoch=stop_after_epoch, progress=progress,
                         manifest_name="pilot.json")


def run_matrix(config: dict, output: Path, *, data: dict | None = None,
               data_root: Path | None = None, stop_after_epoch: int | None = None,
               progress=None) -> dict:
    """Train one registered dataset/arm/seed matrix without official test access.

    Use one dataset-specific configuration per invocation. Source fingerprints
    refer to the training checkout; run an immutable snapshot when analysis or
    scoring implementation will continue elsewhere during a long matrix.
    """
    if config.get("purpose") != "primary_training_matrix":
        raise ValueError("Matrix purpose must explicitly be primary_training_matrix")
    return _run_training(config, output, data=data, data_root=data_root,
                         stop_after_epoch=stop_after_epoch, progress=progress,
                         manifest_name="matrix.json")


def _run_training(config: dict, output: Path, *, data: dict | None,
                  data_root: Path | None, stop_after_epoch: int | None,
                  progress, manifest_name: str) -> dict:
    project_root = find_project_root()
    device = config["device"]
    _validate_device(device)
    if not config["arms"] or len(set(config["arms"])) != len(config["arms"]) or any(arm not in ARMS for arm in config["arms"]):
        raise ValueError("Require unique valid arms")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Require unique seeds")
    if min(config["batch_size"], config["train_limit"], config["validation_limit"], config["epochs"]) < 1:
        raise ValueError("Require positive data and epoch budgets")
    checkpoint_interval = config.get("checkpoint_interval", 1)
    if not isinstance(checkpoint_interval, int) or checkpoint_interval < 1:
        raise ValueError("Require a positive checkpoint interval")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config_hash = configuration_hash(config)
    code_hash = source_fingerprint(project_root)
    manifest_path = output / manifest_name
    run_kind = "matrix" if manifest_name == "matrix.json" else "pilot"
    environment = _device_environment(device)
    previous = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["config_sha256"] != config_hash:
            raise ValueError(f"Existing {run_kind} configuration differs")
        if previous["source_sha256"] != code_hash:
            raise ValueError(f"Existing {run_kind} source differs")
        previous_environment = previous.get("environment")
        if run_kind == "matrix":
            environment_changed = previous_environment != environment
        else:
            # Older pilot records may omit environment metadata. When present,
            # retain checks on every material field they actually recorded.
            environment_changed = previous_environment is not None and (
                not isinstance(previous_environment, dict)
                or any(previous_environment[key] != environment[key]
                       for key in previous_environment if key in environment)
            )
        if environment_changed:
            raise ValueError(f"Existing {run_kind} runtime environment differs")
    if data is None:
        data = load_training(config["dataset"], data_root or project_root / "data/raw")
    count = min(config["train_limit"], len(data["train_y"]))
    val_count = min(config["validation_limit"], len(data["validation_y"]))
    if count != config["train_limit"] or val_count != config["validation_limit"]:
        raise ValueError("Requested data budget exceeds available split")
    arrays = {}
    for key, size, dtype in (("train_x", count, "<f4"), ("train_y", count, "<i8"),
                             ("validation_x", val_count, "<f4"), ("validation_y", val_count, "<i8"),
                             ("train_ids", count, "<i8"), ("validation_ids", val_count, "<i8")):
        if key in data:
            values = np.ascontiguousarray(data[key][:size], dtype=dtype)
            arrays[key] = {"shape": list(values.shape), "dtype": dtype,
                           "sha256": hashlib.sha256(values.tobytes()).hexdigest()}
    data_hash = configuration_hash({"manifest": data["manifest"], "arrays": arrays})
    if manifest_path.exists() and previous["data_sha256"] != data_hash:
        raise ValueError(f"Existing {run_kind} data differs")
    train_x = torch.as_tensor(data["train_x"][:count], dtype=torch.float32)
    train_y = torch.as_tensor(data["train_y"][:count], dtype=torch.long)
    val_x = torch.as_tensor(data["validation_x"][:val_count], dtype=torch.float32)
    val_y = torch.as_tensor(data["validation_y"][:val_count], dtype=torch.long)
    summary = {
        "status": "running", "config": config, "config_sha256": config_hash,
        "source_sha256": code_hash, "training_source_sha256": code_hash,
        "data_sha256": data_hash,
        "data_arrays": arrays,
        "official_test_evaluated": False,
        "environment": environment,
        "started_at_utc": previous.get("started_at_utc", _utc_now()),
        "runs": [],
    }
    _write_timed(manifest_path, summary)
    for seed in config["seeds"]:
        for arm in config["arms"]:
            name = f"{arm}-seed-{seed}"
            directory = output / name
            directory.mkdir(exist_ok=True)
            record_path = directory / "run.json"
            identity = {"config_sha256": config_hash, "source_sha256": code_hash,
                        "data_sha256": data_hash, "arm": arm, "seed": seed, "epochs": config["epochs"]}
            if run_kind == "matrix":
                identity.update({"training_source_sha256": code_hash, "official_test_evaluated": False})
            model_config = ModelConfig(input_dim=train_x.shape[1], hidden_sizes=config["hidden_sizes"],
                                       lr=config["lr"], threshold=config["threshold"],
                                       epochs=config["epochs"], arm=arm, seed=seed)
            network = FFNetwork(model_config, device=device)
            record = {**identity, "status": "running", "model_config": asdict(model_config),
                      "training_source_sha256": code_hash, "official_test_evaluated": False,
                      "started_at_utc": _utc_now(), "train_count": count,
                      "validation_count": val_count, "epoch_records": []}
            if record_path.exists():
                record = json.loads(record_path.read_text())
                for key, value in identity.items():
                    if record.get(key) != value:
                        raise ValueError(f"Run identity mismatch: {key}")
                _restore(directory / record["checkpoint_file"], network, record)
                if record["status"] == "complete":
                    validate_completed(record, identity)
                    summary["runs"].append(name)
                    continue
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for epoch in range(len(record["epoch_records"]), config["epochs"]):
                _sync(device)
                started = time.perf_counter()
                order = torch.randperm(count, generator=network.shuffle_generator)
                batches = []
                for start in range(0, count, config["batch_size"]):
                    indices = order[start:start + config["batch_size"]]
                    batches.append({**network.train_batch(train_x[indices], train_y[indices], epoch),
                                    "samples": len(indices)})
                _sync(device)
                seconds = time.perf_counter() - started
                epoch_record = {
                    "epoch": epoch + 1, "seconds": seconds,
                    "loss": sum(batch["loss"] * batch["samples"] for batch in batches) / count,
                    "negative_candidates": sum(layer["negative_candidates"] for batch in batches for layer in batch["layers"]),
                    "negative_selected": sum(layer["negative_selected"] for batch in batches for layer in batch["layers"]),
                    "layer_learning_rates": [layer["lr"] for layer in batches[-1]["layers"]],
                    "layer_thresholds": [layer["threshold"] for layer in batches[-1]["layers"]],
                }
                record["epoch_records"].append(epoch_record)
                stopping = stop_after_epoch is not None and epoch + 1 >= stop_after_epoch
                if (epoch + 1) % checkpoint_interval == 0 or epoch + 1 == config["epochs"] or stopping:
                    previous_checkpoint = record.get("checkpoint_file")
                    checkpoint = directory / f"checkpoint-{epoch + 1:05d}.pt"
                    record["checkpoint_sha256"] = _checkpoint(checkpoint, network, epoch + 1)
                    record["checkpoint_file"] = checkpoint.name
                    record["training_seconds"] = sum(row["seconds"] for row in record["epoch_records"])
                    _write_timed(record_path, record)
                    if previous_checkpoint and previous_checkpoint != checkpoint.name:
                        (directory / previous_checkpoint).unlink(missing_ok=True)
                if progress:
                    progress(f"{name}: epoch {epoch + 1}/{config['epochs']}, {seconds:.3f}s, loss {epoch_record['loss']:.5f}")
                if stopping:
                    summary["runs"].append(name)
                    summary["status"] = "paused"
                    _write_timed(manifest_path, summary)
                    return summary
            _sync(device)
            started = time.perf_counter()
            prediction = network.predict(val_x, batch_size=config["evaluation_batch_size"]).cpu()
            _sync(device)
            record["validation_seconds"] = time.perf_counter() - started
            record["validation_accuracy"] = float((prediction == val_y).float().mean())
            record["status"] = "complete"
            record["completed_at_utc"] = _utc_now()
            record["training_seconds"] = sum(row["seconds"] for row in record["epoch_records"])
            record.update(_device_memory(device))
            _write_timed(record_path, record)
            validate_completed(record, identity)
            summary["runs"].append(name)
            _write_timed(manifest_path, summary)
            del network
            if device == "mps":
                torch.mps.empty_cache()
            elif torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    summary["status"] = "complete"
    summary["completed_at_utc"] = _utc_now()
    _write_timed(manifest_path, summary)
    return summary
