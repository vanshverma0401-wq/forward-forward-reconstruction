"""Prediction records and paired estimates for a validated scoring freeze."""

from __future__ import annotations

import csv
import hashlib
import io
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from .model import FFNetwork, ModelConfig
from .records import write_json_atomic


def paired_accuracy_summary(method_accuracy, baseline_accuracy, *, confidence=0.975) -> dict:
    method = np.asarray(method_accuracy, dtype=float)
    baseline = np.asarray(baseline_accuracy, dtype=float)
    if method.ndim != 1 or method.shape != baseline.shape or len(method) < 2:
        raise ValueError("Paired accuracy vectors must contain the same two or more seeds")
    if not 0 < confidence < 1 or any(np.any(~np.isfinite(a) | (a < 0) | (a > 1)) for a in (method, baseline)):
        raise ValueError("Accuracies and confidence must be finite probabilities")
    differences = 100 * (method - baseline)
    n = len(differences)
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1))
    critical = float(t.ppf((1 + confidence) / 2, df=n - 1))
    zero_variance = sd < 1e-12
    half_width = float(critical * sd / np.sqrt(n))
    return {
        "seed_count": n, "confidence": confidence, "differences_pp": differences.tolist(),
        "mean_difference_pp": mean, "sd_difference_pp": 0.0 if zero_variance else sd,
        "min_difference_pp": float(differences.min()), "max_difference_pp": float(differences.max()),
        "critical_t": critical, "interval_pp": None if zero_variance else [mean - half_width, mean + half_width],
        "zero_observed_seed_variance": zero_variance,
        "interval_assumption": "approximately_normal_independent_paired_seed_differences",
        "interval_status": "not_reported_zero_observed_seed_variance" if zero_variance else "approximate",
    }


def _held_out_arrays(data: dict, input_dim: int):
    images = np.asarray(data["images"], dtype=np.float32)
    labels = np.asarray(data["labels"])
    ids = np.asarray(data["ids"])
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError("Test IDs must be unique and retain original zero-based order")
    if labels.shape != ids.shape or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels > 9)):
        raise ValueError("Test labels must be integer classes aligned with test IDs")
    if not len(ids) or images.shape != (len(ids), input_dim) or not np.isfinite(images).all():
        raise ValueError("Test images must be finite and aligned with test IDs and the model")
    return torch.from_numpy(images), labels, ids


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def score_validated(validated: dict, output: Path, *, data_root=None, fixture_loader=None) -> dict:
    """Materialize test scores after the caller verifies every enrolled fit."""
    from .confirmatory import _load_official_test

    loader = fixture_loader or _load_official_test
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Scoring output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    device = validated["scoring_device"]
    result = {
        "status": "complete", "evaluation_kind": "fixture" if fixture_loader else "official",
        "official_test_evaluated": fixture_loader is None, "scoring_device": device,
        "torch_version": torch.__version__,
        "registration_sha256": validated["registration_sha256"],
        "prescore_sha256": validated["prescore_sha256"],
        "scoring_source_sha256": validated["scoring_source_sha256"],
        "uncertainty_target": "training_seed_variation_conditional_on_fixed_benchmark",
        "test_provenance": {}, "runs": [], "primary": [], "secondary": [],
    }
    with tempfile.TemporaryDirectory(prefix=".scoring-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        for entry in validated["registration"]["configs"]:
            config = entry["config"]
            dataset = config["dataset"]
            runs = [run for run in validated["runs"] if run["config_id"] == entry["id"]]
            held_out = loader(dataset, data_root)
            result["test_provenance"][dataset] = held_out["provenance"]
            images, labels, ids = _held_out_arrays(held_out, runs[0]["model_config"]["input_dim"])
            dataset_output = stage / dataset
            dataset_output.mkdir()
            accuracies = {}
            for run in runs:
                network = FFNetwork(ModelConfig(**run["model_config"]), device=device)
                checkpoint = Path(run["checkpoint_path"])
                checkpoint_bytes = checkpoint.read_bytes()
                if hashlib.sha256(checkpoint_bytes).hexdigest() != run["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint changed during scoring: {checkpoint}")
                state = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
                network.load_state_dict(state["model"])
                network.eval()
                scores = network.candidate_scores(images, batch_size=config["evaluation_batch_size"]).cpu().numpy()
                if scores.shape != (len(ids), 10) or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid candidate scores: {dataset} {run['arm']} seed {run['seed']}")
                prediction = scores.argmax(axis=1)
                correct = int(np.count_nonzero(prediction == labels))
                arm, seed = run["arm"], run["seed"]
                predictions = dataset_output / f"{arm}-seed-{seed}.npz"
                np.savez_compressed(predictions, test_ids=ids, labels=labels, predicted=prediction, scores=scores)
                row = {
                    "dataset": dataset, "arm": arm, "seed": seed, "accuracy": correct / len(ids),
                    "correct": correct, "count": len(ids), "predictions_file": str(predictions.relative_to(stage)),
                    "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
                    "config_sha256": entry["config_sha256"], "training_source_sha256": entry["training_source_sha256"],
                    "data_sha256": run.get("data_sha256"),
                    "run_record_sha256": run["run_record_sha256"], "checkpoint_sha256": run["checkpoint_sha256"],
                }
                result["runs"].append(row)
                accuracies[(arm, seed)] = row["accuracy"]
            seeds = config["seeds"]
            method = [accuracies[("amsga", seed)] for seed in seeds]
            for comparison, baseline in (("primary", "ff_matched"), ("secondary", "amsga_local")):
                summary = paired_accuracy_summary(method, [accuracies[(baseline, seed)] for seed in seeds],
                                                  confidence=0.975 if comparison == "primary" else 0.95)
                result[comparison].append({"dataset": dataset, "method": "amsga", "baseline": baseline,
                                           "role": "primary" if comparison == "primary" else "secondary_descriptive",
                                           "seeds": seeds, **summary})
        _write_csv(stage / "accuracies.csv", ["dataset", "arm", "seed", "accuracy", "correct", "count",
                                             "predictions_file", "predictions_sha256", "checkpoint_sha256"],
                   result["runs"])
        effects = []
        for summary in result["primary"] + result["secondary"]:
            low, high = summary["interval_pp"] or (None, None)
            effects.append({**summary, "interval_low_pp": low, "interval_high_pp": high})
        _write_csv(stage / "paired_effects.csv", ["dataset", "role", "method", "baseline", "seed_count",
                                                 "mean_difference_pp", "sd_difference_pp", "min_difference_pp",
                                                 "max_difference_pp", "confidence", "interval_low_pp",
                                                 "interval_high_pp", "interval_status"], effects)
        write_json_atomic(stage / "result.json", result)
        stage.rename(output)
    return result
