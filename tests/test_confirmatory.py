import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from ff_study.model import ARMS, FFNetwork, ModelConfig
from ff_study.records import configuration_hash, source_fingerprint, write_json_atomic


def api():
    try:
        from ff_study import confirmatory
    except ImportError:
        pytest.fail("The locked confirmatory scorer is not implemented")
    return confirmatory


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def enrolled(tmp_path):
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "fixture.py").write_text("# immutable scoring source fixture\n")
    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    analysis = tmp_path / "analysis.md"
    analysis.write_text("Two primary paired contrasts; five seeds; 97.5% paired-t intervals.\n")
    run_root = tmp_path / "training"
    configs = []
    for dataset in ("mnist", "fashion_mnist"):
        config = {
            "purpose": "primary_training_matrix", "dataset": dataset,
            "arms": list(ARMS), "seeds": list(range(5)), "hidden_sizes": [12],
            "epochs": 1, "lr": 0.03, "threshold": 2.0, "batch_size": 6,
            "train_limit": 6, "validation_limit": 4, "device": "cpu",
            "evaluation_batch_size": 4,
        }
        config_id = dataset
        directory = run_root / config_id
        directory.mkdir(parents=True)
        train_ids = np.arange(6, dtype="<i8")
        validation_ids = np.arange(6, 10, dtype="<i8")
        arrays = {
            "train_x": {"shape": [6, 12], "dtype": "<f4", "sha256": "fixture-train-x"},
            "train_y": {"shape": [6], "dtype": "<i8", "sha256": "fixture-train-y"},
            "validation_x": {"shape": [4, 12], "dtype": "<f4", "sha256": "fixture-val-x"},
            "validation_y": {"shape": [4], "dtype": "<i8", "sha256": "fixture-val-y"},
            "train_ids": {"shape": [6], "dtype": "<i8", "sha256": hashlib.sha256(train_ids.tobytes()).hexdigest()},
            "validation_ids": {"shape": [4], "dtype": "<i8", "sha256": hashlib.sha256(validation_ids.tobytes()).hexdigest()},
        }
        data_hash = configuration_hash({"manifest": {"fixture": True}, "arrays": arrays})
        entry = {
            "id": config_id, "config": config, "config_sha256": configuration_hash(config),
            "training_source_sha256": "independent-training-snapshot",
            "train_ids_sha256": arrays["train_ids"]["sha256"],
            "validation_ids_sha256": arrays["validation_ids"]["sha256"],
            "data_sha256": data_hash,
        }
        configs.append(entry)
        names = []
        for seed in config["seeds"]:
            for arm in config["arms"]:
                name = f"{arm}-seed-{seed}"
                names.append(name)
                run_dir = directory / name
                run_dir.mkdir()
                model_config = ModelConfig(input_dim=12, hidden_sizes=(12,), epochs=1,
                                           lr=0.03, threshold=2.0, arm=arm, seed=seed)
                network = FFNetwork(model_config)
                checkpoint = run_dir / "checkpoint-00001.pt"
                torch.save({
                    "epoch": 1, "model": network.state_dict(),
                    "optimizers": [optimizer.state_dict() for optimizer in network.optimizers],
                    "generators": {key: getattr(network, key).get_state() for key in
                                   ("negative_generator", "mining_generator", "shuffle_generator")},
                }, checkpoint)
                record = {
                    "status": "complete", "config_sha256": entry["config_sha256"],
                    "source_sha256": entry["training_source_sha256"],
                    "training_source_sha256": entry["training_source_sha256"],
                    "data_sha256": data_hash, "arm": arm, "seed": seed, "epochs": 1,
                    "model_config": asdict(model_config), "train_count": 6, "validation_count": 4,
                    "official_test_evaluated": False,
                    "epoch_records": [{"epoch": 1, "loss": 1.0}],
                    "checkpoint_file": checkpoint.name, "checkpoint_sha256": digest(checkpoint),
                }
                write_json_atomic(run_dir / "run.json", record)
        write_json_atomic(directory / "matrix.json", {
            "status": "complete", "config": config, "config_sha256": entry["config_sha256"],
            "source_sha256": entry["training_source_sha256"],
            "training_source_sha256": entry["training_source_sha256"],
            "data_sha256": data_hash, "data_arrays": arrays,
            "official_test_evaluated": False, "runs": names,
        })
    registration = tmp_path / "registration.json"
    write_json_atomic(registration, {
        "schema": "ff-study-registration-v1", "configs": configs,
        "analysis_sha256": digest(analysis),
    })
    return {"registration": registration, "analysis": analysis, "run_root": run_root,
            "project": project, "prescore": tmp_path / "prescore.json", "root": tmp_path}


def freeze(enrolled):
    return api().freeze_for_scoring(
        enrolled["registration"], enrolled["analysis"], enrolled["run_root"],
        enrolled["prescore"], project_root=enrolled["project"],
    )


def fixture_loader(dataset, data_root):
    rng = np.random.default_rng(4)
    return {"images": rng.random((6, 12), dtype=np.float32),
            "labels": np.arange(6, dtype=np.int64), "ids": np.arange(6, dtype=np.int64),
            "provenance": {"dataset": dataset, "fixture": True}}


def test_prescore_locks_all_states_and_independent_training_scoring_sources(enrolled):
    result = freeze(enrolled)
    assert result["schema"] == "ff-study-prescore-v1"
    assert result["registration_sha256"] == digest(enrolled["registration"])
    assert len(result["runs"]) == 30
    assert len(result["matrices"]) == 2
    assert result["scoring_source_sha256"] != "independent-training-snapshot"
    assert all(item["training_source_sha256"] == "independent-training-snapshot"
               for item in result["runs"])
    assert result["scoring_device"] == "cpu"
    with pytest.raises(ValueError, match="exists"):
        freeze(enrolled)


def test_stale_loaded_scoring_module_is_rejected_before_test_access(enrolled):
    module = api()
    from ff_study import data, model, records, scoring

    package = enrolled["project"] / "src" / "ff_study"
    package.mkdir()
    for source in (module, data, model, records):
        loaded = Path(source.__file__)
        (package / loaded.name).write_bytes(loaded.read_bytes())
    (package / "scoring.py").write_text("# differs from the executed scoring module\n")
    with pytest.raises(ValueError, match="Loaded scoring module.*scoring.py"):
        freeze(enrolled)


def test_scoring_model_must_match_the_registered_training_snapshot(enrolled):
    training = enrolled["root"] / "training-source"
    (training / "src" / "ff_study").mkdir(parents=True)
    (training / "src" / "ff_study" / "model.py").write_text("# different inference semantics\n")
    registration = json.loads(enrolled["registration"].read_text())
    registration["training_source_path"] = str(training)
    for entry in registration["configs"]:
        entry["training_source_sha256"] = source_fingerprint(training)
    write_json_atomic(enrolled["registration"], registration)
    with pytest.raises(ValueError, match="model.*training snapshot"):
        api()._registration(enrolled["registration"], Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("problem", ["missing_run", "incomplete", "wrong_config", "split", "checkpoint"])
def test_freeze_rejects_invalid_training_before_test_access(enrolled, problem):
    matrix_path = enrolled["run_root"] / "mnist" / "matrix.json"
    run_dir = enrolled["run_root"] / "mnist" / "ff_matched-seed-0"
    if problem == "missing_run":
        (run_dir / "run.json").unlink()
    elif problem == "split":
        matrix = json.loads(matrix_path.read_text())
        matrix["data_arrays"]["train_ids"]["sha256"] = "changed"
        write_json_atomic(matrix_path, matrix)
    elif problem == "checkpoint":
        checkpoint = run_dir / "checkpoint-00001.pt"
        checkpoint.write_bytes(checkpoint.read_bytes() + b"corruption")
    else:
        record_path = run_dir / "run.json"
        record = json.loads(record_path.read_text())
        if problem == "incomplete":
            record["status"] = "running"
        else:
            record["model_config"]["lr"] = 0.1
        write_json_atomic(record_path, record)
    with pytest.raises((ValueError, FileNotFoundError)):
        freeze(enrolled)
    assert not enrolled["prescore"].exists()


@pytest.mark.parametrize("target", ["registration", "analysis", "source", "matrix", "record", "checkpoint", "enrollment"])
def test_every_gate_is_checked_before_test_loader(enrolled, target):
    freeze(enrolled)
    if target in ("registration", "analysis"):
        path = enrolled[target]
        path.write_bytes(path.read_bytes() + b"\n")
    elif target == "source":
        (enrolled["project"] / "src" / "fixture.py").write_text("# changed\n")
    elif target == "enrollment":
        prescore = json.loads(enrolled["prescore"].read_text())
        prescore["runs"].pop()
        write_json_atomic(enrolled["prescore"], prescore)
    else:
        paths = {
            "matrix": enrolled["run_root"] / "mnist" / "matrix.json",
            "record": enrolled["run_root"] / "mnist" / "ff_matched-seed-0" / "run.json",
            "checkpoint": enrolled["run_root"] / "mnist" / "ff_matched-seed-0" / "checkpoint-00001.pt",
        }
        path = paths[target]
        path.write_bytes(path.read_bytes() + b"corruption")

    def forbidden(*args, **kwargs):
        pytest.fail("Test loader was called before the frozen inputs were validated")

    with pytest.raises((ValueError, json.JSONDecodeError)):
        api().score_confirmatory(enrolled["registration"], enrolled["prescore"],
                                 enrolled["root"] / "scores", fixture_loader=forbidden,
                                 project_root=enrolled["project"])


def test_fixture_scoring_saves_paired_raw_outputs_and_truthful_provenance(enrolled):
    freeze(enrolled)
    calls = []

    def loader(dataset, data_root):
        calls.append(dataset)
        return fixture_loader(dataset, data_root)

    output = enrolled["root"] / "scores"
    result = api().score_confirmatory(enrolled["registration"], enrolled["prescore"], output,
                                      fixture_loader=loader, project_root=enrolled["project"])
    assert sorted(calls) == ["fashion_mnist", "mnist"]
    assert result["status"] == "complete"
    assert result["evaluation_kind"] == "fixture"
    assert result["official_test_evaluated"] is False
    assert len(result["runs"]) == 30
    assert len(result["primary"]) == len(result["secondary"]) == 2
    for run in result["runs"]:
        with np.load(output / run["predictions_file"], allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["test_ids"], np.arange(6))
            np.testing.assert_array_equal(saved["labels"], np.arange(6))
            assert saved["scores"].shape == (6, 10)
            np.testing.assert_array_equal(saved["predicted"], saved["scores"].argmax(1))
            assert run["accuracy"] == pytest.approx((saved["predicted"] == saved["labels"]).mean())
    assert (output / "accuracies.csv").exists()
    assert (output / "paired_effects.csv").exists()
    assert all(item["confidence"] == 0.975 and item["seed_count"] == 5 for item in result["primary"])
    assert all(item["role"] == "secondary_descriptive" for item in result["secondary"])
    assert result["uncertainty_target"] == "training_seed_variation_conditional_on_fixed_benchmark"


def test_misaligned_fixture_ids_are_rejected(enrolled):
    freeze(enrolled)

    def duplicate_ids(dataset, data_root):
        value = fixture_loader(dataset, data_root)
        value["ids"][:] = 0
        return value

    with pytest.raises(ValueError, match="IDs"):
        api().score_confirmatory(enrolled["registration"], enrolled["prescore"],
                                 enrolled["root"] / "scores", fixture_loader=duplicate_ids,
                                 project_root=enrolled["project"])


def test_paired_interval_uses_seed_differences_and_two_primary_contrast_correction():
    function = api().paired_accuracy_summary
    baseline = [0.70, 0.71, 0.72, 0.73, 0.74]
    method = [0.71, 0.73, 0.75, 0.77, 0.79]
    summary = function(method, baseline, confidence=0.975)
    assert summary["differences_pp"] == pytest.approx([1, 2, 3, 4, 5])
    assert summary["mean_difference_pp"] == pytest.approx(3)
    assert summary["sd_difference_pp"] == pytest.approx(np.sqrt(2.5))
    assert summary["critical_t"] == pytest.approx(3.495405932516, rel=1e-9)
    half_width = summary["critical_t"] * np.sqrt(2.5) / np.sqrt(5)
    assert summary["interval_pp"] == pytest.approx([3 - half_width, 3 + half_width])
    assert summary["interval_assumption"] == "approximately_normal_independent_paired_seed_differences"


def test_zero_seed_variance_does_not_claim_zero_uncertainty():
    summary = api().paired_accuracy_summary([0.75] * 5, [0.70] * 5, confidence=0.975)
    assert summary["mean_difference_pp"] == pytest.approx(5)
    assert summary["zero_observed_seed_variance"] is True
    assert summary["interval_pp"] is None
    assert summary["interval_status"] == "not_reported_zero_observed_seed_variance"


def test_test_resources_are_official_test_only():
    for dataset in ("mnist", "fashion_mnist"):
        resources = api().test_resources(dataset)
        assert len(resources) == 2
        assert all(item["filename"].startswith("t10k-") for item in resources)
        assert all(item["url"].startswith("https://") for item in resources)
    assert api().test_resources("mnist")[0]["md5"] == "9fb629c4189551a2d022fa330f9573f3"
    assert api().test_resources("fashion_mnist")[1]["md5"] == "bb300cfdad3c16e7a12a480ee83cd310"


def test_official_loader_verifies_cached_idx_and_normalizes_without_network(tmp_path, monkeypatch):
    import struct
    module = api()
    images = np.zeros((10_000, 28, 28), dtype=np.uint8)
    images[:, 0, 0] = 255
    labels = np.arange(10_000, dtype=np.int64).astype(np.uint8) % 10
    contents = [gzip.compress(struct.pack(">IIII", 2051, 10_000, 28, 28) + images.tobytes(), mtime=0),
                gzip.compress(struct.pack(">II", 2049, 10_000) + labels.tobytes(), mtime=0)]
    monkeypatch.setitem(module._TEST, "mnist", (
        "https://example.invalid/", *[hashlib.md5(content).hexdigest() for content in contents]
    ))
    directory = tmp_path / "mnist" / "official_test"
    directory.mkdir(parents=True)
    for resource, content in zip(module.test_resources("mnist"), contents):
        (directory / resource["filename"]).write_bytes(content)

    def forbidden(*args, **kwargs):
        pytest.fail("Verified cached test resources must not be downloaded again")

    monkeypatch.setattr(module.requests, "get", forbidden)
    loaded = module._load_official_test("mnist", tmp_path)
    assert loaded["images"].shape == (10_000, 784)
    assert loaded["images"].dtype == np.float32
    assert loaded["images"][0, 0] == 1
    assert loaded["provenance"]["official_test"] is True
    assert all(resource["sha256"] for resource in loaded["provenance"]["resources"])
    path = directory / module.test_resources("mnist")[0]["filename"]
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        module._load_official_test("mnist", tmp_path)
