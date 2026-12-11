import json

import numpy as np
import pytest
import torch


def fixture_data():
    rng = np.random.default_rng(12)
    return {
        "train_x": rng.random((24, 12), dtype=np.float32),
        "train_y": np.arange(24, dtype=np.int64) % 10,
        "validation_x": rng.random((8, 12), dtype=np.float32),
        "validation_y": np.arange(8, dtype=np.int64) % 10,
        "manifest": {"fixture": True, "train_count": 24, "validation_count": 8},
    }


def fixture_config():
    return {
        "purpose": "validation_only_pilot", "dataset": "fixture",
        "arms": ["ff_matched", "amsga", "amsga_local"], "seeds": [9001],
        "hidden_sizes": [12], "epochs": 3, "lr": 0.03, "threshold": 2.0,
        "batch_size": 12, "train_limit": 24, "validation_limit": 8,
        "device": "cpu", "evaluation_batch_size": 8,
    }


def checkpoint_path(directory):
    record = json.loads((directory / "run.json").read_text())
    return directory / record.get("checkpoint_file", "checkpoint.pt")


def test_interrupted_pilot_resumes_to_identical_cpu_weights_and_metrics(tmp_path):
    from ff_study.runner import run_pilot

    config, data = fixture_config(), fixture_data()
    full = run_pilot(config, tmp_path / "full", data=data)
    paused = run_pilot(config, tmp_path / "resumed", data=data, stop_after_epoch=1)
    assert paused["status"] == "paused"
    resumed = run_pilot(config, tmp_path / "resumed", data=data)
    assert full["status"] == resumed["status"] == "complete"
    assert len(resumed["runs"]) == 3
    for run in full["runs"]:
        left = torch.load(checkpoint_path(tmp_path / "full" / run), weights_only=True)
        right = torch.load(checkpoint_path(tmp_path / "resumed" / run), weights_only=True)
        for key in left["model"]:
            torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)
        a = json.loads((tmp_path / "full" / run / "run.json").read_text())
        b = json.loads((tmp_path / "resumed" / run / "run.json").read_text())
        assert a["validation_accuracy"] == b["validation_accuracy"]
        assert [e["loss"] for e in a["epoch_records"]] == [e["loss"] for e in b["epoch_records"]]


def test_pilot_rejects_changed_config_and_corrupted_checkpoint(tmp_path):
    from ff_study.runner import run_pilot

    config, data = fixture_config(), fixture_data()
    run_pilot(config, tmp_path / "config", data=data, stop_after_epoch=1)
    with pytest.raises(ValueError, match="configuration"):
        run_pilot({**config, "epochs": 4}, tmp_path / "config", data=data)
    summary = run_pilot(config, tmp_path / "corrupt", data=data, stop_after_epoch=1)
    path = checkpoint_path(tmp_path / "corrupt" / summary["runs"][0])
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        run_pilot(config, tmp_path / "corrupt", data=data)


def test_pilot_records_validation_only_and_reuses_complete_runs(tmp_path):
    from ff_study.runner import run_pilot

    config = fixture_config()
    first = run_pilot(config, tmp_path, data=fixture_data())
    second = run_pilot(config, tmp_path, data=fixture_data())
    assert first["runs"] == second["runs"]
    assert second["official_test_evaluated"] is False
    for run in second["runs"]:
        record = json.loads((tmp_path / run / "run.json").read_text())
        assert record["status"] == "complete"
        assert 0 <= record["validation_accuracy"] <= 1
        assert record["train_count"] == 24
        assert record["validation_count"] == 8
        assert len(list((tmp_path / run).glob("checkpoint-*.pt"))) == 1


def test_interruption_between_checkpoint_and_record_preserves_resume(tmp_path, monkeypatch):
    from ff_study import runner

    config, data = fixture_config(), fixture_data()
    runner.run_pilot(config, tmp_path, data=data, stop_after_epoch=1)
    original_write = runner.write_json_atomic
    with monkeypatch.context() as scoped:
        def interrupt_record(path, content):
            if path.name == "run.json" and len(content["epoch_records"]) == 2:
                raise OSError("Simulated crash after checkpoint, before record")
            return original_write(path, content)

        scoped.setattr(runner, "write_json_atomic", interrupt_record)
        with pytest.raises(OSError, match="Simulated crash"):
            runner.run_pilot(config, tmp_path, data=data)
    assert runner.run_pilot(config, tmp_path, data=data)["status"] == "complete"


@pytest.mark.parametrize("paused", [True, False])
def test_changed_array_with_unchanged_manifest_is_rejected(tmp_path, paused):
    from ff_study.runner import run_pilot

    config, data = fixture_config(), fixture_data()
    run_pilot(config, tmp_path, data=data, stop_after_epoch=1 if paused else None)
    data["train_x"][0, 11] += 0.5
    with pytest.raises(ValueError, match="data differs"):
        run_pilot(config, tmp_path, data=data)


def test_epoch_loss_weights_a_short_final_batch_by_sample_count(tmp_path):
    from ff_study.model import FFNetwork, ModelConfig
    from ff_study.runner import run_pilot

    config = {**fixture_config(), "epochs": 1, "batch_size": 10, "arms": ["ff_matched"]}
    data = fixture_data()
    network = FFNetwork(ModelConfig(input_dim=12, hidden_sizes=(12,), epochs=1, seed=9001))
    x, y = torch.from_numpy(data["train_x"]), torch.from_numpy(data["train_y"])
    order = torch.randperm(24, generator=network.shuffle_generator)
    expected = 0.0
    for start in range(0, 24, 10):
        ids = order[start:start + 10]
        expected += network.train_batch(x[ids], y[ids], 0)["loss"] * len(ids) / 24
    summary = run_pilot(config, tmp_path, data=data)
    record = json.loads((tmp_path / summary["runs"][0] / "run.json").read_text())
    assert record["epoch_records"][0]["loss"] == pytest.approx(expected, abs=1e-12)


def test_project_root_is_found_from_working_tree_not_installed_package(tmp_path):
    from ff_study.runner import find_project_root

    (tmp_path / "src" / "ff_study").mkdir(parents=True)
    (tmp_path / "src" / "ff_study" / "model.py").write_text("# project marker\n")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    assert find_project_root(tmp_path / "src" / "ff_study") == tmp_path
    with pytest.raises(ValueError, match="project root"):
        find_project_root(tmp_path.parent)


def test_checkpoint_interval_commits_only_at_boundaries_and_resumes(tmp_path, monkeypatch):
    from ff_study import runner

    config = {**fixture_config(), "epochs": 4, "arms": ["ff_matched"], "checkpoint_interval": 3}
    writes = []
    original_write = runner.write_json_atomic

    def observe_write(path, content):
        if path.name == "run.json":
            writes.append(len(content["epoch_records"]))
        return original_write(path, content)

    monkeypatch.setattr(runner, "write_json_atomic", observe_write)
    full = runner.run_pilot(config, tmp_path / "full", data=fixture_data())
    assert writes == [3, 4, 4]
    runner.run_pilot(config, tmp_path / "resumed", data=fixture_data(), stop_after_epoch=2)
    resumed = runner.run_pilot(config, tmp_path / "resumed", data=fixture_data())
    a = json.loads((tmp_path / "full" / full["runs"][0] / "run.json").read_text())
    b = json.loads((tmp_path / "resumed" / resumed["runs"][0] / "run.json").read_text())
    assert [r["loss"] for r in a["epoch_records"]] == [r["loss"] for r in b["epoch_records"]]


def test_primary_matrix_uses_separate_manifest_and_explicit_training_identity(tmp_path):
    from datetime import datetime, timezone
    from ff_study import runner

    config = {**fixture_config(), "purpose": "primary_training_matrix", "epochs": 1,
              "seeds": [42, 43], "checkpoint_interval": 25}
    result = runner.run_matrix(config, tmp_path, data=fixture_data())
    assert result["status"] == "complete"
    assert len(result["runs"]) == 6
    assert not (tmp_path / "pilot.json").exists()
    saved = json.loads((tmp_path / "matrix.json").read_text())
    assert saved["official_test_evaluated"] is False
    assert saved["training_source_sha256"] == saved["source_sha256"]
    assert datetime.fromisoformat(saved["started_at_utc"]).utcoffset() == timezone.utc.utcoffset(None)
    assert datetime.fromisoformat(saved["completed_at_utc"]) >= datetime.fromisoformat(saved["started_at_utc"])
    for run in saved["runs"]:
        record = json.loads((tmp_path / run / "run.json").read_text())
        assert record["training_source_sha256"] == saved["training_source_sha256"]
        assert record["data_sha256"] == saved["data_sha256"]
        assert record["official_test_evaluated"] is False
        assert record["training_seconds"] == sum(row["seconds"] for row in record["epoch_records"])
        assert datetime.fromisoformat(record["completed_at_utc"]) >= datetime.fromisoformat(record["started_at_utc"])


def test_primary_matrix_resumes_with_identical_weights_and_pair_keys(tmp_path):
    from ff_study import runner

    config = {**fixture_config(), "purpose": "primary_training_matrix", "checkpoint_interval": 25}
    full = runner.run_matrix(config, tmp_path / "full", data=fixture_data())
    paused = runner.run_matrix(config, tmp_path / "resumed", data=fixture_data(), stop_after_epoch=2)
    assert paused["status"] == "paused"
    resumed = runner.run_matrix(config, tmp_path / "resumed", data=fixture_data())
    assert full["runs"] == resumed["runs"]
    for run in full["runs"]:
        left = torch.load(checkpoint_path(tmp_path / "full" / run), weights_only=True)
        right = torch.load(checkpoint_path(tmp_path / "resumed" / run), weights_only=True)
        for key in left["model"]:
            torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cuda", "cuda:0"])
def test_primary_matrix_rejects_unavailable_cuda_before_starting(tmp_path, monkeypatch, device):
    from ff_study import runner

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = {**fixture_config(), "purpose": "primary_training_matrix", "device": device}
    with pytest.raises(ValueError, match="device unavailable"):
        runner.run_matrix(config, tmp_path, data=fixture_data())
    assert not (tmp_path / "matrix.json").exists()


def test_cuda_sync_and_memory_metadata_use_the_explicit_device(monkeypatch):
    from ff_study import runner

    called = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: called.append(str(device)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 11)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 22)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 33)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 44)
    runner._sync("cuda:1")
    assert called == ["cuda:1"]
    memory = runner._device_memory("cuda:1")
    assert memory == {"cuda_current_allocated_bytes": 11, "cuda_current_reserved_bytes": 22,
                      "cuda_peak_allocated_bytes": 33, "cuda_peak_reserved_bytes": 44}


def test_matrix_and_pilot_purposes_cannot_be_interchanged(tmp_path):
    from ff_study import runner

    with pytest.raises(ValueError, match="primary_training_matrix"):
        runner.run_matrix(fixture_config(), tmp_path, data=fixture_data())
    with pytest.raises(ValueError, match="validation_only_pilot"):
        runner.run_pilot({**fixture_config(), "purpose": "primary_training_matrix"},
                         tmp_path, data=fixture_data())


@pytest.mark.parametrize("field,new_value", [
    ("torch", "changed-torch"), ("python", "changed-python"),
    ("platform", "changed-platform"), ("device", "cuda:1"),
    ("cuda_runtime", "changed-cuda"), ("cuda_device_name", "A100"),
    ("cuda_total_memory_bytes", 80_000_000_000), ("cuda_compute_capability", [8, 0]),
])
def test_matrix_runtime_change_is_rejected_before_data_access_and_summary_write(
        tmp_path, monkeypatch, field, new_value):
    from ff_study import runner

    original = {"torch": "fixture-torch", "python": "fixture-python",
                "platform": "fixture-platform", "device": "cuda:0",
                "cuda_runtime": "12.4", "cuda_device_name": "T4",
                "cuda_total_memory_bytes": 16_000_000_000, "cuda_compute_capability": [7, 5]}
    # Hardware-independent fixture: train on CPU while exercising recorded CUDA identity.
    monkeypatch.setattr(runner, "_device_environment", lambda device: dict(original))
    config = {**fixture_config(), "purpose": "primary_training_matrix", "arms": ["ff_matched"]}
    runner.run_matrix(config, tmp_path, data=fixture_data(), stop_after_epoch=1)
    previous_bytes = (tmp_path / "matrix.json").read_bytes()
    monkeypatch.setattr(runner, "_device_environment", lambda device: {**original, field: new_value})

    def forbidden_data_access(*args, **kwargs):
        pytest.fail("Runtime identity must be checked before loading data")

    monkeypatch.setattr(runner, "load_training", forbidden_data_access)
    with pytest.raises(ValueError, match="runtime environment differs"):
        runner.run_matrix(config, tmp_path)
    assert (tmp_path / "matrix.json").read_bytes() == previous_bytes


def test_legacy_pilot_without_environment_can_resume(tmp_path):
    from ff_study import runner

    config = {**fixture_config(), "arms": ["ff_matched"]}
    runner.run_pilot(config, tmp_path, data=fixture_data(), stop_after_epoch=1)
    path = tmp_path / "pilot.json"
    previous = json.loads(path.read_text())
    previous.pop("environment")
    path.write_text(json.dumps(previous))
    assert runner.run_pilot(config, tmp_path, data=fixture_data())["status"] == "complete"


def test_pilot_checks_recorded_environment_fields_without_requiring_new_metadata(tmp_path, monkeypatch):
    from ff_study import runner

    config = {**fixture_config(), "arms": ["ff_matched"]}
    runner.run_pilot(config, tmp_path, data=fixture_data(), stop_after_epoch=1)
    previous_bytes = (tmp_path / "pilot.json").read_bytes()
    current = runner._device_environment("cpu")
    monkeypatch.setattr(runner, "_device_environment", lambda device: {**current, "torch": "changed"})
    with pytest.raises(ValueError, match="runtime environment differs"):
        runner.run_pilot(config, tmp_path, data=fixture_data())
    assert (tmp_path / "pilot.json").read_bytes() == previous_bytes
