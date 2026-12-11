import json

import pytest


def test_config_hash_ignores_key_order_but_detects_budget_changes():
    from ff_study.records import configuration_hash

    assert configuration_hash({"seed": 2, "epochs": 10}) == configuration_hash({"epochs": 10, "seed": 2})
    assert configuration_hash({"epochs": 10}) != configuration_hash({"epochs": 11})


def test_nonfinite_config_is_rejected():
    from ff_study.records import configuration_hash

    with pytest.raises(ValueError):
        configuration_hash({"lr": float("nan")})


def test_run_record_writes_complete_json_without_partial_files(tmp_path):
    from ff_study.records import write_json_atomic

    p = tmp_path / "new" / "record.json"
    write_json_atomic(p, {"complete": False, "epochs": [1]})
    assert json.loads(p.read_text()) == {"complete": False, "epochs": [1]}
    assert list(p.parent.iterdir()) == [p]


def test_completed_run_requires_exact_keys_and_matching_fingerprint():
    from ff_study.records import validate_completed

    expected = {"config_sha256": "abc", "arm": "ff_matched", "seed": 3, "epochs": 2}
    record = {**expected, "status": "complete", "epoch_records": [{"epoch": 1}, {"epoch": 2}]}
    validate_completed(record, expected)
    with pytest.raises(ValueError):
        validate_completed({**record, "config_sha256": "different"}, expected)
    with pytest.raises(ValueError):
        validate_completed({**record, "epoch_records": [{"epoch": 1}]}, expected)


def test_source_fingerprint_tracks_code_and_not_data(tmp_path):
    from ff_study.records import source_fingerprint

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("a = 1\n")
    (tmp_path / "uv.lock").write_text("locked\n")
    first = source_fingerprint(tmp_path)
    (tmp_path / "data.csv").write_text("private,raw\n")
    assert source_fingerprint(tmp_path) == first
    (tmp_path / "src" / "a.py").write_text("a = 2\n")
    assert source_fingerprint(tmp_path) != first
