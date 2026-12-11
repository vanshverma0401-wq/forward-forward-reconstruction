import json

import pytest


def test_cli_refuses_final_test_purpose_without_network_or_outputs(tmp_path, monkeypatch):
    from ff_study.cli import main
    from ff_study import data

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"purpose": "confirmatory_test"}))

    def forbid_network(*args, **kwargs):
        raise AssertionError("Invalid purpose must fail before any source access")

    monkeypatch.setattr(data.requests, "get", forbid_network)
    with pytest.raises(ValueError, match="validation_only_pilot"):
        main(["pilot", "--config", str(path), "--output", str(tmp_path / "output")])
    assert not (tmp_path / "output").exists()
