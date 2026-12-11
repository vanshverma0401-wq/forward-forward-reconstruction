"""Run the locally frozen enrollment, resuming at committed checkpoints."""

import argparse
import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ff_study.records import configuration_hash, source_fingerprint, write_json_atomic
from ff_study.runner import run_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    registration_path = experiment / "registration.json"
    registration_bytes = registration_path.read_bytes()
    registration = json.loads(registration_bytes)
    if registration["schema"] != "ff-study-registration-v1":
        raise ValueError("Unknown registration schema")
    snapshot = Path.cwd()
    source = source_fingerprint(snapshot)
    analysis_hash = hashlib.sha256((snapshot / "ANALYSIS_PLAN.md").read_bytes()).hexdigest()
    if analysis_hash != registration["analysis_sha256"]:
        raise ValueError("Frozen analysis plan differs")

    with (experiment / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for entry in registration["configs"]:
            config = entry["config"]
            if source != entry["training_source_sha256"] or configuration_hash(config) != entry["config_sha256"]:
                raise ValueError("Frozen training source or configuration differs")
            data_manifest = json.loads((args.data_root / config["dataset"] / "manifest.json").read_text())
            for key in ("train_ids_sha256", "validation_ids_sha256"):
                if data_manifest[key] != entry[key]:
                    raise ValueError(f"Enrolled data split differs: {config['dataset']} {key}")

        status_path = experiment / "training-status.json"
        status = {
            "status": "running",
            "registration_sha256": hashlib.sha256(registration_bytes).hexdigest(),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_datasets": [],
        }
        write_json_atomic(status_path, status)
        try:
            for entry in registration["configs"]:
                name = entry["id"]
                run_matrix(entry["config"], experiment / name, data_root=args.data_root,
                           progress=lambda message: print(f"{name} {message}", flush=True))
                status["completed_datasets"].append(name)
                status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
                write_json_atomic(status_path, status)
            status["status"] = "complete"
        except Exception as error:
            status["status"] = "failed"
            status["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json_atomic(status_path, status)


if __name__ == "__main__":
    main()
