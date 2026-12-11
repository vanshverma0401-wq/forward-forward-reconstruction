"""Training, validation and dataset preparation commands."""

import argparse
import json
from pathlib import Path

from .data import prepare_training
from .runner import find_project_root, run_matrix, run_pilot


def main(argv=None):
    parser = argparse.ArgumentParser(description="Independent Forward-Forward reconstruction study")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Acquire and verify official training pools only")
    prepare.add_argument("--dataset", choices=["mnist", "fashion_mnist", "both"], default="both")
    prepare.add_argument("--data-root", type=Path)
    for name, description in (
        ("pilot", "Run/resume a development configuration using validation data"),
        ("train", "Run/resume a registered training matrix using validation data"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--data-root", type=Path)
        command.add_argument("--stop-after-epoch", type=int)
    freeze = commands.add_parser("freeze-score", help="Verify and freeze the completed primary fits")
    freeze.add_argument("--registration", type=Path, required=True)
    freeze.add_argument("--analysis-plan", type=Path, required=True)
    freeze.add_argument("--run-root", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--scoring-device", choices=("cpu", "mps"),
                        help="Device for scoring exported training checkpoints")
    score = commands.add_parser("score", help="Evaluate the frozen fits on the official test sets")
    score.add_argument("--registration", type=Path, required=True)
    score.add_argument("--prescore", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        datasets = ["mnist", "fashion_mnist"] if args.dataset == "both" else [args.dataset]
        for dataset in datasets:
            manifest = prepare_training(dataset, args.data_root or find_project_root() / "data/raw")
            print(json.dumps({"dataset": dataset, "train_count": manifest["train_count"],
                              "validation_count": manifest["validation_count"], "official_test_downloaded": False}))
        return 0
    if args.command == "freeze-score":
        from .confirmatory import freeze_for_scoring

        freeze_for_scoring(args.registration, args.analysis_plan, args.run_root, args.output,
                           scoring_device=args.scoring_device)
        print(f"Verified scoring freeze written to {args.output}")
        return 0
    if args.command == "score":
        from .confirmatory import score_confirmatory

        score_confirmatory(args.registration, args.prescore, args.output)
        print(f"Official test results written to {args.output}")
        return 0
    config = json.loads(args.config.read_text())
    runner = run_pilot if args.command == "pilot" else run_matrix
    result = runner(config, args.output, data_root=args.data_root,
                    stop_after_epoch=args.stop_after_epoch, progress=lambda message: print(message, flush=True))
    print(json.dumps({"status": result["status"], "runs": result["runs"],
                      "official_test_evaluated": result["official_test_evaluated"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
