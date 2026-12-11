# Reproduction guide

## Three different checks

1. **Code and fixture verification:** install the locked Python 3.12 environment and run `uv run --locked --no-editable pytest -q`. Fixtures test goodness equations, the layer-local gradient boundary, wrong-label generation, deterministic resume, provenance and final-test gates. This does not reproduce benchmark accuracies.
2. **Published-summary recalculation:** `results/official-test-2026-12-07/accuracies.csv` contains all 30 run accuracies and counts. Pair arms by dataset and seed, multiply accuracy differences by 100, and calculate their mean and sample standard deviation. An interval is `mean +/- t * sd / sqrt(5)`, with 4 degrees of freedom. Use confidence 0.975 for the original primary contrasts and 0.95 for descriptive secondary and validation-led follow-up contrasts. The summary JSON retains all five signed differences, exact unrounded estimates and the analysis role.
3. **Training and checkpoint scoring:** a new full run requires benchmark downloads, a declared backend, substantial compute, completed run records/checkpoints, an enrolled source/configuration/split identity and a scoring freeze. Original weights and per-image arrays are not distributed in this release, so original-cohort scoring replay cannot be performed from the public files alone. Fresh training is a new experiment and need not produce identical numbers on different hardware or software.

## Development run

```sh
uv sync --locked --no-editable
uv run --locked --no-editable pytest -q
uv run --locked --no-editable ff-study prepare
uv run --locked --no-editable ff-study pilot --config configs/pilot-smoke.json --output artifacts/pilot-smoke-new
```

`prepare` acquires only the official training pools, verifies published MD5 checksums and records SHA-256 hashes. Each pool has a fixed disjoint 50,000/10,000 training/validation split. The pilot never invokes the official-test loader. The supplied MPS configuration requires available Apple MPS. A separate CPU configuration is permitted for development and must use its own output path.

## New primary-scale training

The primary configuration files describe the tested architecture and budgets. `ff-study train --config CONFIG --output NEW_DIRECTORY` runs/resumes one dataset matrix. Preserve a source snapshot, analysis plan and explicit registration before training if official-test scoring will follow. `scripts/train_registered.py` shows the local registered launcher; its input is an existing experiment directory with `registration.json` and a frozen `training-source` tree. It is not a one-command reconstruction of the historical Studio directory.

The official scorer requires a `ff-study-registration-v1` enrollment with both datasets, all three arms and seeds 0-4. `ff-study freeze-score --registration REGISTRATION --analysis-plan PLAN --run-root RUN_ROOT --output PRESCORE` validates completed run identities, split hashes, source, checkpoints and optimizer/RNG states before test access. `ff-study score --registration REGISTRATION --prescore PRESCORE --output OUTPUT` revalidates the freeze, downloads verified official test files and saves candidate scores, predictions and summaries. These commands require completed artifacts; the public summary files do not substitute for them.

Do not change the historical plan or label a rerun as a new prespecified confirmation after viewing published results. Declare what prior evidence informed a new analysis.

## Recorded environment and limitations

The original completed cohort used Python 3.12.14, PyTorch 2.15.0, NumPy 2.5.5 and Apple MPS float32 with CPU fallback disabled. Archived records identify the exact source, configurations and checkpoint hashes. All 30 fits came from the same Studio. One baseline fit resumed on that Studio from its own checkpoint. Separate Air/CUDA timing and partial training are outside this cohort.

`uv.lock` pins the release environment. This is a code/evidence release; it does not establish cross-platform refit reproducibility, exact retraining determinism on every backend, or original-AMSGA experiment reproduction.
