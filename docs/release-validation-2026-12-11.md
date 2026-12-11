# Release validation, December 11, 2026

## Existing code and fixtures

Fresh local execution: `.venv/bin/python -m pytest -q` completed with **87 passed in 11.33 seconds**. This fixture suite requires no benchmark downloads or weights. It does not establish retraining or cross-platform performance reproduction. The public snapshot was separately tested before publication, as recorded below.

## Archived empirical evidence

The packaging audit read every one of the 30 locally retained official-test prediction arrays and checked its SHA-256 hash, 10,000 ordered IDs, label/prediction shapes, finite 10-candidate score matrix, argmax agreement and reported correct count/accuracy. It independently recalculated all six dataset/contrast means, sample standard deviations and t intervals, agreeing within 1e-10. It verified the original analysis plan was byte-preserved and the release model implementation matched the frozen scoring model.

The archived validation audit covers 30 checkpoints under six batch/order conditions, 180 checkpoint/condition evaluations total. Recorded changed predictions: zero. No new scoring or training was run for packaging; this check validated existing audit records.

## Public release scope

The allowlisted snapshot excludes original manuscript archives, private messages, execution logs, raw benchmark files, weights, per-image arrays, manuscript, brief and PDF files. It contains source, existing tests, configuration, analysis/provenance docs and derived numerical evidence. Public summary files are reduced records, not an executable historical scoring freeze. Original reconstruction code, tests and scripts are licensed under MIT; dependencies and referenced works retain their own terms.

## Clean public snapshot test

The 40-file allowlisted snapshot was tested from its own directory with `PYTHONPATH=src` and the existing locked interpreter. The imported package path was confirmed inside that snapshot. Fresh result: **87 passed in 4.58 seconds**. Relative Markdown links and an allowlist/content scan passed; no benchmark files, weights, per-image arrays, manuscript files, local user paths or credential patterns were included. This reused the already installed environment and is not a new operating-system or clean-environment installation claim.

## Documentation and license update

The public checkout's existing fixtures were rerun after the documentation/license update: **87 passed in 4.96 seconds**. All numerical evidence files, source, tests, scripts, configurations, the original analysis plan and Studio amendment were verified byte-for-byte against the preceding snapshot. All six contrast means, sample standard deviations and intervals were independently recalculated within 1e-10. Scientific interpretation and uncertainty limits were preserved. Relative Markdown links were checked.

The original-research attribution now records the project history supplied by Vansh Verma; the original arXiv author list was checked against the public abstract and HTML. Original reconstruction code, tests and scripts use MIT; dependencies and referenced works retain their own terms. The report status is: A written report of this re-evaluation is in preparation.
