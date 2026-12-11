# Official-test numerical evidence

These files derive from the completed December 7, 2026 Studio cohort: two datasets, three arms and paired seeds 0-4, with 10,000 official test images per fit. Training and final-checkpoint identities were frozen before test access. The original primary comparison is full AMSGA versus matched FF. Local versus FF is explicitly a validation-led follow-up declared after validation review and before test access.

- `accuracies.csv`: 30 per-seed accuracies, counts and checkpoint/prediction-file hashes. Referenced prediction arrays are retained locally, not distributed here.
- `paired_effects.csv`: all six dataset/contrast summaries, including their analysis roles and approximate intervals.
- `summary.json`: unrounded per-seed evidence, all five signed differences per contrast and source-artifact SHA-256 identities.
- `batch-audit-summary.json`: the archived validation-batch audit, covering 30 checkpoints and 180 checkpoint/condition evaluations. No predictions changed across the audited batch/order conditions. Raw full-AMSGA scores could shift; universal invariance is not established.

## Main result first

Full AMSGA minus matched FF was -3.310 percentage points on MNIST and -2.696 on Fashion-MNIST. Approximate individual 97.5% paired t intervals were [-4.300, -2.320] and [-7.875, 2.483]. Full AMSGA did not establish an advantage under the declared reconstruction and budget.

The local follow-up gained 2.248 points on MNIST and 1.924 on Fashion-MNIST, positive in all five pairs per dataset, with approximate 95% intervals [1.805, 2.691] and [0.472, 3.376]. It retains thresholds and mining; these gains do not isolate the contribution of either component.

All intervals target training-seed variation conditional on the fixed benchmark and procedure, subject to the paired t assumptions. Five pairs are a small sample. The primary plan's individual 97.5% intervals address two dataset contrasts under those assumptions; the follow-up 95% intervals are descriptive. An exact two-sided sign-flip test cannot attain p < 0.05 with five pairs.

## Release integrity and limits

The December 11 packaging audit checked all 30 local per-image arrays against their recorded SHA-256 hashes, shapes, IDs, argmax predictions and reported accuracy. It independently recalculated all six contrast means, sample standard deviations and intervals within 1e-10. It checked that the original analysis plan was byte-preserved and the release model code matched the frozen scoring model. It did not train or refit any model.

The result JSON and follow-up JSON source hashes are in `summary.json`; the original records also identify registration and prescore hashes. The public summary JSON is a derived, reduced record, not the original scoring result or an executable scoring freeze. Raw benchmark files, weights and per-image arrays are excluded. The public package alone supports code/fixture checks and summary recalculation, not original-cohort checkpoint scoring replay.
