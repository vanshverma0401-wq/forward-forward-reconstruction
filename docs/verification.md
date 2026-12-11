# Execution and feasibility verification

## Current evidence, December 11, 2026

The verified Studio result package contains all 30 completed official-test fits across both datasets, three arms and seeds 0-4. The byte-preserved [Studio pretest amendment](studio-pretest-amendment-2026-12-07.md) retains full AMSGA versus matched FF as the original primary comparison and labels local-versus-FF as a validation-led follow-up. [Results](../results/official-test-2026-12-07/README.md) expose all per-seed accuracies, contrasts and artifact identities without weights or benchmark bytes.

The primary full-AMSGA differences are -3.310 points on MNIST and -2.696 on Fashion-MNIST. The local follow-up differences are +2.248 and +1.924 points. These are measurements of this reconstruction, with uncertainty and selection limits documented in the analysis plan and numerical evidence.

The archived December 8 validation-batch audit covered all 30 checkpoints under six batch/order conditions, with no changed argmax predictions. Full-AMSGA absolute goodness scores can shift with batch companions; observed prediction stability is not a theorem about every possible input or batch.

Release validation is recorded in `docs/release-validation-2026-12-11.md`. Fixture tests, summary recalculation and archived-array integrity checks are distinct from fresh benchmark training and cross-platform refits. No new training was performed for packaging.
