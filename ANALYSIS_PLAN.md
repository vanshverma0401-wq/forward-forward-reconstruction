# Analysis plan

Status: primary training design dated December 7, 2026, after development validation and before primary training or official test access. Preserve this file with the source, configuration, and split identities when enrolling the primary fits.

The question is whether a declared reconstruction of AMSGA improves over Forward-Forward when model capacity, training data, tuning opportunity and training exposure are controlled, and whether its purported multi-scale components provide distinct signals under the published equations.

Development uses synthetic fixtures and the official training/validation pools. The official benchmark test sets are excluded from development and selection. All new metrics describe this reconstruction; they do not establish which original manuscript numbers were correct.

## Primary comparison

The three arms are `ff_matched`, reconstructed `amsga`, and `amsga_local`. The local control retains AMSGA's adaptive thresholds and negative selection. This is one goodness control, not a complete four-component ablation. Use the R1 conventions in `docs/reconstruction-decisions.md`.

Architectures are `[784,600,600,500]` for MNIST and `[784,700,700,600]` for Fashion-MNIST, shared across arms within each dataset. Intended paired confirmatory seeds are 0–4. Their initial parameters, example order and candidate-negative streams match across arms; mining uses its own random stream. Development pilot seeds 9001/9002 are separate.

The primary effect for each dataset is `100 * (AMSGA accuracy - matched FF accuracy)` in percentage points for each paired seed. Report all five differences, mean, sample standard deviation and range, alongside each arm's individual accuracies. Full AMSGA minus its local-goodness control is a secondary descriptive contrast.

For the two primary dataset contrasts, report individual 97.5% two-sided paired-t intervals, using t quantile 0.9875 with four degrees of freedom and standard error `sample_sd / sqrt(5)`. This is a nominal familywise 95% procedure only under the individual t-model assumptions. Label the intervals approximate and conditional on the fixed benchmark and training procedure. Five seeds do not establish normality or characterize rare training failures. An exact two-sided sign-flip test with five pairs cannot attain a p-value below 0.0625; do not claim distribution-free 5% superiority. Do not treat repeated evaluations of the same test image as independent observations or use seed bootstrapping to imply stronger precision.

Save test image IDs, labels, predicted labels, ten raw candidate scores, dataset/arm/seed and model/config/source/data identities. Candidate goodness scores are not calibrated probabilities.

## Training budget

The primary MNIST matrix uses 1,500 epochs, base learning rate 0.04 and base threshold 2.0. Fashion-MNIST uses 2,500 epochs, base learning rate 0.05 and base threshold 2.5. Both use 50,000 training examples in one batch per epoch and 10,000 validation examples from their respective official training pools. Report extra candidate forward passes, retained-negative exposure and elapsed time because the arms use different amounts of compute.

The 1,500-epoch development baseline learned a useful MNIST classifier. If the enrolled baseline remains weak or unstable, report that behavior and constrain interpretation to the declared reconstruction and budget. No accuracy-based exclusion is permitted. Hinton's architecture and training protocol differ from this study.

Enroll primary training on Apple MPS. CUDA timing or diagnostic runs use separate development seeds and output directories. Any primary hardware change requires a dated enrollment amendment before test access. All three arms within a seed must use the same backend and execution configuration.

Validation-guided choices and subsequent amendments must be dated. After a final-test freeze, retain every enrolled seed and report failures; any additional configuration analysis receives a separate exploratory label.

No success criterion requires AMSGA to win. A valid result includes a small, uncertain or negative effect and precisely specified failure cases.
