# Forward-Forward reconstruction and controlled evaluation

This independent reconstruction tests whether AMSGA improves on matched Forward-Forward controls on MNIST and Fashion-MNIST using 30 frozen fits and paired seeds 0-4. Full AMSGA differed from matched FF by -3.310 percentage points on MNIST and -2.696 on Fashion-MNIST. A validation-led follow-up, declared before test access, found that AMSGA-local beat matched FF on all five seed pairs on both datasets (+2.248 points on MNIST, +1.924 on Fashion-MNIST). A written report of this re-evaluation is in preparation. [Evidence and methods for the report in preparation](results/official-test-2026-12-07/README.md).

## Run the code

Use Python 3.12 and the locked environment:

```sh
uv sync --locked --no-editable
uv run --locked --no-editable pytest -q
```

The tests use synthetic fixtures and do not require weights or downloaded benchmark files. Dataset preparation is a separate network action:

```sh
uv run --locked --no-editable ff-study prepare
uv run --locked --no-editable ff-study pilot --config configs/pilot-smoke.json --output artifacts/pilot-smoke-new
```

The supplied pilot and primary configurations request Apple MPS. An unavailable device causes an error; there is no silent fallback. For a separate CPU experiment, save a new configuration with device set to cpu and a fresh output directory. Do not treat a changed backend or budget as the original cohort.

This repository contains code, tests, configurations, plans, and aggregate/per-seed result records. Raw benchmark files, model weights, per-image arrays, original manuscript archives, private correspondence, and local machine paths are excluded from the public release. The public package supports source inspection, fixture testing and recalculation of the published summaries. It does not by itself permit checkpoint scoring replay of the original cohort. See the reproduction guide for this boundary and the requirements for a new training run.

## Results and interpretation

The completed cohort contains all three arms, paired seeds 0-4, and both official test sets: **30 frozen fits**, evaluated on **10,000 test images per dataset**. All fits were trained on one Mac Studio with Apple MPS in float32; separate MacBook and CUDA work supplied no checkpoints for this cohort.

| Dataset | Matched FF accuracy | Full AMSGA accuracy | Original primary difference, AMSGA - FF | Approximate 97.5% paired t interval |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 90.504% | 87.194% | -3.310 percentage points | [-4.300, -2.320] |
| Fashion-MNIST | 81.562% | 78.866% | -2.696 percentage points | [-7.875, 2.483] |

The original primary comparison did not establish an advantage for full AMSGA under this reconstruction and training budget. The Fashion-MNIST interval spans zero and is wide.

AMSGA-local retains adaptive thresholds and negative selection while using local goodness only. A **validation-led follow-up**, declared before official test access, compared this arm with matched FF. Its mean improvements were **2.248 points on MNIST** and **1.924 points on Fashion-MNIST**, positive for all five paired seeds on each dataset. It is a promising follow-up, with five seeds and two fixed benchmarks; it is not a general superiority claim or a complete component ablation.

All intervals describe training-seed variation conditional on the fixed benchmarks and procedure. The primary intervals use 97.5% individual coverage for the two dataset comparisons under their paired t-model assumptions. Five pairs cannot establish distribution-free 5% superiority with a two-sided sign-flip test. Equal epochs and architecture do not imply equal compute.

- [Numerical evidence and provenance](results/official-test-2026-12-07/README.md)
- [Analysis plan](ANALYSIS_PLAN.md) and [Studio pretest amendment](docs/studio-pretest-amendment-2026-12-07.md)
- [Reconstruction decisions](docs/reconstruction-decisions.md)
- [Verification record](docs/verification.md)
- [Reproduction guide](docs/reproduction.md)
- [License and provenance](docs/reuse-and-provenance.md)


## Reconstruction and contributions

An independent implementation of the written AMSGA specification, evaluated against matched Forward-Forward controls on MNIST and Fashion-MNIST. The original executable implementation and experiment logs were unavailable. These results describe a declared reconstruction, not a reproduction of the original experiments.

The project was developed collaboratively with AI assistance. [Contributions](docs/contributions.md) describe the original research and this re-evaluation. Original code is available under the [MIT License](LICENSE); dependencies and referenced works retain their own terms.
