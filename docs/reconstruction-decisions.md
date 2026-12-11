# Reconstruction decisions

## Scope authorized December 7, 2026

Build an independent reconstruction and controlled evaluation. The original implementation and run records are unavailable; the supplied files are manuscript source archives. We cannot recover historical experimental truth by choosing a number from conflicting prose and tables.

## Verified specification issues

- In the AMSGA preprint, MNIST prose reports 94.45% while result tables report 93.45%; Fashion-MNIST prose reports 84.5% while tables report 82.50%.
- The proposed networks are larger and train for more epochs than the reported baseline. Those reported comparisons combine multiple changes.
- The conclusion asserts component ablation findings without presenting their results.
- For disjoint equal-size neuron groups, the intermediate-goodness equation equals the local mean-squared activation. Unequal groups induce a different neuron weighting; the grouping rule must be declared.
- The global-goodness equation averages across the batch. Under a per-sample local interpretation, the combined absolute score depends on batch companions.
- The local-goodness prose mentions batch averaging while its equation omits the sample index. Negative mining is placed before the layer loop, although the selection scores and thresholds are layer-dependent.
- The paper states 60,000 training examples and a full batch of 50,000 without explaining the remaining examples.

Source: [AMSGA v1, sections III.A–III.I and conclusion](https://arxiv.org/html/2605.18804v1). These statements describe the written specification, not any unseen implementation.

## Reference audit

Hinton's [original paper, section 3.3](https://arxiv.org/html/2212.13345v1) reports 1.36% MNIST error for a different, much larger architecture. It does not establish the AMSGA manuscript's 92% MNIST and 81% Fashion-MNIST baseline figures. Treat those as unverified manuscript-reported values.

The [PyTorch examples implementation](https://github.com/pytorch/examples/tree/main/mnist_forward_forward) supplies a useful independent reference for input normalization, label-conditioned inference and local losses. It is not Hinton-authored and is not the absent AMSGA implementation. This project independently implements its declared choices.

## Reconstruction specification R1, before real-data scores

- Read image pixels as float32 divided by 255. Overwrite the first ten pixels with a one-hot candidate label of amplitude one; never derive amplitude from the evaluation batch.
- Generate an exactly incorrect label with `(label + offset) % 10`, where offset is sampled uniformly from 1 through 9. Raw label shuffling can leave true labels in the negative batch and is not used.
- Use registered Linear/ReLU layers, with an L2-normalized input vector at each layer and epsilon 1e-8. Compute goodness from the resulting ReLU activation before the next normalization.
- Initialize weights with Kaiming normal for ReLU and biases with zeros. This is an explicit choice within the manuscript's unspecified Kaiming family.
- Train in the paper's epoch → batch → layer order for every primary arm. Each layer has its own Adam optimizer. Inputs from preceding layers are detached. Propagate the detached activations computed before the current layer's optimizer step to the next layer. This differs from a reference that fully trains one layer before moving to the next.
- Define local goodness per sample as the mean squared activation. Split all neurons into `min(8, floor(D/10))` balanced contiguous groups, using every neuron; below one group use local goodness. Intermediate goodness is the unweighted mean of group means. Global goodness is the mean local goodness across the current batch.
- Set depth fraction to `layer_index / max(number_of_layers - 1, 1)`. This resolves the manuscript's indexing ambiguity in favor of its stated endpoint weights. Combine local/intermediate/global with weights `0.4 - 0.15*depth`, `0.35`, `0.25 + 0.15*depth`.
- Use training progress `(epoch_index + 1) / epochs`. Full AMSGA and its local-goodness control use threshold `base_threshold * (1 + 0.15*depth) * (1 + 0.3*progress)`. The matched FF arm keeps the base threshold fixed.
- Every primary arm uses the same 10% linear warm-up then cosine learning-rate schedule, ending at 10% of the base learning rate, and gradient-norm clipping at 0.3. Report this as a schedule-matched FF baseline, rather than Hinton's exact original configuration.
- At each layer, score current candidate negatives without gradients, apply the paper's three-stage selection rule using that layer's current threshold, and fill the quota to at least `ceil(0.6 * batch_size)` using the highest remaining goodness values. Then recompute selected-negative activations and goodness with gradients. Global goodness in the loss refers to this selected-negative batch, separately from the positive batch. The schedule-matched FF arm uses every incorrect-label candidate.
- Minimize `mean(softplus(threshold - positive_goodness)) + mean(softplus(negative_goodness - threshold))`. Selection indices do not carry gradients; the global goodness term does carry gradients within the selected batch. Reduction is separate for unequal positive/negative batch sizes.
- At inference, evaluate all ten candidate labels jointly for each image, sum goodness across layers and select the largest score. A fixed image/candidate set must have identical predictions and centered scores when neighboring images or inference batch sizes change. Absolute scores may have a shared global offset; diagnose this explicitly.
- Initial arms: schedule-matched FF; reconstructed full AMSGA; reconstructed AMSGA with local goodness only. The third arm retains adaptive thresholds and negative mining. It is one goodness control, not a complete four-component ablation.
- Match data splits, architecture, batches, epochs and schedule across these arms. Negative retention, extra candidate-scoring passes, measured runtime and memory differ and must be reported. Equal epochs are not a claim of equal compute.
- Use a fixed 50,000/10,000 training/validation split from the official training pool. The official test pool stays out of development and selection.

The final architectures, seed count and epoch budgets remain subject to the validation/runtime gate and must be fixed before confirmatory test evaluation. Configuration selection will have equal opportunity across arms. All new results concern R1, not the unknown original implementation.
