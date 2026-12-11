"""The explicitly declared R1 reconstruction, not the missing original code.

All primary arms use the same architecture, local optimizer, training order,
input normalization and learning-rate schedule. The two AMSGA arms add the
declared threshold schedule and negative mining; their goodness is the only
difference between them. No data acquisition or test-set selection lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARMS = ("ff_matched", "amsga", "amsga_local")


def _matrix(h: Tensor) -> None:
    if h.ndim != 2 or h.shape[0] == 0 or h.shape[1] == 0:
        raise ValueError("Expected a nonempty [samples, features] tensor")


def local_goodness(h: Tensor) -> Tensor:
    """Mean squared ReLU activation for each sample."""
    _matrix(h)
    return h.square().mean(dim=1)


def intermediate_goodness(h: Tensor) -> Tensor:
    """Mean of balanced contiguous group means, including every neuron.

    This equals local goodness for equal-sized groups. That identity is
    intentionally retained from the published equation.
    """
    _matrix(h)
    groups = min(8, h.shape[1] // 10)
    if groups < 1:
        return local_goodness(h)
    return torch.stack([part.square().mean(dim=1)
                        for part in torch.tensor_split(h, groups, dim=1)]).mean(dim=0)


def global_goodness(h: Tensor) -> Tensor:
    """Mean local goodness over this forward batch; a scalar."""
    return local_goodness(h).mean()


def _depth_fraction(layer_index: int, depth: int) -> float:
    if depth < 1 or not 0 <= layer_index < depth:
        raise ValueError("Layer index must lie within a positive network depth")
    return layer_index / max(depth - 1, 1)


def combined_goodness(h: Tensor, layer_index: int, depth: int) -> Tensor:
    fraction = _depth_fraction(layer_index, depth)
    return ((0.4 - 0.15 * fraction) * local_goodness(h)
            + 0.35 * intermediate_goodness(h)
            + (0.25 + 0.15 * fraction) * global_goodness(h))


def overlay_labels(images: Tensor, labels: Tensor) -> Tensor:
    """Return a copy with fixed-amplitude one-hot labels in the first 10 pixels."""
    _matrix(images)
    if images.shape[1] < 10 or labels.ndim != 1 or len(labels) != len(images):
        raise ValueError("Label overlay requires >=10 features and one label per image")
    if labels.dtype.is_floating_point or labels.dtype == torch.bool:
        raise ValueError("Labels must have integer dtype")
    if bool(torch.any((labels < 0) | (labels >= 10))):
        raise ValueError("Labels must lie in 0 through 9")
    labels = labels.to(device=images.device, dtype=torch.long)
    result = images.clone()
    result[:, :10] = F.one_hot(labels, num_classes=10).to(dtype=images.dtype)
    return result


def wrong_labels(labels: Tensor, generator: torch.Generator) -> Tensor:
    """Use a dedicated CPU RNG stream, also when labels are on Apple MPS."""
    if labels.ndim != 1 or labels.dtype.is_floating_point or labels.dtype == torch.bool:
        raise ValueError("Expected a one-dimensional integer label tensor")
    if bool(torch.any((labels < 0) | (labels >= 10))):
        raise ValueError("Labels must lie in 0 through 9")
    offsets = torch.randint(1, 10, labels.shape, generator=generator, device="cpu")
    return (labels + offsets.to(labels.device)) % 10


def _progress(progress: float) -> None:
    if not math.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError("Training progress must lie in [0, 1]")


def threshold_schedule(base_threshold: float, layer_index: int, depth: int,
                       progress: float) -> float:
    _progress(progress)
    return base_threshold * (1 + 0.15 * _depth_fraction(layer_index, depth)) * (1 + 0.3 * progress)


def lr_schedule(base_lr: float, epoch_index: int, epochs: int) -> float:
    if epochs < 1 or not 0 <= epoch_index < epochs:
        raise ValueError("Epoch index must lie within a positive training budget")
    progress = (epoch_index + 1) / epochs
    if progress <= 0.1:
        return base_lr * progress / 0.1
    return base_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (progress - 0.1) / 0.9)))


def selection_mask(goodness: Tensor, threshold: float, progress: float,
                   generator: torch.Generator) -> Tensor:
    """Detached three-stage negative mining with a deterministic quota tie break."""
    _progress(progress)
    if goodness.ndim != 1 or goodness.numel() == 0:
        raise ValueError("Expected nonempty per-candidate goodness")
    # Selection is nondifferentiable and evaluated on CPU for portable RNG/ties.
    scores = goodness.detach().to(device="cpu")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("Candidate goodness must be finite")
    if progress < 0.3:
        radius = 0.3 + 0.2 * progress / 0.3
        selected = (scores - threshold).abs() <= radius
    elif progress < 0.7:
        radius = 0.5 + 0.5 * (progress - 0.3) / 0.4
        draw = torch.rand(scores.shape, generator=generator, device="cpu")
        selected = ((scores - threshold).abs() <= radius) | ((scores > threshold + 0.5) & (draw < 0.4))
    else:
        radius = 1.0 + 0.5 * (progress - 0.7) / 0.3
        draw = torch.rand(scores.shape, generator=generator, device="cpu")
        selected = ((scores - threshold).abs() <= radius) | ((scores > threshold) & (draw < 0.5))
    missing = max(0, math.ceil(0.6 * len(scores)) - int(selected.sum()))
    if missing:
        candidates = torch.nonzero(~selected, as_tuple=False).flatten()
        order = torch.argsort(scores[candidates], descending=True, stable=True)
        selected[candidates[order[:missing]]] = True
    return selected.to(device=goodness.device)


def local_loss(positive: Tensor, negative: Tensor, threshold: float) -> Tensor:
    """Separately reduce positive and selected-negative batches using softplus."""
    if positive.ndim != 1 or negative.ndim != 1 or not positive.numel() or not negative.numel():
        raise ValueError("Loss requires nonempty positive and negative goodness vectors")
    return F.softplus(threshold - positive).mean() + F.softplus(negative - threshold).mean()


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 784
    hidden_sizes: tuple[int, ...] = (500, 500)
    lr: float = 0.03
    threshold: float = 2.0
    epochs: int = 1000
    arm: str = "ff_matched"
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        if self.input_dim < 10 or not self.hidden_sizes or any(size < 1 for size in self.hidden_sizes):
            raise ValueError("Require >=10 inputs and nonempty positive hidden sizes")
        if self.epochs < 1 or self.seed < 0 or self.arm not in ARMS:
            raise ValueError("Invalid epochs, seed, or arm")
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("Learning rate and base threshold must be finite and positive")


class LocalLayer(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)
        nn.init.kaiming_normal_(self.linear.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear.bias)

    def forward(self, values: Tensor) -> Tensor:
        return F.relu(self.linear(F.normalize(values, p=2, dim=1, eps=1e-8)))


class FFNetwork(nn.Module):
    """Layer-local training with disjoint initialization/shuffle/negative/mining RNGs."""
    def __init__(self, config: ModelConfig, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.config = config
        sizes = (config.input_dim,) + config.hidden_sizes
        # Isolate initialization from callers' global CPU RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.layers = nn.ModuleList([LocalLayer(before, after)
                                         for before, after in zip(sizes[:-1], sizes[1:])])
        self.to(device)
        self.optimizers = [torch.optim.Adam(layer.parameters(), lr=config.lr,
                                           betas=(0.9, 0.999)) for layer in self.layers]
        self.negative_generator = torch.Generator(device="cpu").manual_seed(config.seed + 10_000)
        self.mining_generator = torch.Generator(device="cpu").manual_seed(config.seed + 20_000)
        self.shuffle_generator = torch.Generator(device="cpu").manual_seed(config.seed + 30_000)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _goodness(self, values: Tensor, index: int) -> Tensor:
        if self.config.arm == "amsga":
            return combined_goodness(values, index, len(self.layers))
        return local_goodness(values)

    def local_step(self, layer_index: int, positive_inputs: Tensor,
                   negative_inputs: Tensor, epoch_index: int) -> tuple[Tensor, Tensor, dict]:
        """Update exactly one layer; return detached pre-update full activations.

        Candidate negatives are scored before mining. The selected subset is
        forwarded again with gradients; its global mean is recomputed. Previous
        layers cannot receive gradients even if graph-bearing inputs are passed.
        """
        layer = self.layers[layer_index]
        optimizer = self.optimizers[layer_index]
        learning_rate = lr_schedule(self.config.lr, epoch_index, self.config.epochs)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        progress = (epoch_index + 1) / self.config.epochs
        threshold = (self.config.threshold if self.config.arm == "ff_matched" else
                     threshold_schedule(self.config.threshold, layer_index, len(self.layers), progress))
        positive_inputs = positive_inputs.detach()
        negative_inputs = negative_inputs.detach()
        optimizer.zero_grad(set_to_none=True)
        positive_activations = layer(positive_inputs)
        if self.config.arm == "ff_matched":
            negative_activations = layer(negative_inputs)
            selected_activations = negative_activations
            selected_count = len(negative_inputs)
        else:
            with torch.no_grad():
                negative_activations = layer(negative_inputs)
                candidate_scores = self._goodness(negative_activations, layer_index)
                selected = selection_mask(candidate_scores, threshold, progress, self.mining_generator)
            selected_activations = layer(negative_inputs[selected])
            selected_count = int(selected.sum().item())
        loss = local_loss(self._goodness(positive_activations, layer_index),
                          self._goodness(selected_activations, layer_index), threshold)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite local loss")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(layer.parameters(), max_norm=0.3,
                                                error_if_nonfinite=True)
        optimizer.step()
        return positive_activations.detach(), negative_activations.detach(), {
            "loss": float(loss.detach().cpu()),
            "gradient_norm": float(gradient_norm.detach().cpu()),
            "negative_candidates": len(negative_inputs),
            "negative_selected": selected_count,
            "lr": learning_rate,
            "threshold": threshold,
        }

    def train_batch(self, images: Tensor, labels: Tensor, epoch_index: int) -> dict:
        images = images.to(device=self.device, dtype=torch.float32)
        labels = labels.to(device=self.device)
        positive = overlay_labels(images, labels)
        negative = overlay_labels(images, wrong_labels(labels, self.negative_generator))
        layers = []
        for index in range(len(self.layers)):
            positive, negative, metrics = self.local_step(index, positive, negative, epoch_index)
            layers.append(metrics)
        return {"loss": sum(layer["loss"] for layer in layers) / len(layers),
                "layers": layers}

    def fit(self, images: Tensor, labels: Tensor, batch_size: int | None = None,
            shuffle: bool = True) -> list[dict]:
        _matrix(images)
        if len(labels) != len(images) or labels.ndim != 1:
            raise ValueError("Expected one training label per image")
        batch_size = len(images) if batch_size is None else batch_size
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.train()
        images, labels = images.to(self.device), labels.to(self.device)
        history = []
        for epoch in range(self.config.epochs):
            order = (torch.randperm(len(images), generator=self.shuffle_generator)
                     if shuffle else torch.arange(len(images)))
            total_loss = 0.0
            selected = [0] * len(self.layers)
            candidates = [0] * len(self.layers)
            for start in range(0, len(images), batch_size):
                indices = order[start:start + batch_size].to(self.device)
                metrics = self.train_batch(images[indices], labels[indices], epoch)
                total_loss += metrics["loss"] * len(indices)
                for index, layer in enumerate(metrics["layers"]):
                    selected[index] += layer["negative_selected"]
                    candidates[index] += layer["negative_candidates"]
            history.append({"epoch": epoch, "loss": total_loss / len(images),
                            "negative_selected": selected, "negative_candidates": candidates})
        return history

    @torch.no_grad()
    def candidate_scores(self, images: Tensor, batch_size: int = 128) -> Tensor:
        """Score all ten labels jointly; batch-global shifts cancel in argmax."""
        _matrix(images)
        if images.shape[1] != self.config.input_dim or batch_size < 1:
            raise ValueError("Input width must match the model and batch size must be positive")
        scores = []
        for start in range(0, len(images), batch_size):
            current = images[start:start + batch_size].to(device=self.device, dtype=torch.float32)
            count = len(current)
            candidates = current[:, None, :].expand(count, 10, current.shape[1]).reshape(-1, current.shape[1])
            labels = torch.arange(10, device=self.device).repeat(count)
            activations = overlay_labels(candidates, labels)
            total = torch.zeros(count * 10, device=self.device)
            for index, layer in enumerate(self.layers):
                activations = layer(activations)
                total += self._goodness(activations, index)
            scores.append(total.reshape(count, 10))
        return torch.cat(scores, dim=0)

    @torch.no_grad()
    def predict(self, images: Tensor, batch_size: int = 128) -> Tensor:
        return self.candidate_scores(images, batch_size=batch_size).argmax(dim=1)
