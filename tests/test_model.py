import math

import pytest
import torch
from torch.nn import functional as F


def model_api():
    # Delayed import makes the initial missing implementation a failing assertion.
    try:
        from ff_study import model
    except ImportError:
        pytest.fail("The declared Forward-Forward reconstruction is not implemented")
    return model


def tiny_config(api, arm="ff_matched", seed=17):
    return api.ModelConfig(input_dim=16, hidden_sizes=(24, 20), lr=0.01,
                           threshold=0.2, epochs=4, arm=arm, seed=seed)


def fixture_images():
    generator = torch.Generator().manual_seed(99)
    return torch.rand((8, 16), generator=generator), torch.arange(8)


def test_goodness_has_analytical_values_and_equal_group_identity():
    api = model_api()
    h = torch.arange(1200, dtype=torch.float64).reshape(2, 600) / 100
    expected = h.square().sum(1) / 600
    torch.testing.assert_close(api.local_goodness(h), expected)
    torch.testing.assert_close(api.intermediate_goodness(h), expected)
    torch.testing.assert_close(api.global_goodness(h), expected.mean())


def test_unequal_groups_use_all_neurons_and_equal_group_weighting():
    api = model_api()
    h = torch.zeros((1, 500), dtype=torch.float64)
    h[0, -1] = 2
    # torch.tensor_split has four 63-wide and four 62-wide groups.
    assert api.intermediate_goodness(h).item() == pytest.approx(4 / (8 * 62))
    assert api.local_goodness(h).item() == pytest.approx(4 / 500)


def test_small_width_falls_back_to_local_goodness():
    api = model_api()
    h = torch.tensor([[1.0, 2.0, 3.0]])
    torch.testing.assert_close(api.intermediate_goodness(h), api.local_goodness(h))


def test_combined_goodness_uses_declared_endpoint_weights_and_shared_offset():
    api = model_api()
    h = torch.tensor([[1.0] * 600, [3.0] * 600])
    torch.testing.assert_close(api.combined_goodness(h, 0, 2), torch.tensor([2.0, 8.0]))
    torch.testing.assert_close(api.combined_goodness(h, 1, 2), torch.tensor([2.6, 7.4]))
    alone = api.combined_goodness(h[:1], 0, 2)
    assert alone.item() == pytest.approx(1)
    assert alone.item() != api.combined_goodness(h, 0, 2)[0].item()


def test_label_overlay_is_immutable_and_has_fixed_amplitude():
    api = model_api()
    images = torch.full((2, 16), 9.0)
    original = images.clone()
    output = api.overlay_labels(images, torch.tensor([1, 9]))
    torch.testing.assert_close(images, original)
    torch.testing.assert_close(output[:, :10], F.one_hot(torch.tensor([1, 9]), 10).float())
    torch.testing.assert_close(output[:, 10:], original[:, 10:])


def test_negative_labels_are_strictly_wrong_and_reproducible():
    api = model_api()
    labels = torch.arange(10).repeat(100)
    first = api.wrong_labels(labels, torch.Generator().manual_seed(7))
    second = api.wrong_labels(labels, torch.Generator().manual_seed(7))
    assert torch.all(first != labels)
    assert torch.all((first >= 0) & (first < 10))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert set(((first - labels) % 10).tolist()) == set(range(1, 10))


def test_threshold_and_learning_rate_schedules_have_declared_endpoints():
    api = model_api()
    assert api.threshold_schedule(2, 0, 2, 0) == pytest.approx(2)
    assert api.threshold_schedule(2, 1, 2, 1) == pytest.approx(2 * 1.15 * 1.3)
    assert api.lr_schedule(0.04, 0, 100) == pytest.approx(0.004)
    assert api.lr_schedule(0.04, 9, 100) == pytest.approx(0.04)
    assert api.lr_schedule(0.04, 99, 100) == pytest.approx(0.004)


@pytest.mark.parametrize("progress", [0.1, 0.5, 0.9])
def test_negative_mining_is_reproducible_and_meets_quota(progress):
    api = model_api()
    values = torch.tensor([-10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0])
    one = api.selection_mask(values, 2.0, progress, torch.Generator().manual_seed(2))
    two = api.selection_mask(values, 2.0, progress, torch.Generator().manual_seed(2))
    assert one.dtype == torch.bool
    assert one.sum().item() == math.ceil(0.6 * len(values))
    assert one.tolist() == [False, False, True, True, True, True, True]
    torch.testing.assert_close(one, two)


def test_early_mining_keeps_all_candidates_in_the_band():
    api = model_api()
    values = torch.tensor([1.9, 2.0, 2.1, 2.2, 1.8])
    assert api.selection_mask(values, 2.0, 0.1, torch.Generator().manual_seed(3)).all()


def test_loss_separately_reduces_unequal_batches_and_is_numerically_stable():
    api = model_api()
    positive = torch.tensor([1000.0, -1000.0], requires_grad=True)
    negative = torch.tensor([1000.0], requires_grad=True)
    loss = api.local_loss(positive, negative, 2.0)
    expected = F.softplus(2 - positive).mean() + F.softplus(negative - 2).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(positive.grad).all() and torch.isfinite(negative.grad).all()
    assert positive.grad[1] < 0 and negative.grad[0] > 0


def test_layer_normalizes_its_input_and_registers_all_parameters():
    api = model_api()
    network = api.FFNetwork(tiny_config(api))
    values, _ = fixture_images()
    torch.testing.assert_close(network.layers[0](values), network.layers[0](values * 7))
    state = network.state_dict()
    assert set(state) == {"layers.0.linear.weight", "layers.0.linear.bias",
                          "layers.1.linear.weight", "layers.1.linear.bias"}
    assert len(network.optimizers) == 2


def test_local_step_detaches_previous_layer_graph_and_updates_only_target():
    api = model_api()
    network = api.FFNetwork(tiny_config(api, "amsga"))
    values, labels = fixture_images()
    positive = network.layers[0](api.overlay_labels(values, labels))
    negative = network.layers[0](api.overlay_labels(values, (labels + 1) % 10))
    before0 = [p.detach().clone() for p in network.layers[0].parameters()]
    before1 = [p.detach().clone() for p in network.layers[1].parameters()]
    next_positive, next_negative, metrics = network.local_step(1, positive, negative, 0)
    assert not next_positive.requires_grad and not next_negative.requires_grad
    assert metrics["negative_selected"] >= math.ceil(0.6 * len(values))
    for before, after in zip(before0, network.layers[0].parameters()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert after.grad is None
    assert any(not torch.equal(before, after) for before, after in
               zip(before1, network.layers[1].parameters()))


@pytest.mark.parametrize("arm", ["ff_matched", "amsga", "amsga_local"])
def test_tiny_training_changes_each_layer_and_is_cpu_reproducible(arm):
    api = model_api()
    values, labels = fixture_images()
    one = api.FFNetwork(tiny_config(api, arm))
    two = api.FFNetwork(tiny_config(api, arm))
    before = {name: tensor.clone() for name, tensor in one.state_dict().items()}
    history1 = one.fit(values, labels, batch_size=4)
    history2 = two.fit(values, labels, batch_size=4)
    assert len(history1) == 4 and history1 == history2
    for name, tensor in one.state_dict().items():
        torch.testing.assert_close(tensor, two.state_dict()[name], rtol=0, atol=0)
    for index in range(2):
        assert any(not torch.equal(before[name], tensor) for name, tensor in
                   one.state_dict().items() if name.startswith(f"layers.{index}."))
    assert all(math.isfinite(item["loss"]) for item in history1)


def test_paired_arms_share_initialization_negatives_and_shuffle_streams():
    api = model_api()
    values, labels = fixture_images()
    baseline = api.FFNetwork(tiny_config(api, "ff_matched"))
    reconstruction = api.FFNetwork(tiny_config(api, "amsga"))
    for key in baseline.state_dict():
        torch.testing.assert_close(baseline.state_dict()[key], reconstruction.state_dict()[key],
                                   rtol=0, atol=0)
    baseline.fit(values, labels, batch_size=4)
    reconstruction.fit(values, labels, batch_size=4)
    torch.testing.assert_close(baseline.negative_generator.get_state(),
                               reconstruction.negative_generator.get_state())
    torch.testing.assert_close(baseline.shuffle_generator.get_state(),
                               reconstruction.shuffle_generator.get_state())
    torch.testing.assert_close(api.wrong_labels(labels, baseline.negative_generator),
                               api.wrong_labels(labels, reconstruction.negative_generator))
    torch.testing.assert_close(torch.randperm(8, generator=baseline.shuffle_generator),
                               torch.randperm(8, generator=reconstruction.shuffle_generator))


@pytest.mark.parametrize("arm", ["ff_matched", "amsga", "amsga_local"])
def test_joint_candidate_predictions_and_centered_scores_are_batch_invariant(arm):
    api = model_api()
    network = api.FFNetwork(tiny_config(api, arm))
    values, labels = fixture_images()
    network.train_batch(values, labels, 0)
    together = network.candidate_scores(values, batch_size=8)
    singleton = network.candidate_scores(values, batch_size=1)
    torch.testing.assert_close(together - together.mean(1, keepdim=True),
                               singleton - singleton.mean(1, keepdim=True), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(together.argmax(1), network.predict(values, batch_size=1))


@pytest.mark.parametrize("kwargs", [{"arm": "unknown"}, {"hidden_sizes": ()},
                                    {"epochs": 0}, {"lr": -1}, {"input_dim": 9}])
def test_invalid_configuration_is_rejected(kwargs):
    api = model_api()
    with pytest.raises(ValueError):
        api.FFNetwork(api.ModelConfig(**kwargs))
