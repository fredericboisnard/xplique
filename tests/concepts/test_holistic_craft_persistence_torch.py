"""Persistence tests requiring the optional PyTorch dependencies."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from xplique.concepts.torch.factorizer import OvercompleteFactorizer, TorchSklearnNMFFactorizer
from xplique.concepts.torch.holistic_craft import HolisticCraftTorch
from xplique.concepts.torch.layered_model_latent_extractor import LayeredModelExtractorBuilder

SEED = 42


@pytest.fixture
def model_data():
    torch.manual_seed(SEED)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 2),
    ).eval()
    with torch.no_grad():
        model[0].weight.uniform_(0.1, 1.0)
        model[0].bias.zero_()
    images = torch.tensor(
        np.random.default_rng(SEED).uniform(0.1, 1.0, (2, 3, 4, 4)).astype(np.float32)
    )
    return model, images


def test_fitted_craft_save_load_preserves_sklearn_torch_results(tmp_path, model_data):
    model, images = model_data
    extractor = LayeredModelExtractorBuilder.build(model, split_layer=1, device="cpu", batch_size=2)
    craft = HolisticCraftTorch(
        extractor,
        number_of_concepts=2,
        factorizer=TorchSklearnNMFFactorizer(n_components=2, random_state=SEED, max_iter=1000),
    )
    craft.fit(images, class_id=1)
    craft.cmaps = craft.cmaps[:2]
    latent_data = extractor.input_to_latent(images)
    expected = craft.transform(images)
    expected_differentiable = craft.latent_to_concept_differentiable(latent_data).detach()
    path = tmp_path / "concepts.pkl"
    craft.save(path)

    new_extractor = LayeredModelExtractorBuilder.build(
        model, split_layer=1, device="cpu", batch_size=3
    )
    restored = HolisticCraftTorch.load(path, latent_extractor=new_extractor)

    assert restored.latent_extractor is new_extractor
    assert restored.batch_size == 3
    assert restored.number_of_concepts == 2
    assert restored.factorization.class_id == 1
    assert restored.factorization.reducer is restored.factorizer
    assert restored.factorizer.nmf_kwargs == craft.factorizer.nmf_kwargs
    assert len(restored.cmaps) == 2
    np.testing.assert_array_equal(restored.transform(), craft.transform())
    np.testing.assert_array_equal(
        restored.factorization.concept_bank_w, craft.factorization.concept_bank_w
    )
    np.testing.assert_allclose(restored.transform(images), expected)
    restored_latent_data = new_extractor.input_to_latent(images)
    torch.testing.assert_close(
        restored.latent_to_concept_differentiable(restored_latent_data),
        expected_differentiable,
    )


@pytest.fixture(params=[("cpu", "cpu"), ("cuda", "cpu"), ("cpu", "cuda")])
def persistence_devices(request):
    source_device, target_device = request.param
    if "cuda" in (source_device, target_device) and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return source_device, target_device


def test_fitted_craft_save_load_preserves_overcomplete_nmf(
    tmp_path, model_data, persistence_devices
):
    _check_overcomplete_save_load(tmp_path, model_data, "NMF", *persistence_devices)


def test_fitted_craft_save_load_preserves_overcomplete_semi_nmf(
    tmp_path, model_data, persistence_devices
):
    _check_overcomplete_save_load(tmp_path, model_data, "SemiNMF", *persistence_devices)


def test_fitted_craft_save_load_preserves_overcomplete_convex_nmf(
    tmp_path, model_data, persistence_devices
):
    _check_overcomplete_save_load(tmp_path, model_data, "ConvexNMF", *persistence_devices)


def _check_overcomplete_save_load(
    tmp_path, model_data, optimizer_name, source_device, target_device
):
    optimization = pytest.importorskip("overcomplete.optimization")
    model, images = model_data
    extractor = LayeredModelExtractorBuilder.build(
        model, split_layer=1, device=source_device, batch_size=2
    )
    torch.manual_seed(SEED)
    factorizer = OvercompleteFactorizer(
        getattr(optimization, optimizer_name), nb_concepts=2, device=source_device, tol=1e-3
    )
    craft = HolisticCraftTorch(extractor, number_of_concepts=2, factorizer=factorizer)
    craft.fit(images, class_id=1)
    path = tmp_path / "concepts.pkl"
    craft.save(path)

    assert factorizer.device == source_device
    assert factorizer.concept_model.get_dictionary().device.type == source_device
    new_extractor = LayeredModelExtractorBuilder.build(
        deepcopy(model), split_layer=1, device=target_device, batch_size=2
    )
    restored = HolisticCraftTorch.load(path, latent_extractor=new_extractor, device=target_device)

    assert restored.factorizer.device == target_device
    assert restored.factorizer.concept_model.device == target_device
    assert restored.factorizer.concept_model.get_dictionary().device.type == target_device
    assert restored.factorization.reducer is restored.factorizer
    assert restored.factorization.class_id == 1
    assert restored.factorizer.concept_model.tol == factorizer.concept_model.tol
    np.testing.assert_array_equal(restored.transform(), craft.transform())
    np.testing.assert_array_equal(
        restored.factorizer.get_concept_bank(), factorizer.get_concept_bank()
    )
    # Compare against a manual transfer: CPU and CUDA use different random streams.
    factorizer.concept_model.to(target_device)
    factorizer.concept_model.device = target_device
    factorizer.device = target_device
    activations = new_extractor.input_to_latent(images).get_activations()
    torch.manual_seed(SEED)
    expected = factorizer.encode(activations.reshape(-1, 4))
    torch.manual_seed(SEED)
    actual = restored.transform(images).reshape(-1, 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    coefficients = torch.ones((3, 2), device=target_device, requires_grad=True)
    decoded = restored.factorizer.decode(coefficients)
    decoded.sum().backward()
    assert coefficients.grad is not None
    assert torch.isfinite(coefficients.grad).all()
