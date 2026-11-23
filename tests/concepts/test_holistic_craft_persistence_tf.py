"""Save/load tests for TensorFlow HolisticCraft."""

import pickle

import numpy as np
import pytest
import tensorflow as tf
from sklearn.exceptions import NotFittedError

from xplique.concepts.tf.factorizer import TfSklearnNMFFactorizer
from xplique.concepts.tf.holistic_craft import HolisticCraftTf
from xplique.concepts.tf.layered_model_latent_extractor import LayeredModelExtractorBuilder


@pytest.fixture
def model_data():
    seed = 42
    inputs = tf.keras.Input(shape=(4, 4, 3))
    features = tf.keras.layers.Conv2D(
        4,
        1,
        activation="relu",
        kernel_initializer=tf.keras.initializers.RandomUniform(0.1, 1.0, seed=seed),
    )(inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = tf.keras.layers.Dense(2)(pooled)
    model = tf.keras.Model(inputs, outputs)
    images = tf.constant(
        np.random.default_rng(seed).uniform(0.1, 1.0, (2, 4, 4, 3)).astype(np.float32)
    )
    return model, images


@pytest.fixture
def latent_extractor_data(model_data):
    model, _ = model_data
    return LayeredModelExtractorBuilder.build(model, split_layer=1, batch_size=2)


@pytest.fixture
def craft_data(model_data, latent_extractor_data):
    _, images = model_data
    craft = HolisticCraftTf(
        latent_extractor_data,
        number_of_concepts=2,
        factorizer=TfSklearnNMFFactorizer(n_components=2, random_state=42, max_iter=1000),
    )
    craft.fit(images, class_id=1)
    return craft


def test_fitted_craft_save_load_preserves_sklearn_tf_results(tmp_path, model_data, craft_data):
    model, images = model_data
    craft = craft_data
    craft.cmaps = craft.cmaps[:2]
    latent_data = craft.latent_extractor.input_to_latent(images)
    expected = craft.transform(images)
    expected_differentiable = craft.latent_to_concept_differentiable(latent_data).numpy()
    path = tmp_path / "concepts.pkl"
    craft.save(path)

    extractor = LayeredModelExtractorBuilder.build(model, split_layer=1, batch_size=3)
    restored = HolisticCraftTf.load(path, latent_extractor=extractor)

    assert restored.latent_extractor is extractor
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
    restored_latent_data = extractor.input_to_latent(images)
    np.testing.assert_allclose(
        restored.latent_to_concept_differentiable(restored_latent_data).numpy(),
        expected_differentiable,
    )


def test_craft_save_rejects_unfitted_state_without_overwriting(tmp_path, latent_extractor_data):
    craft = HolisticCraftTf(latent_extractor_data, number_of_concepts=2)
    path = tmp_path / "concepts.pkl"
    path.write_bytes(b"existing checkpoint")
    with pytest.raises(NotFittedError):
        craft.save(path)
    assert path.read_bytes() == b"existing checkpoint"


def test_craft_load_rejects_unsupported_checkpoint(tmp_path, latent_extractor_data):
    path = tmp_path / "concepts.pkl"
    path.write_bytes(pickle.dumps({"format": "xplique.holistic_craft", "version": 999}))
    with pytest.raises(ValueError, match="format or version"):
        HolisticCraftTf.load(path, latent_extractor=latent_extractor_data)


def test_craft_load_rejects_other_framework(tmp_path, craft_data, latent_extractor_data):
    craft_data.framework = "torch"
    path = tmp_path / "concepts.pkl"
    craft_data.save(path)
    with pytest.raises(ValueError, match="framework"):
        HolisticCraftTf.load(path, latent_extractor=latent_extractor_data)
