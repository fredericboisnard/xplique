"""
Framework-agnostic CRAFT implementation for holistic model explanations.
"""

import dataclasses
import pickle
import warnings
from abc import ABC, abstractmethod
from inspect import signature
from os import PathLike
from typing import Any, Callable, List, Optional, Tuple, Union

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseButton, PickEvent
from matplotlib.collections import PathCollection
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter
from sklearn.exceptions import NotFittedError

from xplique.attributions.global_sensitivity_analysis.sobol_attribution_method import (
    SobolAttributionMethod,
)
from xplique.attributions.gradient_input import GradientInput
from xplique.commons.prediction_types import StructuredPrediction
from xplique.plots.image import _clip_percentile

from .craft import Factorization, Sensitivity
from .factorizer import SklearnNMFFactorizer
from .latent_extractor import EncodedData, LatentData, LatentExtractor


def show_ax(img, ax, **kwargs):
    """
    Display an image on a matplotlib axis with normalization.

    Converts channel-first images to channel-last format, normalizes pixel
    values to [0, 1] range, and displays without axis labels.

    Parameters
    ----------
    img
        Image array to display, either in channel-first (C, H, W) or
        channel-last (H, W, C) format
    ax
        Matplotlib axis object on which to display the image
    kwargs
        Additional keyword arguments passed to ax.imshow()
    """
    img = np.array(img, dtype=np.float32)
    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)

    img -= img.min()
    if img.max() > 0:
        img /= img.max()
    ax.imshow(img, **kwargs)
    ax.axis("off")


class PartialExplainer:
    """
    Wrapper for explainer classes to enable deferred instantiation.

    This class stores an explainer class and its configuration kwargs, allowing
    the explainer to be instantiated later when the model and batch_size become
    available during concept importance estimation.

    Parameters
    ----------
    explainer_class
        The explainer class to instantiate (e.g., GradientInput, SobolAttributionMethod).
        Must be callable and accept 'model' and 'batch_size' as keyword arguments.
    kwargs
        Configuration arguments for the explainer (e.g., operator, reducer, grid_size).
        Should NOT include 'model' or 'batch_size' as these will be provided during
        instantiation.

    Raises
    ------
    ValueError
        If 'model' or 'batch_size' are provided in kwargs, since these are reserved for
        later instantiation.
    """

    def __init__(self, explainer_class, **kwargs):
        # Validate that model and batch_size are not provided
        if "model" in kwargs or "batch_size" in kwargs:
            raise ValueError(
                "PartialExplainer should not receive 'model' or 'batch_size' arguments. "
                "These will be provided automatically during importance estimation."
            )

        self.explainer_class = explainer_class
        self.kwargs = kwargs

    def __call__(self, model, batch_size):
        """
        Instantiate the explainer with the provided model and batch_size.

        Parameters
        ----------
        model
            The model to explain
        batch_size
            Batch size for processing

        Returns
        -------
        explainer
            Instantiated explainer object
        """
        return self.explainer_class(model=model, batch_size=batch_size, **self.kwargs)


class HolisticCraft(ABC):
    """
    Framework-agnostic CRAFT implementation for holistic model explanations.

    This base class provides concept-based explanations for various model types
    (object detection, classification, etc.) by extracting and analyzing intermediate
    activations using Non-negative Matrix Factorization (NMF). It supports both
    TensorFlow and PyTorch through framework-specific subclasses.

    Ref. Fel et al.,  CRAFT Concept Recursive Activation FacTorization (2023).
    https://arxiv.org/abs/2211.10154
    Ref. Fel et al., A Holistic Approach to Unifying Automatic Concept Extraction
    and Concept Importance Estimation (2023).
    https://arxiv.org/pdf/2306.07304

    The workflow involves:
    1. Extracting latent activations from a computer vision model
    2. Factorizing activations into interpretable concepts using NMF
    3. Computing concept importance using gradient-based attribution methods
    4. Visualizing concepts as spatial heatmaps overlaid on input images

    Parameters
    ----------
    latent_extractor
        Extractor that splits the model into encoder (input to activations) and
        decoder (activations to predictions) for concept extraction
    number_of_concepts
        Number of concepts to extract via NMF decomposition
    device
        Device specification for tensor operations (framework-specific)
    factorizer
        Optional factorizer instance implementing the ConceptFactorizer protocol.
        If None, creates a default SklearnNMFFactorizer with alpha_W=1e-2 and
        max_iter=200

    Attributes
    ----------
    latent_extractor
        The latent extractor instance
    number_of_concepts
        Number of concepts extracted
    batch_size
        Batch size inherited from latent_extractor
    factorization
        Factorization object containing NMF results, populated after fit()
    factorizer
        Factorizer instance used for concept extraction
    device
        Device for tensor operations
    cmaps
        List of colormaps for visualization
    labels
        Dictionary mapping concept IDs to optional descriptive strings.
        Cleared when fitting new concepts.
    """

    def __init__(
        self,
        latent_extractor: LatentExtractor,
        number_of_concepts: int = 20,
        device: str = None,
        factorizer: Optional[Any] = None,
    ):
        self.latent_extractor = latent_extractor
        self.number_of_concepts = number_of_concepts
        self.batch_size = latent_extractor.batch_size
        self.factorization = None
        self.device = device
        self.labels: dict[int, str] = {}

        # Use provided factorizer or create default NMF factorizer
        if factorizer is None:
            self.factorizer = SklearnNMFFactorizer(
                n_components=number_of_concepts, alpha_W=1e-2, max_iter=200
            )
        else:
            self.factorizer = factorizer

        # Setup visualization colormaps
        self.cmaps = [Sensitivity._get_alpha_cmap(cmap) for cmap in plt.get_cmap("tab10").colors]

    def check_if_fitted(self):
        """Checks if the factorization model has been fitted to input data.

        Raises
        ------
        NotFittedError
            If the factorization model has not been fitted to input data.
        """
        if not self.factorizer.is_fitted or self.factorization is None:
            raise NotFittedError("The factorization model has not been fitted to input data yet.")

    def save(self, path: Union[str, PathLike]) -> None:
        """
        Save fitted concepts without the model or latent extractor.

        Parameters
        ----------
        path
            Destination pickle file. Its parent directory must already exist.

        Notes
        -----
        Includes the fitted factorizer, factorization results and colormaps.
        Only load files from trusted sources: pickle can execute arbitrary code.
        Use the same library versions when saving and loading.

        Raises
        ------
        NotFittedError
            If fit() has not been called yet.
        """
        self.check_if_fitted()
        state = {
            "format": "xplique.holistic_craft",
            "version": 1,
            "framework": self.framework,
            "number_of_concepts": self.number_of_concepts,
            "factorization": dataclasses.replace(self.factorization, reducer=None),
            "factorizer_class": type(self.factorizer),
            "factorizer": self.factorizer.get_state(),
            "cmaps": self.cmaps,
        }
        payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
        with open(path, "wb") as stream:
            stream.write(payload)

    @classmethod
    def load(cls, path: Union[str, PathLike], latent_extractor: LatentExtractor, **kwargs):
        """
        Restore fitted concepts using a supplied latent extractor.

        Parameters
        ----------
        path
            Pickle file created by save(). Only load trusted files.
        latent_extractor
            Extractor using the same model weights, extraction layer and
            preprocessing as during fit(). Its batch size is used on reload.
        **kwargs
            Framework-specific constructor options, such as device for PyTorch.

        Returns
        -------
        craft
            Fitted instance of the class used to call load().

        Raises
        ------
        ValueError
            If the checkpoint format, version or framework is incompatible.

        Warnings
        --------
        Loading a pickle file can execute arbitrary code. Never load an
        untrusted file. Matching library versions are required.
        """
        with open(path, "rb") as stream:
            state = pickle.load(stream)
        if (
            not isinstance(state, dict)
            or state.get("format") != "xplique.holistic_craft"
            or state.get("version") != 1
        ):
            raise ValueError("Unsupported HolisticCraft checkpoint format or version.")

        factorizer = state["factorizer_class"].from_state(state["factorizer"])
        factorization = dataclasses.replace(state["factorization"], reducer=factorizer)
        craft = cls(
            latent_extractor=latent_extractor,
            number_of_concepts=state["number_of_concepts"],
            factorizer=factorizer,
            **kwargs,
        )
        if craft.framework != state["framework"]:
            raise ValueError(
                "Checkpoint framework does not match the requested HolisticCraft class."
            )
        craft.factorization = factorization
        craft.cmaps = state["cmaps"]
        craft.check_if_fitted()
        return craft

    def fit(self, inputs, class_id: int = 0):
        """
        Fit NMF to extract concepts from latent activations.

        Processes input images through the latent extractor to obtain intermediate
        activations, then applies Non-negative Matrix Factorization to discover
        interpretable concepts. The concepts are spatial patterns in activation
        space that recur across different images and locations.

        Activations are converted to NumPy immediately to minimize device memory usage,
        which is especially important for large datasets and GPU processing.

        Parameters
        ----------
        inputs
            Input images to extract concepts from, as framework tensors or arrays
        class_id
            Target class ID for object detection (used in factorization metadata)

        """
        # Pass the data through the 1st part of the model, convert each batch to
        # numpy immediately to free device memory before the next batch
        activations_list = [
            latent_data.get_activations(as_numpy=True)
            for latent_data in self.latent_extractor.input_to_latent_generator(inputs)
        ]
        if not activations_list:
            raise ValueError("No activations extracted from inputs.")
        activations = np.concatenate(activations_list, axis=0)

        needs_reshape = len(activations.shape) > 2  # (N,H,W,C) or (N,Tokens,C)
        if needs_reshape:
            activations_original_shape = activations.shape[:-1]
            spatial_positions = int(np.prod(activations_original_shape[1:]))
            if spatial_positions <= 1:
                warnings.warn(
                    f"Latent activations have only {spatial_positions} spatial position(s) "
                    f"(shape {activations.shape}). CRAFT needs multiple spatial positions to "
                    f"extract meaningful concepts. Check your split_layer, it may be set "
                    f"too close to the end of the network (e.g. after a global pooling layer).",
                    UserWarning,
                    stacklevel=3,
                )
            # Activations are already in numpy format, reshape for factorization
            activations = np.reshape(activations, (-1, activations.shape[-1]))

        # Check if factorizer requires positive activations
        if self.factorizer.requires_positive_activations and np.any(activations < 0):
            raise ValueError(
                "Factorizer requires non-negative activations but received negative values."
            )

        # Apply factorizer to the activations
        concept_bank_w, coeffs_u = self.factorizer.fit(activations)
        concept_bank_w = concept_bank_w.astype(np.float32)

        # Reshape coefficients back to spatial dimensions
        if needs_reshape:
            coeffs_u = coeffs_u.reshape(*activations_original_shape, -1)

        self.factorization = Factorization(
            inputs=None,
            class_id=class_id,
            crops=None,
            reducer=self.factorizer,
            concept_bank_w=concept_bank_w,
            crops_u=None,
            coeffs_u=coeffs_u,
        )
        self.labels.clear()

    def transform(self, inputs=None, resize=None) -> np.ndarray:
        """Transform inputs to concept coefficients.

        This method encodes the inputs and returns only the concept coefficients
        as a concatenated numpy array, discarding the latent data.

        If inputs is None, returns the stored coefficients from fit() if available
        (useful for ConvexNMF which can only encode training data).

        Parameters
        ----------
        inputs
            Input images to transform. If None, returns stored coefficients from fit().
        resize
            Target size for resizing images

        Returns
        -------
        coeffs_u
            Concept coefficients for the inputs (or stored coefficients if inputs=None)

        Raises
        ------
        ValueError
            If inputs is None but no stored coefficients are available
        """
        # If no inputs provided, return stored coefficients from fit()
        if inputs is None:
            self.check_if_fitted()
            if self.factorization.coeffs_u is None:
                raise ValueError("No stored coefficients available, and no inputs given.")
            return self.factorization.coeffs_u

        # encode, but only return coeffs_u as a single tensor
        encoded_data = self.encode(inputs, resize)
        if not encoded_data:
            raise ValueError("No activations extracted from inputs.")
        # extract coeffs_u using named attribute access for clarity
        coeffs_u = np.concatenate([enc.coeffs_u for enc in encoded_data], axis=0)
        return coeffs_u

    def latent_to_concept(self, latent_data: LatentData) -> np.ndarray:
        """
        Transform latent data to concept coefficients.

        Projects latent activations onto the learned concept space using the
        fitted NMF model. This non-differentiable transform is faster than
        latent_to_concept_differentiable() but cannot be used for gradient-based
        methods.

        Parameters
        ----------
        latent_data
            Single image's latent representation containing activations

        Returns
        -------
        coeffs_u
            Concept coefficients, shape (H, W, n_concepts)

        Raises
        ------
        ValueError
            If latent_data is not a single LatentData instance
        NotFittedError
            If fit() has not been called yet
        """
        if not isinstance(latent_data, LatentData):
            raise ValueError(
                f"latent_to_concept() only accepts a single LatentData as input, "
                f"got {type(latent_data)}"
            )
        self.check_if_fitted()

        activations = latent_data.get_activations(as_numpy=True)
        needs_reshape = len(activations.shape) > 2  # (N,H,W,C) or (N,Tokens,C)
        if needs_reshape:
            activations_original_shape = activations.shape[:-1]
            activations = np.reshape(activations, (-1, activations.shape[-1]))

        # Encode activations to coefficients using the factorizer
        coeffs_u = self.factorizer.encode(activations)
        if needs_reshape:
            coeffs_u = np.reshape(coeffs_u, (*activations_original_shape, -1))
        return coeffs_u

    @abstractmethod
    def latent_to_concept_differentiable(self, latent_data: LatentData) -> Any:
        """
        Transform latent data to concept coefficients with gradient preservation.

        Uses a differentiable non-negative optimization procedure to project
        activations onto concepts while maintaining the computational graph for
        gradient-based attribution methods. Must be implemented by
        framework-specific subclasses.

        Parameters
        ----------
        latent_data
            Single image's latent representation containing activations

        Returns
        -------
        coeffs_u
            Concept coefficients as framework tensor with gradients
        """
        raise NotImplementedError

    @abstractmethod
    def _to_numpy(self, tensor: Any) -> np.ndarray:
        """Convert a framework-specific tensor to a numpy array.

        Parameters
        ----------
        tensor
            Framework tensor (torch.Tensor or tf.Tensor) or numpy array

        Returns
        -------
        array
            Numpy array
        """
        raise NotImplementedError

    @abstractmethod
    def _to_tensor(self, array: np.ndarray, dtype: Any = None) -> Any:
        """Convert a numpy array to a framework-specific tensor.

        Parameters
        ----------
        array
            Numpy array to convert
        dtype
            Target framework dtype (e.g., torch.float32 or tf.float32)

        Returns
        -------
        tensor
            Framework-specific tensor
        """
        raise NotImplementedError

    def encode(
        self,
        inputs: Union[np.ndarray, Any],
        resize: Optional[Tuple[int, int]] = None,
        differentiable: bool = False,
    ) -> List[EncodedData]:
        """Encode inputs to latent data and concept coefficients.

        Parameters
        ----------
        inputs
            Input images to encode
        resize
            Target size for resizing images
        differentiable
            If True, preserves gradients for backpropagation using differentiable
            non-negative optimization. If False (default), uses standard NMF
            transform which is faster but does not preserve gradients.

        Returns
        -------
        encoded_data
            List of EncodedData named tuples, each containing:
            - latent_data: LatentData object with intermediate activations
            - coeffs_u: Concept coefficients (numpy array or tensor with gradients)

            When differentiable=False, coeffs_u are numpy arrays.
            When differentiable=True, coeffs_u are framework tensors
            (torch.Tensor or tf.Tensor) with gradients preserved.
        """
        encoded_data = []
        for latent_data in self.latent_extractor.input_to_latent_generator(
            inputs, resize, keep_gradients=differentiable
        ):
            if differentiable:
                coeffs_u = self.latent_to_concept_differentiable(latent_data)
            else:
                coeffs_u = self.latent_to_concept(latent_data)
            encoded_data.append(EncodedData(latent_data, coeffs_u))
        return encoded_data

    def decode(
        self, latent_data: LatentData, coeffs_u: Union[np.ndarray, Any]
    ) -> StructuredPrediction:
        """Decode concept coefficients back to predictions.

        This method accepts a single LatentData and returns a prediction tensor
        that implements the StructuredPrediction protocol (either MultiBoxTensor for
        object detection or ClassifierTensor for classification).

        The latent_extractor.latent_to_logit() method returns predictions that
        are already formatted by the output_formatter:
        - A list with 1 element (PyTorch formatters)
        - A single tensor directly (TensorFlow formatters with batch_size=1)

        The formatter guarantees the output implements StructuredPrediction protocol.
        This method only handles unwrapping single-element lists.

        Parameters
        ----------
        latent_data
            Single image's latent representation (not batched)
        coeffs_u
            Concept coefficients for reconstruction

        Returns
        -------
        predictions
            Predictions implementing StructuredPrediction protocol (has filter()
            and to_batched_tensor() methods). Concrete types are MultiBoxTensor
            for object detection or ClassifierTensor for classification.

        Raises
        ------
        ValueError
            If latent_data is not a single LatentData instance, or if
            latent_to_logit returns a list with != 1 elements
        """
        if not isinstance(latent_data, LatentData):
            raise ValueError("decode() only accepts a single LatentData as input")

        result = self._decode_coefficients(latent_data, coeffs_u)

        # Public decoding returns one structured prediction. Internal attribution
        # decoding uses _decode_coefficients() directly to handle perturbation batches.
        if isinstance(result, list):
            if len(result) != 1:
                raise ValueError(
                    f"Expected single-element list for single LatentData, "
                    f"got {len(result)} elements"
                )
            result = result[0]

        return result

    def _decode_coefficients(
        self, latent_data: LatentData, coeffs_u: Union[np.ndarray, Any]
    ) -> Any:
        """Reconstruct latent activations and return raw formatted predictions."""
        self.check_if_fitted()

        # Convert coeffs_u to framework tensor if needed
        if isinstance(coeffs_u, np.ndarray):
            coeffs_u = self._to_tensor(coeffs_u, dtype=self._framework_module.float32)

        # Reconstruct activations from concepts
        concept_bank_tensor = self._to_tensor(
            self.factorization.concept_bank_w, dtype=self._framework_module.float32
        )
        activations = coeffs_u @ concept_bank_tensor

        # Set activations and decode through model
        latent_data.set_activations(activations)
        return self.latent_extractor.latent_to_logit(latent_data)

    def compute_explanation_per_concept(
        self,
        images: np.ndarray,
        partial_explainer: PartialExplainer,
        class_id: Optional[int] = None,
        confidence: Optional[float] = None,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Compute explanations per concept using the provided explainer.

        Wraps the concept decoder in a framework specific wrapper for compatibility
        with Xplique attribution methods.

        For each image, creates a concept decoder and uses the specified attribution
        method to compute how much each concept contributes to the filtered detections.

        Parameters
        ----------
        images
            Input images as numpy arrays
        partial_explainer
            PartialExplainer instance that creates an attribution explainer when called
            with model and batch_size arguments
        class_id
            Target class ID for filtering detections
        confidence
            Confidence threshold for filtering detections
        verbose
            If True, prints progress information during processing

        Returns
        -------
        explanations
            Concatenated explanations for all images, shape (N, H, W, n_concepts)

        Raises
        ------
        TypeError
            If partial_explainer is not a PartialExplainer instance
        """
        if not isinstance(partial_explainer, PartialExplainer):
            raise TypeError(
                f"partial_explainer must be a PartialExplainer instance,"
                f" got {type(partial_explainer).__name__}.\n"
                f"Wrap your explainer class using PartialExplainer, e.g., "
                f"PartialExplainer(GradientInput, operator=my_operator)"
            )

        explanation_list = []

        # Targets and decoder metadata are prepared per image. Each explainer can
        # still batch coefficient perturbations using the configured batch size.
        with self.latent_extractor.temporary_force_batch_size(1):
            # Encode images to get latent data and concept coefficients
            # The list is composed of 1 EncodedData per image because
            # object detection models can return various number of
            # detection boxes per image
            encoded_data_list = self.encode(images)
            if not encoded_data_list:
                raise ValueError("No latent data extracted from inputs.")

            total_images = len(encoded_data_list)
            for i, enc in enumerate(encoded_data_list):
                if verbose:
                    print(f"\rProcessing image {i + 1}/{total_images}...", end="", flush=True)
                # Pass 1 (no gradients): plain forward pass to build attribution targets.
                decoded_result = self.decode(enc.latent_data, enc.coeffs_u)
                filtered_result = decoded_result.filter(class_id=class_id, confidence=confidence)
                expected_explanation_shape = tuple(enc.coeffs_u.shape)
                is_empty = (
                    bool(filtered_result.is_empty)
                    if hasattr(filtered_result, "is_empty")
                    else len(filtered_result) == 0
                )
                if is_empty:  # No detection
                    explanation = np.zeros(expected_explanation_shape)
                    if verbose:
                        print(
                            f"\nNo detection for image {i}, returning zero explanation "
                            f"of shape {explanation.shape}"
                        )
                else:
                    targets = self._to_numpy(
                        filtered_result.to_attribution_target(class_id).to_batched_tensor()
                    )
                    decoder = self.make_concept_decoder(enc.latent_data)
                    explainer_instance = partial_explainer(
                        model=decoder, batch_size=self.batch_size
                    )

                    # Pass 2 (differentiable): explainer calls ConceptDecoder internally to compute
                    # gradients. Explain the importance of each concept w.r.t the targets.
                    explanation = explainer_instance.explain(enc.coeffs_u, targets)
                    explanation = self._to_numpy(explanation)
                    if explanation.shape != expected_explanation_shape:
                        raise ValueError(
                            f"Explanation shape {explanation.shape} does not match expected shape "
                            f"{expected_explanation_shape} for image {i}. Check that the explainer "
                            f"and concept decoder are correctly implemented."
                        )
                explanation_list.append(explanation)
            if verbose:
                # Print newline after all images are processed
                print()
        return np.concatenate(explanation_list, axis=0)

    @abstractmethod
    def make_concept_decoder(self, latent_data: LatentData) -> Any:
        """Creates a concept decoder for gradient-based attribution.

        The decoder is bound to a specific image's latent representation and
        accepts concept coefficients as input. Suitable for computing gradients
        with respect to concepts using attribution methods like GradientInput.

        Parameters
        ----------
        latent_data
            Image-specific latent representation

        Returns
        -------
        decoder
            ConceptDecoder instance with signature: (coeffs_u) -> predictions
        """
        raise NotImplementedError

    def _prepare_display_concept_inputs(
        self,
        images: Union[np.ndarray, List[Any]],
        coeffs_u: Optional[np.ndarray],
        order: Optional[List[int]],
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Normalise images and coefficients for display methods.

        Computes concept coefficients when not provided, reshapes token-based
        coefficients to spatial form, converts images to HWC numpy arrays, and
        resolves the ordered list of concept IDs.

        Parameters
        ----------
        images
            Input images as a batch tensor or list of tensors/arrays
        coeffs_u
            Pre-computed concept coefficients, or None to compute via transform()
        order
            Optional list of concept IDs. If None, uses sequential order.

        Returns
        -------
        images_np
            Images as HWC numpy arrays, shape (N, H, W, C)
        coeffs_u
            Concept coefficients, shape (N, H, W, n_concepts)
        concepts_id
            Ordered list of concept IDs to display
        """
        # encode images
        if coeffs_u is None:
            coeffs_u = self.transform(images)
            # coeffs_u shape is (N, H, W, C) or (N, Tokens, C)

        if len(coeffs_u.shape) == 3:
            # Reshape (N, Tokens, C) to (N, H, W, C)
            num_images, num_tokens, num_concepts = coeffs_u.shape
            height = width = int(np.sqrt(num_tokens))  # Only valid if Tokens is a perfect square
            if height * width != num_tokens:
                raise ValueError(
                    f"Cannot reshape coeffs_u of shape {coeffs_u.shape} to (N, H, W, C) "
                    f"because Tokens is not a perfect square."
                )
            coeffs_u = coeffs_u.reshape(num_images, height, width, num_concepts)
        elif len(coeffs_u.shape) != 4:
            raise ValueError(
                "coeffs_u must have shape (N, H, W, n_concepts) or (N, tokens, n_concepts)"
            )

        if coeffs_u.shape[-1] != self.number_of_concepts:
            raise ValueError(
                f"coeffs_u contains {coeffs_u.shape[-1]} concepts, expected "
                f"{self.number_of_concepts}"
            )

        # convert images to HWC numpy format for display
        if self.framework == "torch":
            # channel first (C, H, W) -> channel last (H, W, C) for each image
            images_np = np.stack([self._to_numpy(img.squeeze().permute(1, 2, 0)) for img in images])
        else:
            images_np = np.stack([self._to_numpy(img) for img in images])

        concepts_id = self._resolve_concept_ids(order, "order")
        return images_np, coeffs_u, concepts_id

    def _resolve_concept_ids(
        self, concept_ids: Optional[List[int]], parameter_name: str = "concept_ids"
    ) -> List[int]:
        if concept_ids is None:
            return list(range(self.number_of_concepts))
        try:
            ids = list(concept_ids)
        except TypeError as error:
            raise ValueError(f"{parameter_name} must be an iterable of concept IDs") from error
        if not ids:
            raise ValueError(f"{parameter_name} must contain at least one concept ID")
        if len(ids) > self.number_of_concepts:
            raise ValueError(f"{parameter_name} cannot contain more IDs than number_of_concepts")
        if any(
            not isinstance(concept_id, (int, np.integer))
            or isinstance(concept_id, bool)
            or not 0 <= concept_id < self.number_of_concepts
            for concept_id in ids
        ):
            raise ValueError(
                f"{parameter_name} concept IDs must be integers between 0 and "
                f"{self.number_of_concepts - 1}"
            )
        if len(set(ids)) != len(ids):
            raise ValueError(f"{parameter_name} cannot contain duplicate concept IDs")
        return ids

    def _get_concept_cmap(self, concept_idx: int) -> Colormap:
        """Return the colormap associated with a concept in all visualizations."""
        return self.cmaps[::-1][concept_idx % len(self.cmaps)]

    def _get_concept_label(self, concept_idx: int) -> str:
        """Format a concept ID with its optional descriptive label."""
        label = self.labels.get(concept_idx, "")
        return f"#{concept_idx} {label}" if label else f"#{concept_idx}"

    def _prepare_cluster_graph_importances(
        self,
        importance: np.ndarray,
        concept_ids: Optional[List[int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        importance = np.asarray(importance)
        if (
            importance.ndim != 2
            or importance.shape[1] != self.number_of_concepts
            or importance.shape[0] < 3
            or importance.size == 0
        ):
            raise ValueError(
                "importance must have shape (N, number_of_concepts) "
                "with at least three samples and non-empty dimensions."
            )
        if not np.isfinite(importance).all():
            raise ValueError("importance must contain only finite values.")
        selected_ids = np.asarray(self._resolve_concept_ids(concept_ids))
        return importance, selected_ids

    def display_strategic_cluster_graph(
        self,
        importance: np.ndarray,
        concept_ids: Optional[List[int]] = None,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        random_state: Optional[int] = 0,
        show_density: bool = True,
        ax: Optional[Axes] = None,
    ) -> Figure:
        """
        Project local concept importances with UMAP, colored by dominant concept.

        Parameters
        ----------
        importance
            Per-image concept importance matrix, shape (N, n_concepts).
            At least three samples are required. Values are used as supplied,
            without spatial reduction, absolute values or normalization.
        concept_ids
            Explicit concept IDs to use before UMAP and dominant-concept
            assignment, in the supplied order. IDs and colors are preserved.
            Must be non-empty, unique and in range. None keeps all concepts.
        n_neighbors
            UMAP neighborhood size, at least 2. Capped at N - 1.
        min_dist
            UMAP minimum distance between embedded points. Default is 0.1.
        random_state
            UMAP random seed. Default is 0 for reproducibility.
        show_density
            Add separate density contours for each dominant concept, using
            translucent concept colors beneath the points. Default is True.
            Density is computed in the projected UMAP space, not the original
            importance space, and does not define clusters.
        ax
            Optional axis on which to draw.

        Returns
        -------
        fig
            Matplotlib figure containing the scatter plot and concept legend.
            Colors follow the same concept IDs and colormaps as the heatmaps.

        Notes
        -----
        Requires the optional dependency installed with ``pip install xplique[umap]``.
        Each point is colored by argmax of its local importance vector; ties,
        including all-zero vectors, select the first concept. Filter samples with
        no importance before plotting if they should not be assigned a strategy.
        As in the heatmaps, colors repeat when concepts outnumber the colormaps.
        Uses the modern layout pipeline with Adam when supported by UMAP;
        older versions retain their legacy pipeline.
        All images are retained, even if their selected importances are zero;
        ties select the first selected concept. Reduce spatial explanations with
        reduce_to_importance(aggregation_reducer=None) before calling.
        """
        importances, selected_ids = self._prepare_cluster_graph_importances(importance, concept_ids)
        return self._plot_strategic_cluster_graph(
            importances, selected_ids, n_neighbors, min_dist, random_state, show_density, ax
        )

    def _plot_strategic_cluster_graph(
        self,
        importance: np.ndarray,
        selected_ids: np.ndarray,
        n_neighbors: int,
        min_dist: float,
        random_state: Optional[int],
        show_density: bool,
        ax: Optional[Axes],
    ) -> Figure:
        """Draw the strategic cluster graph from prepared importances and concept IDs."""
        if (
            isinstance(n_neighbors, bool)
            or not isinstance(n_neighbors, (int, np.integer))
            or n_neighbors < 2
        ):
            raise ValueError("n_neighbors must be an integer greater than or equal to 2.")
        try:
            from umap import UMAP
        except ModuleNotFoundError as error:
            if error.name != "umap":
                raise
            raise ModuleNotFoundError(
                "Strategic cluster graphs require umap-learn. "
                "Install it with: pip install 'xplique[umap]'"
            ) from error

        importances = importance[:, selected_ids]
        layout_options = {}
        if "compatibility_layout" in signature(UMAP).parameters:
            layout_options["compatibility_layout"] = False
        coordinates = UMAP(
            n_components=2,
            n_neighbors=min(n_neighbors, len(importances) - 1),
            min_dist=min_dist,
            random_state=random_state,
            init="random",  # Spectral initialization requires more than three samples.
            n_jobs=1,
            **layout_options,
        ).fit_transform(importances)
        dominant = selected_ids[np.argmax(importances, axis=-1)]
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6))
        if show_density:
            # A smoothed histogram also handles coincident or collinear points.
            span = np.ptp(coordinates, axis=0)
            padding = 0.15 * np.where(span > 0, span, 1.0)
            bounds = np.column_stack(
                (coordinates.min(axis=0) - padding, coordinates.max(axis=0) + padding)
            )
        for concept_idx in np.unique(dominant):
            mask = dominant == concept_idx
            color = self._get_concept_cmap(concept_idx)(1.0)[:3]
            if show_density:
                counts, x_edges, y_edges = np.histogram2d(
                    coordinates[mask, 0], coordinates[mask, 1], bins=100, range=bounds
                )
                density = gaussian_filter(counts.T, sigma=5, mode="constant")
                x_centers = (x_edges[:-1] + x_edges[1:]) / 2
                y_centers = (y_edges[:-1] + y_edges[1:]) / 2
                levels = np.linspace(density.max() * 0.05, density.max(), 7)
                ax.contourf(
                    x_centers,
                    y_centers,
                    density,
                    levels=levels,
                    colors=[(*color, alpha) for alpha in np.linspace(0.05, 0.25, 6)],
                    zorder=0,
                )
                ax.contour(
                    x_centers,
                    y_centers,
                    density,
                    levels=levels,
                    colors=[color],
                    linewidths=0.6,
                    alpha=0.4,
                    zorder=1,
                )
            ax.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                color=color,
                label=f"concept {self._get_concept_label(concept_idx)}",
                zorder=2,
            )
        ax.set_title("Strategic cluster graph")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.legend()
        return ax.get_figure()

    def display_interactive_cluster_graph(
        self,
        importance: np.ndarray,
        images: np.ndarray,
        coeffs_u: Optional[np.ndarray] = None,
        image_indices: Optional[Union[List[int], np.ndarray]] = None,
        concept_ids: Optional[List[int]] = None,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        random_state: Optional[int] = 0,
        show_density: bool = True,
        filter_percentile: int = 80,
        clip_percentile: int = 5,
    ) -> Figure:
        """
        Explore a strategic cluster graph by clicking images and concept heatmaps.

        Parameters
        ----------
        importance
            Per-image concept importance matrix, shape (N, n_concepts).
            At least three samples are required. Values are used as supplied,
            without spatial reduction, absolute values or normalization.
        images
            Original display images as a NumPy batch (M, H, W, C), with 1, 3 or
            4 channels. Use unnormalized images, not model input tensors.
        coeffs_u
            Pre-computed coefficients of shape (M, H', W', n_concepts), aligned
            with images. None reuses the coefficients stored during fit(), so
            images must be the training images in their original order.
            For another dataset, supply its coefficients explicitly.
            No fit, model inference or attribution is performed by this method.
        image_indices
            Original image index for each importance row, shape (N,). Use this
            when importances are filtered or reordered. None requires N == M
            and uses the image order. Panel titles use these zero-based indices.
        concept_ids
            Concept IDs to project and display, preserving their order and
            colors. None keeps all concepts.
        n_neighbors, min_dist, random_state
            UMAP options shared with display_strategic_cluster_graph.
        show_density
            Show translucent density contours per dominant concept. Default True.
        filter_percentile, clip_percentile
            Heatmap display options shared with display_concept_heatmap.

        Returns
        -------
        fig
            Figure with the UMAP on the left and image, local importances and
            selected concept activation heatmaps on the right. A black circle
            marks the selection. Callbacks remain connected while the figure lives.

        Notes
        -----
        Requires UMAP and an interactive Matplotlib backend.
        Left-click a point with zoom/pan disabled. If points overlap within the
        same concept, the closest point in screen pixels is selected.
        """
        importances, selected_ids = self._prepare_cluster_graph_importances(importance, concept_ids)
        images = np.asarray(images)
        coeffs_u = np.asarray(self.transform() if coeffs_u is None else coeffs_u)
        if images.ndim != 4 or images.shape[-1] not in {1, 3, 4} or images.size == 0:
            raise ValueError("images must have non-empty shape (M, H, W, C) with C in {1, 3, 4}.")
        if (
            coeffs_u.ndim != 4
            or coeffs_u.shape[0] != len(images)
            or coeffs_u.shape[-1] != self.number_of_concepts
            or coeffs_u.size == 0
        ):
            raise ValueError("coeffs_u must have non-empty shape (M, H, W, number_of_concepts).")
        if not np.isfinite(coeffs_u).all():
            raise ValueError("coeffs_u must contain only finite values.")
        sample_indices = (
            np.arange(len(images)) if image_indices is None else np.asarray(image_indices)
        )
        if (
            sample_indices.shape != (len(importances),)
            or not np.issubdtype(sample_indices.dtype, np.integer)
            or np.any(sample_indices < 0)
            or np.any(sample_indices >= len(images))
        ):
            raise ValueError(
                "image_indices must map each importance row to a valid integer image index."
            )
        if plt.get_backend().lower() in {"agg", "module://matplotlib_inline.backend_inline"}:
            warnings.warn(
                "An interactive Matplotlib backend is required for clicking points. "
                "In notebooks, install ipympl and run %matplotlib widget.",
                UserWarning,
                stacklevel=2,
            )

        # Left side : the strategic cluster graph
        panel_rows = 1 + (len(selected_ids) + 1) // 2
        fig = plt.figure(figsize=(16, max(8, 2.5 * panel_rows)), constrained_layout=True)
        grid = fig.add_gridspec(panel_rows, 4)
        cluster_ax = fig.add_subplot(grid[:, :2])
        self._plot_strategic_cluster_graph(
            importances,
            selected_ids,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
            ax=cluster_ax,
            show_density=show_density,
        )
        # Right side : the selected image, concept importance, and heatmaps
        image_ax = fig.add_subplot(grid[0, 2])
        importance_ax = fig.add_subplot(grid[0, 3])
        heatmap_axes = [
            fig.add_subplot(grid[1 + i // 2, 2 + i % 2]) for i in range(len(selected_ids))
        ]
        dominant = selected_ids[np.argmax(importances[:, selected_ids], axis=1)]
        rows_by_label = {
            f"concept {self._get_concept_label(idx)}": np.flatnonzero(dominant == idx)
            for idx in np.unique(dominant)
        }
        point_to_row = {
            artist: rows_by_label[artist.get_label()]
            for artist in cluster_ax.collections
            if isinstance(artist, PathCollection) and artist.get_label() in rows_by_label
        }
        # Enable picking for the points in the cluster graph
        for artist in point_to_row:
            artist.set_picker(5)
        marker = cluster_ax.scatter(
            [],
            [],
            s=150,
            facecolors="none",
            edgecolors="black",
            linewidths=1.5,
            zorder=3,
        )
        colors = [self._get_concept_cmap(idx)(1.0) for idx in selected_ids]

        def show_sample(row: int, coordinate: np.ndarray) -> None:
            """Display the selected sample image and its associated concept importance and heatmaps."""
            image_index = sample_indices[row]
            image_ax.clear()
            image_ax.imshow(images[image_index])
            image_ax.set_title(f"Image #{image_index}")
            image_ax.axis("off")
            importance_ax.clear()
            importance_ax.barh(
                np.arange(len(selected_ids)),
                importances[row, selected_ids],
                color=colors,
            )
            importance_ax.set_yticks(
                np.arange(len(selected_ids)),
                labels=[self._get_concept_label(idx) for idx in selected_ids],
            )
            importance_ax.invert_yaxis()
            importance_ax.axvline(0, color="grey", linewidth=0.5)
            importance_ax.set_title("Concept Importance")
            for idx, heatmap_ax in zip(selected_ids, heatmap_axes):
                heatmap_ax.clear()
                self.display_concept_heatmap(
                    image=images[image_index],
                    concept_heatmap=coeffs_u[image_index, :, :, idx],
                    concept_idx=idx,
                    ax=heatmap_ax,
                    filter_percentile=filter_percentile,
                    clip_percentile=clip_percentile,
                )
                heatmap_ax.set_title(f"Concept {self._get_concept_label(idx)}")
                heatmap_ax.axis("off")
            marker.set_offsets(np.asarray(coordinate).reshape(1, 2))
            fig.canvas.draw_idle()

        def on_pick(event: PickEvent) -> None:
            artist = event.artist
            if not isinstance(artist, PathCollection) or artist not in point_to_row:
                return
            if not len(event.ind):
                return
            if event.mouseevent.button != MouseButton.LEFT or cluster_ax.get_navigate_mode():
                return
            coordinates = artist.get_offsets()[event.ind]
            screen_coordinates = artist.get_offset_transform().transform(coordinates)
            cursor = np.array([event.mouseevent.x, event.mouseevent.y])
            nearest = np.argmin(np.sum((screen_coordinates - cursor) ** 2, axis=1))
            row = point_to_row[artist][event.ind[nearest]]
            show_sample(row, coordinates[nearest])

        fig.canvas.mpl_connect("pick_event", on_pick)
        first_artist = next(iter(point_to_row))
        show_sample(point_to_row[first_artist][0], first_artist.get_offsets()[0])
        return fig

    def display_concept_heatmap(
        self,
        image: np.ndarray,
        concept_heatmap: np.ndarray,
        concept_idx: int,
        ax: Any,
        filter_percentile: int = 80,
        clip_percentile: int = 5,
    ) -> None:
        """Overlay a single concept heatmap on a single image.

        Displays the image on the given axis, then overlays the concept activation
        heatmap after filtering low activations, resizing to image resolution, and
        clipping outlier values.

        Parameters
        ----------
        image
            Single image as HWC numpy array, shape (H, W, C)
        concept_heatmap
            Raw concept activation map, shape (H', W')
        concept_idx
            Index of the concept, used to select the colormap
        ax
            Matplotlib axis on which to draw
        filter_percentile
            Percentile used to filter the concept heatmap
            (only show concept if excess N-th percentile). Defaults to 80.
        clip_percentile
            Percentile value to use if clipping is needed when drawing the concept,
            e.g a value of 1 will perform a clipping between percentile 1 and 99.
            This parameter allows to avoid outliers in case of too extreme values.
            Default to 5.
        """
        dsize = (image.shape[1], image.shape[0])  # cv2 expects (width, height)

        # Display the image
        show_ax(image, ax=ax)

        # only show concept if excess N-th percentile
        sigma = np.percentile(concept_heatmap.flatten(), filter_percentile)
        heatmap = concept_heatmap * (concept_heatmap > sigma)

        # resize the heatmap before clipping
        heatmap = cv2.resize(heatmap[:, :, None], dsize=dsize, interpolation=cv2.INTER_CUBIC)
        heatmap = _clip_percentile(heatmap, clip_percentile)

        # Display the heatmap overlay
        show_ax(heatmap, cmap=self._get_concept_cmap(concept_idx), alpha=0.5, ax=ax)

    def display_images_per_concept(
        self,
        images: np.ndarray,
        coeffs_u: Optional[np.ndarray] = None,
        filter_percentile: int = 80,
        clip_percentile: int = 5,
        order: Optional[List[int]] = None,
    ) -> Figure:
        """
        Display concept heatmaps overlaid on images.

        Creates a grid visualization with one row per image and one column per
        concept. Each cell shows the input image with a heatmap overlay indicating
        where that concept is activated.

        Parameters
        ----------
        images
            Input images to visualize (array of shape (N, H, W, C) for tensorflow or (N, C, H, W)
            for pytorch)
        coeffs_u
            Optional pre-computed coefficients, shape (N, H, W, C) or (N, Tokens, C).
            If None, coefficients will be computed via transform(images).
        filter_percentile
            Percentile used to filter the concept heatmap
            (only show concept if excess N-th percentile). Defaults to 80.
        clip_percentile
             Percentile value to use if clipping is needed when drawing the concept,
            e.g a value of 1 will perform a clipping between percentile 1 and 99.
            This parameter allows to avoid outliers in case of too extreme values.
            Default to 5.
        order
            Optional list of concept IDs to specify display order. If None,
            concepts are shown in sequential order

        Returns
        -------
        fig
            matplotlib figure with len(images) rows and number_of_concepts columns
        """
        images_np, coeffs_u, concepts_id = self._prepare_display_concept_inputs(
            images, coeffs_u, order
        )

        nb_cols = len(concepts_id)
        nb_rows = len(images_np)

        fig, axs = plt.subplots(nb_rows, nb_cols, figsize=(2 * nb_cols, 2 * nb_rows))
        axs = np.asarray(axs).reshape(nb_rows, nb_cols)

        for i, c_i in enumerate(concepts_id):
            axs[0, i].set_title(f"concept {self._get_concept_label(c_i)}", fontsize=10)

        # Display a heatmap per concept, per image
        for i, c_i in enumerate(concepts_id):
            for image_id, image in enumerate(images_np):
                self.display_concept_heatmap(
                    image=image,
                    concept_heatmap=coeffs_u[image_id, :, :, c_i],
                    concept_idx=c_i,
                    ax=axs[image_id, i],
                    filter_percentile=filter_percentile,
                    clip_percentile=clip_percentile,
                )
        return fig

    def get_topk_images_per_concept(
        self,
        coeffs_u: np.ndarray,
        topk: int = 3,
    ) -> np.ndarray:
        """Return the indices of the top images for each concept, ranked by mean activation.

        Parameters
        ----------
        coeffs_u
            Concept coefficients, shape (N, H, W, n_concepts)
        topk
            Number of top images to return per concept (default: 3)

        Returns
        -------
        top_image_ids
            Array of shape (n_concepts, topk) containing the indices of the top images
            for each concept, ranked by descending mean activation
        """
        # Compute mean activation per image per concept: (N, n_concepts)
        mean_activations = np.mean(coeffs_u, axis=(1, 2))

        # For each concept, find the top-k image indices by descending mean activation
        top_image_ids = np.argsort(mean_activations, axis=0)[::-1, :][:topk, :].T
        # top_image_ids shape: (n_concepts, topk)
        return top_image_ids

    def display_top_images_per_concept(
        self,
        images: Union[np.ndarray, List[Any]],
        topk: int = 3,
        filter_percentile: int = 80,
        clip_percentile: int = 5,
        order: Optional[List[int]] = None,
        coeffs_u: Optional[np.ndarray] = None,
    ) -> Figure:
        """Display top N images per concept ranked by average activation.

        Parameters
        ----------
        images
            Input images (as framework tensors or numpy arrays)
        topk
            Number of top images to display per concept (default: 3)
        filter_percentile
            Percentile threshold for filtering heatmaps (default: 80)
        clip_percentile
            Percentile for clipping heatmap values (default: 5)
        order
            Optional list of concept IDs to specify display order
        coeffs_u
            Optional pre-computed concept coefficients. If None, will call
            self.transform(images) to compute them. Use this to pass the
            coefficients stored in factorization.coeffs_u after fit().

        Returns
        -------
        fig
            matplotlib figure with topk rows and number_of_concepts columns
        """
        images_np, coeffs_u, concepts_id = self._prepare_display_concept_inputs(
            images, coeffs_u, order
        )

        nb_rows = topk
        nb_cols = len(concepts_id)
        fig, axs = plt.subplots(nb_rows, nb_cols, figsize=(2 * nb_cols, 2 * nb_rows))
        axs = np.asarray(axs).reshape(nb_rows, nb_cols)

        for i, c_i in enumerate(concepts_id):
            axs[0, i].set_title(f"concept {self._get_concept_label(c_i)}", fontsize=10)

        # Get top image indices for all concepts at once: (n_concepts, topk)
        topk_images_ids = self.get_topk_images_per_concept(coeffs_u, topk)

        for i, c_i in enumerate(concepts_id):
            for j, image_id in enumerate(topk_images_ids[c_i]):
                self.display_concept_heatmap(
                    image=images_np[image_id],
                    concept_heatmap=coeffs_u[image_id, :, :, c_i],
                    concept_idx=c_i,
                    ax=axs[j, i],
                    filter_percentile=filter_percentile,
                    clip_percentile=clip_percentile,
                )

        return fig

    def estimate_importance(
        self,
        images: Union[np.ndarray, List[Any]],
        operator: Callable,
        class_id: int,
        method: str = "gradient_input",
        confidence: float = 0.9,
        spatial_reducer: Optional[str] = "mean",
        abs_before_reduce: bool = True,
        aggregation_reducer: Optional[str] = "mean",
        verbose: bool = False,
        **method_kwargs: Any,
    ) -> np.ndarray:
        """
        Estimate concept importance using the specified attribution method.

        Parameters
        ----------
        images
            Input images to analyze
        operator
            Function to extract target values from predictions
        class_id
            Target class ID for filtering detections
        confidence
            Confidence threshold for filtering detections (default: 0.9)
        method
            Attribution method: "gradient_input" or "sobol" (default: "gradient_input")
        spatial_reducer
            Reducer to use on the spatial dimension of the raw explanations.
            Explanation has shape (num_images, height, width, num_concepts) and will be reduced
            to (num_images, num_concepts) before final aggregation.
            Either "min", "mean", "max", "sum", or `None` to ignore. Default is "mean".
        abs_before_reduce
            Whether to take the absolute value of the explanations before spatial reduction
            (default: True)
        aggregation_reducer
            Reducer to use on the image dimension after spatial reduction.
            Either "min", "mean", "max", "sum", or `None` to ignore. Default is "mean".
            Transform spatial explanations from shape (num_images, num_concepts) to the final
            importances (num_concepts,).
        verbose
            If True, prints progress information during processing
        **method_kwargs
            Additional keyword arguments for the attribution method, such as 'grid_size'
            and 'nb_design' for the Sobol method

        Returns
        -------
        importances
            Importance scores for each concept, shape (n_concepts,)
        """
        if method == "gradient_input":
            method_kwargs.setdefault("operator", operator)
            method_kwargs.setdefault("reducer", None)
            explainer = PartialExplainer(GradientInput, **method_kwargs)
        elif method == "sobol":
            # set default values for Sobol-specific parameters if not provided
            method_kwargs.setdefault("grid_size", 8)
            method_kwargs.setdefault("nb_design", 32)
            method_kwargs.setdefault("perturbation_function", "amplitude")
            method_kwargs.setdefault("nb_channels", self.number_of_concepts)
            method_kwargs.setdefault("operator", operator)
            explainer = PartialExplainer(SobolAttributionMethod, **method_kwargs)
        else:
            raise ValueError(f"Unknown attribution method: {method}")

        # explainer is a PartialExplainer that creates an explainer with
        # all the necessary arguments except the model and bach_size which
        # will be provided in compute_explanation_per_concept when the
        # concept decoder is created
        explanation = self.compute_explanation_per_concept(
            images, explainer, class_id, confidence, verbose
        )
        return self.reduce_to_importance(
            explanation,
            spatial_reducer=spatial_reducer,
            abs_before_reduce=abs_before_reduce,
            aggregation_reducer=aggregation_reducer,
        )

    def reduce_to_importance(
        self,
        explanation: np.ndarray,
        spatial_reducer: Optional[str] = "max",
        abs_before_reduce: bool = True,
        aggregation_reducer: Optional[str] = "mean",
    ) -> np.ndarray:
        """
        Reduce pre-computed concept explanations to global importance scores.

        Parameters
        ----------
        explanation
            Per-concept explanations, shape (N, H, W, n_concepts), as returned by
            :meth:`compute_explanation_per_concept`.
        spatial_reducer
            Reducer applied over the spatial dimensions (H, W) to collapse each image
            to a per-concept score vector. Either "min", "mean", "max", "sum", "median"
            or `None` to skip. Default is "max".
        abs_before_reduce
            Whether to take the absolute value of explanations before spatial reduction.
            Default is True.
        aggregation_reducer
            Reducer applied over the image dimension after spatial reduction to produce
            a single score per concept. Either "min", "mean", "max", "sum", "median"
            or `None` to skip (returns per-image scores). Default is "mean".

        Returns
        -------
        importances
            Importance scores for each concept, shape (n_concepts,).
        """
        reducers = {
            "min": np.min,
            "max": np.max,
            "sum": np.sum,
            "mean": np.mean,
            "median": np.median,
        }
        if abs_before_reduce:
            explanation = np.abs(explanation)
        spatial_axes = tuple(range(1, explanation.ndim - 1))
        if spatial_reducer is not None and spatial_axes:
            explanation = reducers[spatial_reducer](explanation, axis=spatial_axes)
        if aggregation_reducer is not None:
            importances = reducers[aggregation_reducer](explanation, axis=0)
        else:
            importances = explanation
        return importances

    def reduce_to_prevalence(self, explanation: np.ndarray) -> np.ndarray:
        """
        Compute concept prevalence from pre-computed explanations.

        A concept is prevalent when it is frequently the most important one across
        images, i.e. it dominates the most samples (argmax of per-image importance).

        Ref. Fel et al., A Holistic Approach to Unifying Automatic Concept Extraction
        and Concept Importance Estimation (2023).
        https://arxiv.org/pdf/2306.07304

        Parameters
        ----------
        explanation
            Per-concept explanations, shape (N, H, W, n_concepts), as returned by
            :meth:`compute_explanation_per_concept`.

        Returns
        -------
        prevalence
            Fraction of images for which each concept is dominant, shape (n_concepts,).
            Values sum to 1.
        """
        spatial_axes = tuple(range(1, explanation.ndim - 1))
        per_image = (
            np.mean(explanation, axis=spatial_axes) if spatial_axes else explanation
        )  # (N, n_concepts)
        dominant = np.argmax(per_image, axis=-1)  # (N,)
        prevalence = np.zeros(self.number_of_concepts)
        for c in range(self.number_of_concepts):
            prevalence[c] = np.sum(dominant == c) / len(dominant)
        return prevalence

    def reduce_to_reliability(self, explanation: np.ndarray, accuracy: np.ndarray) -> np.ndarray:
        """
        Compute concept reliability from pre-computed explanations and per-image accuracy.

        A concept is reliable when images for which it is the most important concept
        also tend to be correctly predicted. Reliability is the mean accuracy of the
        group of images sharing the same dominant concept.

        Ref. Fel et al., A Holistic Approach to Unifying Automatic Concept Extraction
        and Concept Importance Estimation (2023).
        https://arxiv.org/pdf/2306.07304

        Parameters
        ----------
        explanation
            Per-concept explanations, shape (N, H, W, n_concepts), as returned by
            :meth:`compute_explanation_per_concept`.
        accuracy
            Per-image accuracy scores, shape (N,). For classification: 0.0 or 1.0.
            For object detection: per-image IoU, AP, or any scalar correctness metric
            computed externally by the user.

        Returns
        -------
        reliability
            Mean accuracy per dominant-concept group, shape (n_concepts,).
            Concepts with no dominant image get a reliability of 0.0.
        """
        accuracy = np.asarray(accuracy)
        spatial_axes = tuple(range(1, explanation.ndim - 1))
        per_image = (
            np.mean(explanation, axis=spatial_axes) if spatial_axes else explanation
        )  # (N, n_concepts)
        dominant = np.argmax(per_image, axis=-1)  # (N,)
        reliability = np.zeros(self.number_of_concepts)
        for c in range(self.number_of_concepts):
            mask = dominant == c
            reliability[c] = np.mean(accuracy[mask]) if mask.any() else 0.0
        return reliability


class ConceptDecoder:
    """
    Concept decoder module.

    Converts concept coefficients back to object detection predictions by
    reconstructing activations and passing them through the decoder network.

    Attributes
    ----------
    parent_craft
        HolisticCraft instance used to decode predictions
    latent_data
        Image-specific latent representation to use for decoding
    """

    parent_craft: HolisticCraft
    latent_data: LatentData

    def set_latent_data(self, latent_data: LatentData) -> None:
        """
        Update the latent data for this decoder.

        Parameters
        ----------
        latent_data
            New latent representation to use
        """
        self.latent_data = latent_data

    def _decode(self, coeffs_u):
        """
        Decode concept coefficients to predictions

        Parameters
        ----------
        coeffs_u
            Batched concept coefficients.

        Returns
        -------
        logits
            Predictions as a dense batched tensor. Object detections are zero-padded
            to the largest number of boxes in the batch.
        """
        predictions = self.parent_craft._decode_coefficients(self.latent_data, coeffs_u)
        return self._predictions_to_tensor(predictions)

    def _predictions_to_tensor(self, predictions):
        """Convert framework-specific structured predictions to a dense tensor."""
        raise NotImplementedError
