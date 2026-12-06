"""Finding, loading and feeding a trained model -- without importing TensorFlow.

Every TensorFlow symbol in this module is imported **inside** a function.
Importing :mod:`crackdet.model` on a machine with no TensorFlow succeeds;
calling :func:`load_trained_model` there raises
:class:`TensorFlowUnavailableError` with an install hint. That is what lets the
prediction CLI, the Streamlit app and the whole test suite run without the
600 MB dependency.

The CNN architecture itself is not duplicated here -- it lives in
``crack_detection_cnn.py``, which remains the training entry point. This module
only deals with a model that already exists on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageOps

from .config import DEFAULT_CONFIG, Config, model_path_override

if TYPE_CHECKING:  # pragma: no cover - type checking only, never executed
    from tensorflow import keras

#: Suffixes a saved Keras model can have, in preference order.
MODEL_SUFFIXES: tuple[str, ...] = (".keras", ".h5")

#: Subfolders searched for a model, relative to ``config.model_dir``.
MODEL_SEARCH_SUBDIRS: tuple[str, ...] = (".", "models")


class TensorFlowUnavailableError(ImportError):
    """Raised when a TensorFlow-backed code path is called without TensorFlow."""


def require_tensorflow() -> Any:
    """Import and return the ``tensorflow`` module.

    Returns:
        The imported ``tensorflow`` module.

    Raises:
        TensorFlowUnavailableError: If TensorFlow is not installed.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TensorFlowUnavailableError(
            "TensorFlow is required to run the trained CNN, but it is not "
            "installed.\n"
            "Install it with:  pip install tensorflow\n"
            "Without it, predictions fall back to the classical placeholder "
            "baseline."
        ) from exc
    return tf


def tensorflow_available() -> bool:
    """Return ``True`` if TensorFlow can be imported.

    Used by the CLI and the app to decide between the CNN and the baseline.
    Note that this does import TensorFlow when it is present, which is slow --
    call it once and remember the answer.
    """
    try:
        require_tensorflow()
    except TensorFlowUnavailableError:
        return False
    return True


def find_model_file(config: Config = DEFAULT_CONFIG) -> Path | None:
    """Return the trained model file to use, or ``None`` if there is not one.

    Resolution order:

    1. The ``CRACK_MODEL_PATH`` environment variable, if it points at a file.
    2. The most recently modified ``.keras`` or ``.h5`` file in
       ``config.model_dir`` or its ``models/`` subfolder.

    Discovery is by suffix rather than by file name on purpose: the training
    script writes both a checkpoint and a final model, and either is usable.

    Args:
        config: Run configuration (supplies ``model_dir``).

    Returns:
        The chosen path, or ``None`` when no model file exists.
    """
    override = model_path_override()
    if override is not None and override.is_file():
        return override

    candidates: list[Path] = []
    for subdir in MODEL_SEARCH_SUBDIRS:
        folder = (config.model_dir / subdir).resolve()
        if not folder.is_dir():
            continue
        for suffix in MODEL_SUFFIXES:
            candidates.extend(p for p in folder.glob(f"*{suffix}") if p.is_file())

    if not candidates:
        return None
    # Newest first; file name breaks ties so the result is deterministic.
    candidates.sort(key=lambda p: (-p.stat().st_mtime, p.name))
    return candidates[0]


def load_trained_model(model_path: Path | str) -> "keras.Model":
    """Load a saved Keras model from disk.

    Args:
        model_path: Path to a ``.keras`` or ``.h5`` file.

    Returns:
        The loaded Keras model.

    Raises:
        FileNotFoundError: If no file exists at ``model_path``.
        TensorFlowUnavailableError: If TensorFlow is not installed.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python crack_detection_cnn.py` "
            "first, or point CRACK_MODEL_PATH at a .keras file."
        )
    require_tensorflow()
    from tensorflow.keras.models import load_model

    return load_model(str(path))


def preprocess_image(image: Any, image_size: int = 128) -> np.ndarray:
    """Turn an image into the ``(1, size, size, 3)`` batch the CNN expects.

    Deliberately written with PIL rather than
    ``tensorflow.keras.preprocessing.image``, so the same preprocessing runs
    with or without TensorFlow installed. It reproduces what the training
    script does: resize to ``image_size`` with nearest-neighbour interpolation
    (Keras' default, both in ``flow_from_directory`` and in ``load_img``),
    convert to RGB, and divide by 255.

    Args:
        image: A path, a file-like object, a PIL image, or a numpy array.
        image_size: Side length the model was trained at.

    Returns:
        A float32 array of shape ``(1, image_size, image_size, 3)`` in
        ``[0, 1]``.

    Raises:
        ValueError: If ``image_size`` is not positive, or an array input has
            an unusable shape.
        FileNotFoundError: If a path is given and no file is there.
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size!r}")

    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
            raise ValueError(f"unusable image array shape {array.shape}")
        if array.dtype.kind == "f" and float(np.nanmax(array, initial=0.0)) <= 1.0:
            array = array * 255.0
        pil: Image.Image = Image.fromarray(
            np.clip(np.nan_to_num(array), 0, 255).astype(np.uint8)[..., :3], mode="RGB"
        )
    elif isinstance(image, Image.Image):
        pil = image
    else:
        path = Path(image) if isinstance(image, (str, Path)) else None
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        pil = Image.open(path if path is not None else image)

    pil = ImageOps.exif_transpose(pil) or pil
    pil = pil.convert("RGB").resize((image_size, image_size), Image.NEAREST)
    batch = np.asarray(pil, dtype=np.float32) / 255.0
    return np.expand_dims(batch, axis=0)


def sigmoid_output(model: Any, batch: np.ndarray) -> float:
    """Run ``model`` on one preprocessed batch and return the scalar output.

    Works with a real Keras model and with any stand-in that exposes
    ``predict``, which is how the tests exercise the CNN path without
    TensorFlow.

    Args:
        model: Anything with a ``predict(batch)`` method.
        batch: A ``(1, size, size, 3)`` array from :func:`preprocess_image`.

    Returns:
        The single sigmoid output, clipped into ``[0, 1]``.

    Raises:
        ValueError: If the model returns something that is not one number, or
            ``batch`` does not have a leading batch dimension of 1.
    """
    array = np.asarray(batch)
    if array.ndim != 4 or array.shape[0] != 1:
        raise ValueError(
            f"expected a batch of shape (1, H, W, C), got {array.shape}"
        )
    raw = np.asarray(model.predict(array, verbose=0) if _accepts_verbose(model) else model.predict(array))
    flat = raw.reshape(-1)
    if flat.size != 1:
        raise ValueError(
            f"expected a single sigmoid output, got {flat.size} values; the "
            "model does not look like the binary crack classifier"
        )
    return float(np.clip(flat[0], 0.0, 1.0))


def _accepts_verbose(model: Any) -> bool:
    """Return ``True`` if ``model.predict`` takes a ``verbose`` keyword.

    Keras does; the plain test doubles do not.
    """
    import inspect

    try:
        signature = inspect.signature(model.predict)
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return False
    parameters = signature.parameters
    if "verbose" in parameters:
        return True
    return any(p.kind is p.VAR_KEYWORD for p in parameters.values())
