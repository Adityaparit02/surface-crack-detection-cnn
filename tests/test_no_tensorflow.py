"""The whole package must import, and the suite must run, without TensorFlow.

TensorFlow is a ~600 MB dependency. Keeping its imports inside the functions
that need them is what lets the prediction CLI, the Streamlit app and these
tests run on a machine that has never installed it.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

from crackdet.model import (
    TensorFlowUnavailableError,
    load_trained_model,
    preprocess_image,
    sigmoid_output,
    tensorflow_available,
)

TENSORFLOW_INSTALLED = importlib.util.find_spec("tensorflow") is not None

MODULES = [
    "crackdet",
    "crackdet.config",
    "crackdet.labels",
    "crackdet.data_prep",
    "crackdet.baseline",
    "crackdet.model",
    "predict",
]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports(name: str) -> None:
    assert importlib.import_module(name) is not None


@pytest.mark.skipif(TENSORFLOW_INSTALLED, reason="TensorFlow is installed here")
def test_importing_the_package_does_not_pull_in_tensorflow() -> None:
    for name in MODULES:
        importlib.import_module(name)
    assert "tensorflow" not in sys.modules


@pytest.mark.skipif(TENSORFLOW_INSTALLED, reason="TensorFlow is installed here")
def test_the_tensorflow_paths_fail_with_an_install_hint(tmp_path: Path) -> None:
    assert tensorflow_available() is False
    model_file = tmp_path / "model.keras"
    model_file.write_bytes(b"not a model")
    with pytest.raises(TensorFlowUnavailableError) as info:
        load_trained_model(model_file)
    assert "pip install tensorflow" in str(info.value)


def test_a_missing_model_file_raises_before_tensorflow_is_needed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_trained_model(tmp_path / "absent.keras")


def test_preprocessing_needs_no_tensorflow(cracked_image) -> None:
    batch = preprocess_image(cracked_image, image_size=128)
    assert batch.shape == (1, 128, 128, 3)
    assert batch.dtype.name == "float32"
    assert 0.0 <= float(batch.min()) and float(batch.max()) <= 1.0


def test_preprocessing_accepts_a_grayscale_array(clean_array) -> None:
    assert preprocess_image(clean_array).shape == (1, 128, 128, 3)


def test_preprocessing_validates_its_arguments(cracked_image) -> None:
    with pytest.raises(ValueError):
        preprocess_image(cracked_image, image_size=0)
    with pytest.raises(FileNotFoundError):
        preprocess_image(Path("/definitely/not/here.png"))


def test_sigmoid_output_rejects_an_unbatched_array(cracked_image) -> None:
    class Stub:
        def predict(self, batch):
            return [[0.5]]

    with pytest.raises(ValueError, match="batch of shape"):
        sigmoid_output(Stub(), preprocess_image(cracked_image)[0])


def test_sigmoid_output_clips_into_zero_one(cracked_image) -> None:
    class OutOfRange:
        def predict(self, batch):
            return [[1.7]]

    assert sigmoid_output(OutOfRange(), preprocess_image(cracked_image)) == 1.0


def test_sigmoid_output_passes_verbose_only_when_accepted(cracked_image) -> None:
    class Keras:
        def __init__(self) -> None:
            self.verbose_seen: int | None = None

        def predict(self, batch, verbose=1):
            self.verbose_seen = verbose
            return [[0.25]]

    keras_like = Keras()
    assert sigmoid_output(keras_like, preprocess_image(cracked_image)) == pytest.approx(0.25)
    assert keras_like.verbose_seen == 0
