"""``predict.py``: predictor selection, the CNN path (with a stand-in) and the
baseline fallback. No TensorFlow, no dataset, no trained model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import predict as predict_module
from crackdet.config import MODEL_PATH_ENV, Config
from crackdet.labels import CRACK_LABEL, NO_CRACK_LABEL
from crackdet.model import find_model_file
from predict import (
    SOURCE_BASELINE,
    SOURCE_CNN,
    Prediction,
    default_crack_index,
    load_predictor,
    predict_image,
    predict_paths,
    predict_with_baseline,
    predict_with_model,
)


class StubModel:
    """Stands in for a Keras model: returns a fixed sigmoid output.

    This is what lets the CNN decision path be tested with no TensorFlow
    installed -- :func:`crackdet.model.sigmoid_output` only needs ``predict``.
    """

    def __init__(self, output: float = 0.5) -> None:
        self.output = output
        self.calls = 0

    def predict(self, batch: np.ndarray) -> np.ndarray:
        self.calls += 1
        return np.array([[self.output]], dtype=np.float32)


class WrongShapeModel:
    """A model that returns two numbers instead of one sigmoid output."""

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return np.array([[0.2, 0.8]], dtype=np.float32)


# -- which predictor gets used ---------------------------------------------

def test_without_a_model_the_baseline_is_used(config: Config, cracked_file: Path) -> None:
    prediction = predict_image(cracked_file, config=config)
    assert prediction.source == SOURCE_BASELINE
    assert prediction.is_placeholder is True
    assert "NOT the CNN" in prediction.notice


def test_load_predictor_explains_why_there_is_no_model(config: Config) -> None:
    model, path, reason = load_predictor(config=config)
    assert model is None and path is None
    assert "No trained" in reason


def test_load_predictor_can_be_forced_to_the_baseline(config: Config) -> None:
    model, _, reason = load_predictor(config=config, force_baseline=True)
    assert model is None
    assert "explicitly" in reason


def test_a_model_file_that_cannot_be_loaded_falls_back(config: Config) -> None:
    """A stray or corrupt .keras file must not crash the app."""
    broken = config.model_dir / "broken.keras"
    broken.write_bytes(b"this is not a Keras model")
    model, path, reason = load_predictor(config=config)
    assert model is None
    assert path == broken
    assert "broken.keras" in reason


def test_a_missing_explicit_model_path_falls_back(config: Config) -> None:
    model, _, reason = load_predictor(config=config, model_path=config.model_dir / "gone.keras")
    assert model is None
    assert "not found" in reason


def test_force_baseline_wins_over_a_loaded_model(cracked_file: Path, config: Config) -> None:
    prediction = predict_image(
        cracked_file, model=StubModel(0.99), config=config, force_baseline=True
    )
    assert prediction.source == SOURCE_BASELINE


# -- model discovery --------------------------------------------------------

def test_no_model_file_is_reported_as_none(config: Config) -> None:
    assert find_model_file(config) is None


def test_the_newest_model_file_wins(config: Config) -> None:
    import os
    import time

    older = config.model_dir / "older.keras"
    newer = config.model_dir / "newer.keras"
    older.write_bytes(b"a")
    newer.write_bytes(b"b")
    now = time.time()
    os.utime(older, (now - 500, now - 500))
    os.utime(newer, (now, now))
    assert find_model_file(config) == newer


def test_an_h5_model_is_found_too(config: Config) -> None:
    legacy = config.model_dir / "legacy.h5"
    legacy.write_bytes(b"a")
    assert find_model_file(config) == legacy


def test_a_models_subfolder_is_searched(config: Config) -> None:
    folder = config.model_dir / "models"
    folder.mkdir(parents=True)
    saved = folder / "saved.keras"
    saved.write_bytes(b"a")
    assert find_model_file(config) == saved


def test_the_environment_variable_overrides_discovery(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    ignored = config.model_dir / "ignored.keras"
    ignored.write_bytes(b"a")
    chosen = config.model_dir / "chosen.keras"
    chosen.write_bytes(b"b")
    monkeypatch.setenv(MODEL_PATH_ENV, str(chosen))
    assert find_model_file(config) == chosen


def test_an_unset_environment_variable_is_ignored(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(MODEL_PATH_ENV, "   ")
    assert find_model_file(config) is None


# -- the CNN decision path --------------------------------------------------

def test_crack_is_class_zero_for_this_project() -> None:
    assert default_crack_index() == 0


def test_a_sigmoid_near_zero_means_crack(cracked_file: Path, config: Config) -> None:
    """Crack sorts first, so class 0 is Crack and a low output means a crack."""
    prediction = predict_with_model(cracked_file, StubModel(0.02), config=config)
    assert prediction.label == CRACK_LABEL
    assert prediction.crack_probability == pytest.approx(0.98, abs=1e-6)
    assert prediction.source == SOURCE_CNN
    assert prediction.is_placeholder is False


def test_a_sigmoid_near_one_means_no_crack(clean_file: Path, config: Config) -> None:
    prediction = predict_with_model(clean_file, StubModel(0.97), config=config)
    assert prediction.label == NO_CRACK_LABEL
    assert prediction.crack_probability == pytest.approx(0.03, abs=1e-6)


def test_the_crack_index_can_be_overridden(cracked_file: Path, config: Config) -> None:
    """With the raw dataset's folder names, class 1 is the crack class."""
    prediction = predict_with_model(
        cracked_file, StubModel(0.97), config=config, crack_idx=1
    )
    assert prediction.label == CRACK_LABEL


def test_the_model_details_record_the_mapping(cracked_file: Path, config: Config) -> None:
    details = predict_with_model(cracked_file, StubModel(0.4), config=config).details
    assert details["crack_class_index"] == 0
    assert details["class_indices"] == {"Crack": 0, "NoCrack": 1}
    assert details["image_size"] == config.image_size
    assert details["sigmoid_output"] == pytest.approx(0.4)


def test_a_multi_output_model_is_rejected(cracked_file: Path, config: Config) -> None:
    with pytest.raises(ValueError, match="single sigmoid output"):
        predict_with_model(cracked_file, WrongShapeModel(), config=config)


def test_the_model_is_loaded_once_for_many_images(
    cracked_file: Path, clean_file: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = StubModel(0.02)
    monkeypatch.setattr(
        predict_module, "load_predictor", lambda **_: (stub, Path("stub.keras"), "stub")
    )
    predictions, reason = predict_paths([cracked_file, clean_file], config=config)
    assert len(predictions) == 2
    assert stub.calls == 2
    assert reason == "stub"
    assert all(p.source == SOURCE_CNN for p in predictions)


# -- the baseline path through predict.py -----------------------------------

def test_a_cracked_tile_is_called_a_crack(cracked_file: Path, config: Config) -> None:
    prediction = predict_image(cracked_file, config=config)
    assert prediction.label == CRACK_LABEL
    assert prediction.is_crack is True


def test_a_clean_tile_is_called_no_crack(clean_file: Path, config: Config) -> None:
    prediction = predict_image(clean_file, config=config)
    assert prediction.label == NO_CRACK_LABEL
    assert prediction.is_crack is False


def test_a_pil_image_can_be_predicted_directly(cracked_image: Image.Image, config: Config) -> None:
    prediction = predict_image(cracked_image, config=config)
    assert prediction.label == CRACK_LABEL
    assert prediction.image_path is None


def test_the_baseline_details_carry_the_features(cracked_file: Path, config: Config) -> None:
    details = predict_with_baseline(cracked_file).details
    assert {"dark_line_fraction", "edge_density", "dark_tail_depth"} <= set(details)


def test_a_custom_threshold_changes_the_verdict(
    cracked_file: Path, clean_file: Path, config: Config
) -> None:
    # A clean tile sits just above 0.05, so a very low threshold flips it.
    assert predict_image(clean_file, config=config, threshold=0.05).label == CRACK_LABEL
    assert predict_image(clean_file, config=config, threshold=0.50).label == NO_CRACK_LABEL
    # A cracked tile sits above 0.99, so only a near-1 threshold flips it.
    assert predict_image(cracked_file, config=config, threshold=0.999).label == NO_CRACK_LABEL
    assert predict_image(cracked_file, config=config, threshold=0.100).label == CRACK_LABEL


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_an_impossible_threshold_is_rejected(
    cracked_file: Path, config: Config, threshold: float
) -> None:
    with pytest.raises(ValueError):
        predict_image(cracked_file, config=config, threshold=threshold)


def test_a_missing_image_raises(config: Config, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        predict_image(tmp_path / "absent.png", config=config)


# -- the Prediction object --------------------------------------------------

def test_confidence_matches_the_reported_class(cracked_file: Path, config: Config) -> None:
    prediction = predict_image(cracked_file, config=config)
    assert prediction.confidence == pytest.approx(
        max(prediction.crack_probability, 1 - prediction.crack_probability)
    )
    assert 0.5 <= prediction.confidence <= 1.0


def test_a_prediction_is_json_serialisable(cracked_file: Path, config: Config) -> None:
    payload = json.dumps(predict_image(cracked_file, config=config).as_dict())
    assert "crack_probability" in json.loads(payload)


def test_the_summary_flags_a_placeholder(cracked_file: Path, config: Config) -> None:
    summary = predict_image(cracked_file, config=config).summary()
    assert summary.startswith("[PLACEHOLDER]")
    assert "P(crack)" in summary


def test_the_summary_does_not_flag_a_model_result(cracked_file: Path, config: Config) -> None:
    summary = predict_with_model(cracked_file, StubModel(0.02), config=config).summary()
    assert "PLACEHOLDER" not in summary


def test_a_prediction_is_immutable(cracked_file: Path, config: Config) -> None:
    prediction = predict_image(cracked_file, config=config)
    with pytest.raises(Exception):
        prediction.label = "something else"  # type: ignore[misc]
    assert isinstance(prediction, Prediction)
