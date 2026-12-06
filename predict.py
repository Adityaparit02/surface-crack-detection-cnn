#!/usr/bin/env python3
"""Predict Crack / No Crack for a single image -- importable module and CLI.

    python predict.py sample.jpg
    python predict.py a.jpg b.png --json
    python predict.py sample.jpg --model Best_Model.keras
    python predict.py sample.jpg --baseline        # force the placeholder

``crack_detection_cnn.py`` trains the CNN and can predict one image at the end
of a training run, but only while the script is still in memory. This module is
the other half: it loads a saved model and predicts, any time.

Two predictors, chosen automatically:

* **CNN** -- used when TensorFlow is installed *and* a ``.keras`` / ``.h5``
  file is found (newest wins; ``CRACK_MODEL_PATH`` overrides).
* **Classical baseline** -- a labelled placeholder used when either is
  missing, so the tool works before the first training run. It is a heuristic,
  not a trained model, and every result it returns is marked
  ``is_placeholder=True``.

Importing this module never imports TensorFlow.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from crackdet import baseline as baseline_module
from crackdet.config import DEFAULT_CONFIG, CLASS_FOLDERS, Config
from crackdet.labels import (
    CRACK_LABEL,
    NO_CRACK_LABEL,
    class_indices,
    confidence as confidence_of,
    crack_index,
    crack_probability,
    decide,
)
from crackdet.model import (
    TensorFlowUnavailableError,
    find_model_file,
    load_trained_model,
    preprocess_image,
    sigmoid_output,
)

#: Identifies which predictor produced a result.
SOURCE_CNN = "cnn"
SOURCE_BASELINE = "baseline"


@dataclass(frozen=True)
class Prediction:
    """One image's verdict.

    Attributes:
        label: ``"Crack Detected"`` or ``"No Crack"``.
        crack_probability: P(crack) in ``[0, 1]``.
        confidence: Probability of the class actually reported, in
            ``[0.5, 1.0]``.
        source: :data:`SOURCE_CNN` or :data:`SOURCE_BASELINE`.
        is_placeholder: ``True`` when the result came from the classical
            baseline and must not be read as a CNN prediction.
        threshold: Decision threshold used.
        model_path: Path of the model file used, or ``None`` for the baseline.
        image_path: Path of the image, when one was supplied.
        notice: Human-readable warning for a placeholder result.
        details: Extra per-source numbers (the baseline's features, or the
            model's raw sigmoid output and class mapping).
    """

    label: str
    crack_probability: float
    confidence: float
    source: str
    is_placeholder: bool
    threshold: float
    model_path: str | None = None
    image_path: str | None = None
    notice: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_crack(self) -> bool:
        """Whether the verdict is a crack."""
        return self.label == CRACK_LABEL

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict of the whole prediction."""
        return asdict(self)

    def summary(self) -> str:
        """Return a one-line human summary."""
        prefix = "[PLACEHOLDER] " if self.is_placeholder else ""
        return (
            f"{prefix}{self.label} "
            f"({self.confidence * 100:.1f}% confident, "
            f"P(crack)={self.crack_probability:.3f}, source={self.source})"
        )


def default_crack_index() -> int:
    """Return the class index that means "crack" for this project's folders.

    Derived from the folder names, not from a live generator, so training and
    prediction cannot disagree. With ``Crack`` and ``NoCrack`` the answer is
    ``0``, because Keras sorts the folder names alphabetically.
    """
    return crack_index(class_indices(CLASS_FOLDERS))


def predict_with_baseline(
    image: Any,
    threshold: float = 0.5,
    image_path: str | None = None,
) -> Prediction:
    """Predict with the classical placeholder baseline.

    Args:
        image: A path, file-like object, PIL image or numpy array.
        threshold: P(crack) above which a crack is declared.
        image_path: Recorded in the result, for display.

    Returns:
        A :class:`Prediction` with ``is_placeholder=True``.
    """
    features = baseline_module.extract_features(image)
    probability = baseline_module.score_to_probability(features.score)
    return Prediction(
        label=decide(probability, threshold),
        crack_probability=probability,
        confidence=confidence_of(probability),
        source=SOURCE_BASELINE,
        is_placeholder=True,
        threshold=threshold,
        model_path=None,
        image_path=image_path,
        notice=baseline_module.BASELINE_NOTICE,
        details=features.as_dict(),
    )


def predict_with_model(
    image: Any,
    model: Any,
    config: Config = DEFAULT_CONFIG,
    threshold: float = 0.5,
    model_path: str | None = None,
    image_path: str | None = None,
    crack_idx: int | None = None,
) -> Prediction:
    """Predict with a loaded Keras model.

    The sigmoid head outputs P(class == 1), and "Crack" is class 0 for this
    project's folder names, so the output is inverted before it is compared
    with the threshold -- the same correction the training script makes in its
    ``if crack_index == 1`` branch.

    Args:
        image: A path, file-like object, PIL image or numpy array.
        model: Anything with a ``predict(batch)`` method.
        config: Run configuration (supplies the image size).
        threshold: P(crack) above which a crack is declared.
        model_path: Recorded in the result, for display.
        image_path: Recorded in the result, for display.
        crack_idx: Override the class index that means "crack". Defaults to
            :func:`default_crack_index`.

    Returns:
        A :class:`Prediction` with ``is_placeholder=False``.
    """
    index = default_crack_index() if crack_idx is None else int(crack_idx)
    batch = preprocess_image(image, image_size=config.image_size)
    raw = sigmoid_output(model, batch)
    probability = crack_probability(raw, index)
    return Prediction(
        label=decide(probability, threshold),
        crack_probability=probability,
        confidence=confidence_of(probability),
        source=SOURCE_CNN,
        is_placeholder=False,
        threshold=threshold,
        model_path=model_path,
        image_path=image_path,
        notice="",
        details={
            "sigmoid_output": raw,
            "crack_class_index": index,
            "class_indices": class_indices(CLASS_FOLDERS),
            "image_size": config.image_size,
        },
    )


def load_predictor(
    config: Config = DEFAULT_CONFIG,
    model_path: Path | str | None = None,
    force_baseline: bool = False,
) -> tuple[Any | None, Path | None, str]:
    """Decide which predictor to use, loading the model if there is one.

    Args:
        config: Run configuration (supplies ``model_dir``).
        model_path: Use this model file instead of searching.
        force_baseline: Skip the model entirely.

    Returns:
        ``(model, path, reason)``. ``model`` is ``None`` when the baseline will
        be used, and ``reason`` always explains the choice in one sentence.
    """
    if force_baseline:
        return None, None, "Baseline requested explicitly."

    chosen = Path(model_path) if model_path is not None else find_model_file(config)
    if chosen is None:
        return (
            None,
            None,
            "No trained .keras or .h5 model found, so the classical "
            "placeholder baseline is being used.",
        )
    if not chosen.is_file():
        return None, None, f"Model file not found: {chosen}. Using the baseline."

    try:
        model = load_trained_model(chosen)
    except TensorFlowUnavailableError as exc:
        return None, chosen, f"{chosen.name} found, but {exc.args[0].splitlines()[0]}"
    except Exception as exc:  # noqa: BLE001 - a corrupt file must not crash the app
        return None, chosen, f"Could not load {chosen.name}: {exc}. Using the baseline."

    return model, chosen, f"Using the trained CNN from {chosen.name}."


def predict_image(
    image: Any,
    model: Any | None = None,
    config: Config = DEFAULT_CONFIG,
    threshold: float | None = None,
    model_path: Path | str | None = None,
    force_baseline: bool = False,
) -> Prediction:
    """Predict one image, using the CNN when possible and the baseline if not.

    This is the single entry point the Streamlit app and the CLI both call.

    Args:
        image: A path, file-like object, PIL image or numpy array.
        model: An already-loaded model. Pass one to avoid reloading it per
            image; when ``None``, :func:`load_predictor` decides.
        config: Run configuration.
        threshold: P(crack) above which a crack is declared. Defaults to
            ``config.decision_threshold``.
        model_path: Use this model file instead of searching.
        force_baseline: Skip the model entirely.

    Returns:
        The prediction. ``Prediction.is_placeholder`` says whether it came
        from the CNN or from the placeholder baseline.

    Raises:
        ValueError: If ``threshold`` is outside ``[0, 1]``.
        FileNotFoundError: If ``image`` is a path and no file is there.
    """
    cut = config.decision_threshold if threshold is None else float(threshold)
    if not 0.0 <= cut <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {cut!r}")

    image_path = str(image) if isinstance(image, (str, Path)) else None
    resolved_model = model
    resolved_path = Path(model_path) if model_path is not None else None

    if resolved_model is None and not force_baseline:
        resolved_model, resolved_path, _ = load_predictor(
            config=config, model_path=model_path, force_baseline=False
        )

    if resolved_model is None or force_baseline:
        return predict_with_baseline(image, threshold=cut, image_path=image_path)

    return predict_with_model(
        image,
        resolved_model,
        config=config,
        threshold=cut,
        model_path=str(resolved_path) if resolved_path else None,
        image_path=image_path,
    )


def predict_paths(
    paths: Iterable[Path | str],
    config: Config = DEFAULT_CONFIG,
    threshold: float | None = None,
    model_path: Path | str | None = None,
    force_baseline: bool = False,
) -> tuple[list[Prediction], str]:
    """Predict several images, loading any model only once.

    Args:
        paths: Image paths.
        config: Run configuration.
        threshold: P(crack) above which a crack is declared.
        model_path: Use this model file instead of searching.
        force_baseline: Skip the model entirely.

    Returns:
        ``(predictions, reason)`` where ``reason`` explains which predictor was
        used.

    Raises:
        FileNotFoundError: If any path does not exist.
    """
    model, resolved_path, reason = load_predictor(
        config=config, model_path=model_path, force_baseline=force_baseline
    )
    predictions = [
        predict_image(
            path,
            model=model,
            config=config,
            threshold=threshold,
            model_path=resolved_path if model is not None else None,
            force_baseline=model is None,
        )
        for path in paths
    ]
    return predictions, reason


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="predict.py",
        description=(
            "Classify surface images as Crack or No Crack. Uses the trained "
            "CNN when a .keras/.h5 model and TensorFlow are both available, "
            "and a clearly-labelled classical placeholder otherwise."
        ),
    )
    parser.add_argument("images", nargs="+", help="image file(s) to classify")
    parser.add_argument(
        "--model",
        default=None,
        help="path to a .keras/.h5 model (default: newest one found nearby)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="force the classical placeholder, even if a model is available",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIG.decision_threshold,
        help="P(crack) above which a crack is declared (default: 0.5)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print results as JSON"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="print only the verdict line(s)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``1`` if an image is missing, ``2`` on bad arguments.
    """
    args = build_parser().parse_args(argv)

    if not 0.0 <= args.threshold <= 1.0:
        print(f"ERROR: --threshold must be in [0, 1], got {args.threshold}")
        return 2

    missing = [path for path in args.images if not Path(path).is_file()]
    if missing:
        for path in missing:
            print(f"ERROR: Image not found: {path}")
        return 1

    predictions, reason = predict_paths(
        args.images,
        threshold=args.threshold,
        model_path=args.model,
        force_baseline=args.baseline,
    )

    if args.json:
        print(json.dumps(
            {"reason": reason, "predictions": [p.as_dict() for p in predictions]},
            indent=2,
        ))
        return 0

    if not args.quiet:
        print("=" * 70)
        print("Surface Crack Detection - single image prediction")
        print("=" * 70)
        print(reason)
        if predictions and predictions[0].is_placeholder:
            print()
            print("WARNING: " + predictions[0].notice)
        print("-" * 70)

    for prediction in predictions:
        if args.quiet:
            print(f"{prediction.image_path}: {prediction.label}")
            continue
        print(f"Image            : {prediction.image_path}")
        print(f"Predictor        : {prediction.source}"
              f"{' (placeholder)' if prediction.is_placeholder else ''}")
        print(f"P(crack)         : {prediction.crack_probability:.4f}")
        print(f"Confidence       : {prediction.confidence * 100:.1f}%")
        print(f"Final Result     : {prediction.label}")
        if prediction.details:
            print("Details          : " + ", ".join(
                f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
                for key, value in prediction.details.items()
            ))
        print("-" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
