"""Classical (non-CNN) crack heuristic -- the app's labelled placeholder.

This exists for one reason: so ``predict_app.py`` and ``predict.py`` are usable
*before* anyone has trained a model, and on a machine without TensorFlow. It is
**not** the CNN, nothing was fitted to produce it, and both the CLI and the UI
label every result it returns as a placeholder.

How it works. The image is reduced to a 128x128 grayscale array and a local mean
(box blur) is subtracted, leaving a residual that says how much darker or
lighter each pixel is than its surroundings. A crack shows up there as a thin,
deep, dark structure. Three numbers describe it:

1. **dark-line pixels** -- share of pixels sitting more than
   :data:`DARK_SIGMA` robust standard deviations below their local mean.
2. **edge density** -- share of pixels whose Sobel gradient magnitude is more
   than :data:`EDGE_SIGMA` robust deviations above the typical magnitude.
3. **dark-tail depth** -- how far, in robust deviations, the 1st-percentile
   residual sits below what plain image noise would give.

Each is measured **relative to the image's own noise level** (a median-absolute-
deviation scale), so a dark photo, a bright photo and a grainy photo are judged
the same way; absolute floors keep a near-flat image from being amplified into
nonsense. The three are scaled against fixed reference levels, averaged with
weights and squashed through a logistic.

Those reference levels were set by hand against synthetic cracked and clean
tiles, which is precisely why this is a placeholder: there is no training data
behind it, and a busy image that merely contains dark lines (text, shadows,
joints, wires) will read as a crack. Only numpy and PIL are used, so this module
imports anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageOps

#: Size the heuristic works at. Matches ``IMAGE_SIZE`` in the training script,
#: so the baseline and the CNN see the same amount of detail.
WORK_SIZE = 128

#: Half-width of the local-mean window, in pixels, at :data:`WORK_SIZE`.
BLUR_RADIUS = 6

#: Smallest robust scale accepted, so a near-uniform image is not amplified.
#: 0.004 is about one 8-bit grey level.
SCALE_FLOOR = 0.004

#: A pixel must be this many robust deviations below its local mean...
DARK_SIGMA = 4.0
#: ...and at least this far below it in absolute terms, to count as dark-line.
MIN_DARK_OFFSET = 0.02

#: A pixel's gradient must exceed the typical magnitude by this many robust
#: deviations...
EDGE_SIGMA = 6.0
#: ...and by at least this much in absolute terms, to count as an edge.
MIN_EDGE_STEP = 0.02

#: Percentile of the residual used for the dark tail.
TAIL_PERCENTILE = 1.0
#: Where the 1st percentile of pure Gaussian noise sits, in deviations. The
#: tail feature measures only the excess beyond this.
GAUSSIAN_TAIL = 2.33

#: Reference levels: the feature value that scores 1.0 on its own.
DARK_REFERENCE = 0.008
EDGE_REFERENCE = 0.015
TAIL_REFERENCE = 1.2

#: Feature weights, in the order (dark-line pixels, edge density, tail depth).
FEATURE_WEIGHTS = (0.45, 0.30, 0.25)

#: Logistic steepness and centre used to turn the score into a probability.
LOGISTIC_GAIN = 8.0
LOGISTIC_CENTRE = 0.35

#: Short label for the baseline, shown wherever one of its results appears.
BASELINE_NAME = "Classical baseline (placeholder)"

#: Shown in full next to any baseline result.
BASELINE_NOTICE = (
    "This is NOT the CNN. It is an edge-density and local-darkness heuristic "
    "with hand-set thresholds and no training data, provided so the app is "
    "usable before a model exists. Train the CNN for a real prediction."
)


@dataclass(frozen=True)
class BaselineFeatures:
    """The three features and the score derived from them.

    Attributes:
        dark_line_fraction: Share of pixels well below their local mean.
        edge_density: Share of pixels with an unusually strong gradient.
        dark_tail_depth: Excess depth of the residual's dark tail, in robust
            deviations beyond plain noise.
        score: Weighted, clipped combination of the three, in ``[0, 1]``.
        noise_scale: The robust deviation of the residual, i.e. how grainy the
            image is. Reported for transparency, not used in the score.
    """

    dark_line_fraction: float
    edge_density: float
    dark_tail_depth: float
    score: float
    noise_scale: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Return the features as a plain dict, for display or JSON."""
        return {
            "dark_line_fraction": self.dark_line_fraction,
            "edge_density": self.edge_density,
            "dark_tail_depth": self.dark_tail_depth,
            "score": self.score,
            "noise_scale": self.noise_scale,
        }

    @staticmethod
    def references() -> dict[str, float]:
        """Return the reference level each feature is scored against."""
        return {
            "dark_line_fraction": DARK_REFERENCE,
            "edge_density": EDGE_REFERENCE,
            "dark_tail_depth": TAIL_REFERENCE,
        }


def to_grayscale_array(image: Any, work_size: int = WORK_SIZE) -> np.ndarray:
    """Return ``image`` as a square float32 grayscale array in ``[0, 1]``.

    Accepts anything PIL can open: a path, a file-like object (such as a
    Streamlit upload), a :class:`PIL.Image.Image`, or an existing numpy array.
    EXIF orientation is applied, so a phone photo is not analysed sideways.

    Args:
        image: The image to convert.
        work_size: Side length the image is resized to.

    Returns:
        A ``(work_size, work_size)`` float32 array in ``[0, 1]``.

    Raises:
        ValueError: If ``work_size`` is below 8, or a supplied array is not
            2-D or 3-D.
        FileNotFoundError: If a path is given and no file is there.
    """
    if work_size < 8:
        raise ValueError(f"work_size must be at least 8, got {work_size!r}")

    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.ndim == 3:
            array = array[..., :3].mean(axis=2)
        elif array.ndim != 2:
            raise ValueError(f"array must be 2-D or 3-D, got shape {array.shape}")
        if array.dtype.kind == "f" and float(np.nanmax(array, initial=0.0)) <= 1.0:
            array = array * 255.0
        pil: Image.Image = Image.fromarray(
            np.clip(np.nan_to_num(array), 0, 255).astype(np.uint8), mode="L"
        )
    elif isinstance(image, Image.Image):
        pil = image
    else:
        path = Path(image) if isinstance(image, (str, Path)) else None
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        pil = Image.open(path if path is not None else image)

    pil = ImageOps.exif_transpose(pil) or pil
    pil = pil.convert("L").resize((work_size, work_size), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def robust_scale(values: np.ndarray, floor: float = SCALE_FLOOR) -> float:
    """Return a median-absolute-deviation estimate of spread.

    Used instead of the standard deviation because a crack is itself a big
    outlier: it would inflate an SD and hide itself.

    Args:
        values: Any numeric array.
        floor: Smallest value returned, so a uniform array cannot produce a
            zero (or near-zero) scale that later divisions would blow up.

    Returns:
        ``1.4826 * median(|x - median(x)|)``, never below ``floor``.

    Raises:
        ValueError: If ``floor`` is not positive or ``values`` is empty.
    """
    if floor <= 0:
        raise ValueError(f"floor must be positive, got {floor!r}")
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("robust_scale needs a non-empty array")
    median = float(np.median(flat))
    mad = float(np.median(np.abs(flat - median)))
    return max(1.4826 * mad, float(floor))


def box_blur(array: np.ndarray, radius: int = BLUR_RADIUS) -> np.ndarray:
    """Return a local mean of ``array`` over a ``(2*radius+1)`` square window.

    Implemented with an integral image on reflect-padded input, so it is pure
    numpy (no scipy) and the borders are not darkened.

    Args:
        array: 2-D float array.
        radius: Half-width of the window. ``0`` returns a copy.

    Returns:
        An array of the same shape holding the local means.

    Raises:
        ValueError: If ``array`` is not 2-D or ``radius`` is negative.
    """
    if array.ndim != 2:
        raise ValueError(f"box_blur expects a 2-D array, got shape {array.shape}")
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius!r}")
    if radius == 0:
        return array.astype(np.float64).copy()

    padded = np.pad(array.astype(np.float64), radius, mode="reflect")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)), mode="constant")

    size = 2 * radius + 1
    height, width = array.shape
    total = (
        integral[size : size + height, size : size + width]
        - integral[0:height, size : size + width]
        - integral[size : size + height, 0:width]
        + integral[0:height, 0:width]
    )
    return total / float(size * size)


def gradient_magnitude(array: np.ndarray) -> np.ndarray:
    """Return the Sobel gradient magnitude of a 2-D array.

    Args:
        array: 2-D float array.

    Returns:
        A same-shaped array of non-negative magnitudes, on a scale comparable
        to the input (the kernels are divided by 8).

    Raises:
        ValueError: If ``array`` is not 2-D.
    """
    if array.ndim != 2:
        raise ValueError(f"gradient_magnitude expects 2-D, got shape {array.shape}")
    padded = np.pad(array.astype(np.float64), 1, mode="reflect")
    gx = (
        padded[:-2, 2:] + 2 * padded[1:-1, 2:] + padded[2:, 2:]
        - padded[:-2, :-2] - 2 * padded[1:-1, :-2] - padded[2:, :-2]
    ) / 8.0
    gy = (
        padded[2:, :-2] + 2 * padded[2:, 1:-1] + padded[2:, 2:]
        - padded[:-2, :-2] - 2 * padded[:-2, 1:-1] - padded[:-2, 2:]
    ) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def extract_features(image: Any, work_size: int = WORK_SIZE) -> BaselineFeatures:
    """Compute the three heuristic features and the combined score.

    Args:
        image: Anything :func:`to_grayscale_array` accepts.
        work_size: Side length the image is resized to.

    Returns:
        The features and the combined score.
    """
    gray = to_grayscale_array(image, work_size=work_size)

    radius = max(1, int(round(BLUR_RADIUS * work_size / WORK_SIZE)))
    residual = gray.astype(np.float64) - box_blur(gray, radius=radius)
    noise_scale = robust_scale(residual)

    dark_cut = -max(DARK_SIGMA * noise_scale, MIN_DARK_OFFSET)
    dark_line_fraction = float(np.mean(residual < dark_cut))

    magnitude = gradient_magnitude(gray)
    typical = float(np.median(magnitude))
    edge_cut = typical + max(EDGE_SIGMA * robust_scale(magnitude), MIN_EDGE_STEP)
    edge_density = float(np.mean(magnitude > edge_cut))

    tail = -float(np.percentile(residual, TAIL_PERCENTILE)) / noise_scale
    dark_tail_depth = float(max(0.0, tail - GAUSSIAN_TAIL))

    scaled = (
        min(1.0, dark_line_fraction / DARK_REFERENCE),
        min(1.0, edge_density / EDGE_REFERENCE),
        min(1.0, dark_tail_depth / TAIL_REFERENCE),
    )
    score = float(
        np.clip(sum(w * s for w, s in zip(FEATURE_WEIGHTS, scaled)), 0.0, 1.0)
    )

    return BaselineFeatures(
        dark_line_fraction=dark_line_fraction,
        edge_density=edge_density,
        dark_tail_depth=dark_tail_depth,
        score=score,
        noise_scale=noise_scale,
    )


def score_to_probability(score: float) -> float:
    """Squash a feature score into a pseudo-probability in ``(0, 1)``.

    Args:
        score: The combined feature score, in ``[0, 1]``.

    Returns:
        A value in ``(0, 1)``. It is **not** a calibrated probability -- it
        only ranks images.

    Raises:
        ValueError: If ``score`` is outside ``[0, 1]``.
    """
    value = float(score)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"score must be in [0, 1], got {value!r}")
    return float(1.0 / (1.0 + np.exp(-LOGISTIC_GAIN * (value - LOGISTIC_CENTRE))))


def baseline_crack_probability(image: Any, work_size: int = WORK_SIZE) -> float:
    """Return the baseline's P(crack) for one image.

    Args:
        image: Anything :func:`to_grayscale_array` accepts.
        work_size: Side length the image is resized to.

    Returns:
        A pseudo-probability in ``(0, 1)``.
    """
    return score_to_probability(extract_features(image, work_size=work_size).score)


def feature_bars(
    features: BaselineFeatures | Mapping[str, float],
) -> list[dict[str, Any]]:
    """Return per-feature meter rows for the UI.

    Each row is one ratio against its own reference level, which is what the
    app draws as a meter list.

    Args:
        features: A :class:`BaselineFeatures`, or its ``as_dict()`` output.

    Returns:
        One dict per feature with ``name``, ``value``, ``reference`` and
        ``fill`` (the value as a fraction of its reference, clipped to 1).
    """
    values = (
        features.as_dict() if isinstance(features, BaselineFeatures) else dict(features)
    )
    labels = {
        "dark_line_fraction": "Dark-line pixels",
        "edge_density": "Edge density",
        "dark_tail_depth": "Dark-tail depth",
    }
    references = BaselineFeatures.references()
    rows: list[dict[str, Any]] = []
    for key, label in labels.items():
        value = float(values.get(key, 0.0))
        reference = references[key]
        rows.append(
            {
                "name": label,
                "value": value,
                "reference": reference,
                "fill": min(1.0, value / reference) if reference else 0.0,
            }
        )
    return rows
