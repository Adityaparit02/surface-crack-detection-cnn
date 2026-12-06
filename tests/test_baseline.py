"""The classical placeholder baseline, on synthetic cracked vs clean images.

Every image here is generated in :mod:`tests.synthetic`: no dataset, no
TensorFlow.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from crackdet.baseline import (
    BASELINE_NOTICE,
    LOGISTIC_CENTRE,
    SCALE_FLOOR,
    BaselineFeatures,
    baseline_crack_probability,
    box_blur,
    extract_features,
    feature_bars,
    gradient_magnitude,
    robust_scale,
    score_to_probability,
    to_grayscale_array,
)
from tests.synthetic import clean_surface, cracked_surface, save_tile, to_image


# -- the headline behaviour -------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_a_crack_scores_above_a_half_and_a_clean_surface_below(seed: int) -> None:
    cracked = baseline_crack_probability(to_image(cracked_surface(seed=seed)))
    clean = baseline_crack_probability(to_image(clean_surface(seed=seed)))
    assert cracked > 0.5 > clean


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_gap_between_the_two_is_wide(seed: int) -> None:
    cracked = baseline_crack_probability(to_image(cracked_surface(seed=seed)))
    clean = baseline_crack_probability(to_image(clean_surface(seed=seed)))
    assert cracked - clean > 0.5


def test_a_wider_crack_is_still_detected() -> None:
    assert baseline_crack_probability(to_image(cracked_surface(seed=3, width=3))) > 0.5


@pytest.mark.parametrize(
    "clean_tile",
    [
        clean_surface(seed=7, noise=0.09),          # grainy
        clean_surface(seed=7, noise=0.004),         # almost smooth
        clean_surface(seed=7, base=0.25),           # dark
        clean_surface(seed=7, base=0.92, noise=0.02),  # bright
        np.full((128, 128), 0.5),                   # perfectly flat
        np.tile(np.linspace(0.2, 0.8, 128), (128, 1)),  # smooth gradient
    ],
)
def test_clean_surfaces_stay_below_the_threshold(clean_tile: np.ndarray) -> None:
    assert baseline_crack_probability(to_image(clean_tile)) < 0.5


def test_it_is_deterministic(cracked_image: Image.Image) -> None:
    assert baseline_crack_probability(cracked_image) == baseline_crack_probability(
        cracked_image
    )


def test_probability_stays_inside_the_open_unit_interval(
    cracked_image: Image.Image, clean_image: Image.Image
) -> None:
    for image in (cracked_image, clean_image):
        value = baseline_crack_probability(image)
        assert 0.0 < value < 1.0


# -- input handling ---------------------------------------------------------

def test_path_pil_array_and_file_object_agree(tmp_path: Path) -> None:
    tile = cracked_surface(seed=11)
    path = save_tile(tile, tmp_path / "tile.png")
    buffer = io.BytesIO(path.read_bytes())

    from_path = baseline_crack_probability(path)
    from_string = baseline_crack_probability(str(path))
    from_pil = baseline_crack_probability(to_image(tile))
    from_buffer = baseline_crack_probability(buffer)

    assert from_path == pytest.approx(from_string)
    assert from_path == pytest.approx(from_pil, abs=1e-6)
    assert from_path == pytest.approx(from_buffer)


def test_a_float_array_and_its_image_agree() -> None:
    tile = cracked_surface(seed=12)
    assert baseline_crack_probability(tile) == pytest.approx(
        baseline_crack_probability(to_image(tile)), abs=1e-6
    )


def test_grayscale_and_rgb_are_treated_the_same() -> None:
    tile = cracked_surface(seed=13)
    grayscale = Image.fromarray((tile * 255).astype(np.uint8), mode="L")
    assert baseline_crack_probability(grayscale) == pytest.approx(
        baseline_crack_probability(grayscale.convert("RGB")), abs=1e-6
    )


@pytest.mark.parametrize("size", [64, 128, 300])
def test_a_crack_is_found_whatever_the_source_resolution(size: int) -> None:
    assert baseline_crack_probability(to_image(cracked_surface(size=size, seed=2))) > 0.5


def test_a_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        baseline_crack_probability(tmp_path / "absent.png")


def test_to_grayscale_array_shape_and_range(cracked_image: Image.Image) -> None:
    array = to_grayscale_array(cracked_image, work_size=96)
    assert array.shape == (96, 96)
    assert array.dtype == np.float32
    assert 0.0 <= float(array.min()) and float(array.max()) <= 1.0


def test_a_tiny_work_size_is_rejected(cracked_image: Image.Image) -> None:
    with pytest.raises(ValueError):
        to_grayscale_array(cracked_image, work_size=4)


def test_a_four_dimensional_array_is_rejected() -> None:
    with pytest.raises(ValueError):
        to_grayscale_array(np.zeros((2, 8, 8, 3)))


def test_an_eight_bit_array_is_not_rescaled_twice() -> None:
    eight_bit = (cracked_surface(seed=14) * 255).astype(np.uint8)
    assert baseline_crack_probability(eight_bit) > 0.5


# -- the building blocks ----------------------------------------------------

def test_robust_scale_recovers_a_known_noise_level() -> None:
    noise = np.random.default_rng(0).normal(0.0, 0.1, size=20_000)
    assert robust_scale(noise) == pytest.approx(0.1, rel=0.05)


def test_robust_scale_falls_back_to_its_floor_on_a_constant_array() -> None:
    assert robust_scale(np.full((16, 16), 0.5)) == SCALE_FLOOR


def test_robust_scale_ignores_a_few_huge_outliers() -> None:
    values = np.concatenate([np.full(1000, 0.5), np.full(20, 50.0)])
    assert robust_scale(values) == pytest.approx(SCALE_FLOOR)


def test_robust_scale_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        robust_scale(np.array([]))
    with pytest.raises(ValueError):
        robust_scale(np.ones(4), floor=0.0)


def test_box_blur_keeps_a_constant_image_constant() -> None:
    constant = np.full((32, 32), 0.4)
    assert np.allclose(box_blur(constant, radius=5), 0.4)


def test_box_blur_preserves_shape_and_smooths() -> None:
    noisy = np.random.default_rng(1).normal(0.5, 0.2, size=(64, 64))
    blurred = box_blur(noisy, radius=4)
    assert blurred.shape == noisy.shape
    assert blurred.std() < noisy.std()
    assert blurred.mean() == pytest.approx(noisy.mean(), abs=0.02)


def test_box_blur_with_radius_zero_is_the_identity() -> None:
    array = np.random.default_rng(2).random((8, 8))
    assert np.allclose(box_blur(array, radius=0), array)


def test_box_blur_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        box_blur(np.ones(8), radius=2)
    with pytest.raises(ValueError):
        box_blur(np.ones((8, 8)), radius=-1)


def test_gradient_magnitude_is_zero_on_a_flat_image() -> None:
    assert np.allclose(gradient_magnitude(np.full((16, 16), 0.3)), 0.0)


def test_gradient_magnitude_peaks_at_a_step_edge() -> None:
    step = np.zeros((32, 32))
    step[:, 16:] = 1.0
    magnitude = gradient_magnitude(step)
    # A unit step gives exactly 0.5 with the kernels normalised by 8.
    assert magnitude[:, 15:17].max() == pytest.approx(0.5)
    assert magnitude[:, 0:10].max() == pytest.approx(0.0)


def test_gradient_magnitude_rejects_a_three_dimensional_array() -> None:
    with pytest.raises(ValueError):
        gradient_magnitude(np.zeros((4, 4, 3)))


# -- score plumbing ---------------------------------------------------------

def test_the_logistic_centre_maps_to_a_half() -> None:
    assert score_to_probability(LOGISTIC_CENTRE) == pytest.approx(0.5)


def test_the_logistic_is_increasing() -> None:
    values = [score_to_probability(step / 10) for step in range(11)]
    assert values == sorted(values)
    assert values[0] < 0.5 < values[-1]


@pytest.mark.parametrize("score", [-0.01, 1.01])
def test_an_out_of_range_score_is_rejected(score: float) -> None:
    with pytest.raises(ValueError):
        score_to_probability(score)


def test_features_report_every_number(cracked_image: Image.Image) -> None:
    features = extract_features(cracked_image)
    assert isinstance(features, BaselineFeatures)
    assert set(features.as_dict()) == {
        "dark_line_fraction",
        "edge_density",
        "dark_tail_depth",
        "score",
        "noise_scale",
    }
    assert 0.0 <= features.score <= 1.0
    assert features.noise_scale > 0.0


def test_a_crack_scores_higher_on_every_feature(
    cracked_image: Image.Image, clean_image: Image.Image
) -> None:
    cracked = extract_features(cracked_image)
    clean = extract_features(clean_image)
    assert cracked.dark_line_fraction > clean.dark_line_fraction
    assert cracked.edge_density > clean.edge_density
    assert cracked.dark_tail_depth > clean.dark_tail_depth
    assert cracked.score > clean.score


def test_feature_bars_give_three_clipped_rows(cracked_image: Image.Image) -> None:
    rows = feature_bars(extract_features(cracked_image))
    assert len(rows) == 3
    assert all(0.0 <= row["fill"] <= 1.0 for row in rows)
    assert all(row["reference"] > 0 for row in rows)
    assert [row["name"] for row in rows] == [
        "Dark-line pixels",
        "Edge density",
        "Dark-tail depth",
    ]


def test_feature_bars_accept_a_plain_dict() -> None:
    rows = feature_bars({"dark_line_fraction": 99.0})
    assert rows[0]["fill"] == 1.0
    assert rows[1]["value"] == 0.0


def test_the_notice_says_it_is_not_the_cnn() -> None:
    assert "NOT the CNN" in BASELINE_NOTICE
