"""Shared fixtures.

Everything the suite needs is generated on the fly: there is no dataset in the
repository, and TensorFlow is not installed, so no fixture may depend on
either.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crackdet.config import Config
from tests.synthetic import clean_surface, cracked_surface, save_tile, to_image


@pytest.fixture
def cracked_array() -> np.ndarray:
    """A synthetic surface with a dark meandering crack."""
    return cracked_surface(seed=1)


@pytest.fixture
def clean_array() -> np.ndarray:
    """A synthetic surface with no crack, same texture as ``cracked_array``."""
    return clean_surface(seed=1)


@pytest.fixture
def cracked_image(cracked_array: np.ndarray):
    """``cracked_array`` as an RGB PIL image, as an upload would arrive."""
    return to_image(cracked_array)


@pytest.fixture
def clean_image(clean_array: np.ndarray):
    """``clean_array`` as an RGB PIL image."""
    return to_image(clean_array)


@pytest.fixture
def cracked_file(tmp_path: Path, cracked_array: np.ndarray) -> Path:
    """A PNG file holding a synthetic cracked surface."""
    return save_tile(cracked_array, tmp_path / "cracked.png")


@pytest.fixture
def clean_file(tmp_path: Path, clean_array: np.ndarray) -> Path:
    """A PNG file holding a synthetic clean surface."""
    return save_tile(clean_array, tmp_path / "clean.png")


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """A :class:`Config` rooted in ``tmp_path``, so no test touches the repo."""
    return Config().with_root(tmp_path)


@pytest.fixture
def raw_dataset(config: Config) -> Config:
    """Build a small ``CrackDataset/Positive|Negative`` tree and return the config.

    Twenty cracked and twenty clean tiles -- enough for the 70/15/15 split to
    produce non-empty validation and test folders.
    """
    for index in range(20):
        save_tile(
            cracked_surface(seed=index),
            config.positive_dir / f"crack_{index:03d}.jpg",
        )
        save_tile(
            clean_surface(seed=index),
            config.negative_dir / f"clean_{index:03d}.jpg",
        )
    return config


@pytest.fixture
def file_names() -> list[str]:
    """One hundred sorted image file names."""
    return [f"{index:05d}.jpg" for index in range(100)]
