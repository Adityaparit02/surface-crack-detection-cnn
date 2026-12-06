"""Synthetic image generators used by the tests.

The test suite must pass with no dataset on disk, so every image it needs is
drawn here with numpy and PIL: a noisy "concrete" texture, and the same texture
with a dark meandering crack drawn across it.

These are deliberately simple. They are enough to show that the classical
baseline separates "has a dark thin line" from "does not", which is all the
baseline claims to do.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

#: Default side length of a generated tile.
TILE_SIZE = 128


def _low_frequency_blotches(size: int, rng: np.random.Generator) -> np.ndarray:
    """Return a smooth large-scale brightness variation in roughly [-1, 1]."""
    coarse = rng.normal(0.0, 1.0, size=(8, 8))
    blotches = np.asarray(
        Image.fromarray(coarse.astype(np.float32), mode="F").resize(
            (size, size), Image.BICUBIC
        ),
        dtype=np.float64,
    )
    peak = float(np.max(np.abs(blotches))) or 1.0
    return blotches / peak


def clean_surface(
    size: int = TILE_SIZE,
    seed: int = 0,
    base: float = 0.62,
    noise: float = 0.035,
) -> np.ndarray:
    """Draw an uncracked concrete-like surface.

    Args:
        size: Side length in pixels.
        seed: Seed for the texture, so a tile is reproducible.
        base: Mean brightness in ``[0, 1]``.
        noise: Standard deviation of the fine grain.

    Returns:
        A ``(size, size)`` float64 array in ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    surface = np.full((size, size), float(base))
    surface += 0.05 * _low_frequency_blotches(size, rng)
    surface += rng.normal(0.0, float(noise), size=(size, size))
    return np.clip(surface, 0.0, 1.0)


def cracked_surface(
    size: int = TILE_SIZE,
    seed: int = 0,
    base: float = 0.62,
    noise: float = 0.035,
    depth: float = 0.34,
    width: int = 1,
) -> np.ndarray:
    """Draw the same surface with a dark meandering crack across it.

    The crack is a vertical random walk, so it is thin, continuous and darker
    than everything around it -- the structure the baseline looks for.

    Args:
        size: Side length in pixels.
        seed: Seed for the texture and the walk.
        base: Mean brightness in ``[0, 1]``.
        noise: Standard deviation of the fine grain.
        depth: How much darker the crack is than the surface.
        width: Half-width of the crack in pixels (``1`` gives a 3px line).

    Returns:
        A ``(size, size)`` float64 array in ``[0, 1]``.
    """
    surface = clean_surface(size=size, seed=seed, base=base, noise=noise)
    rng = np.random.default_rng(seed + 991)

    column = size // 2
    for row in range(size):
        column = int(np.clip(column + rng.integers(-1, 2), width, size - width - 1))
        for offset in range(-width, width + 1):
            # The centre of the crack is darkest; the shoulders are lighter.
            falloff = 1.0 - 0.45 * (abs(offset) / max(1, width))
            surface[row, column + offset] -= depth * falloff

    return np.clip(surface, 0.0, 1.0)


def to_image(array: np.ndarray) -> Image.Image:
    """Convert a float array in ``[0, 1]`` to an RGB :class:`PIL.Image.Image`.

    Args:
        array: 2-D float array in ``[0, 1]``.

    Returns:
        An RGB image, because that is what the app receives from an upload.
    """
    eight_bit = np.clip(np.asarray(array) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(eight_bit, mode="L").convert("RGB")


def save_tile(array: np.ndarray, path: Path) -> Path:
    """Write a float array to ``path`` as an image file.

    Args:
        array: 2-D float array in ``[0, 1]``.
        path: Destination path; its suffix decides the format.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_image(array).save(path)
    return path
