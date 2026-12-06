"""The configuration object, and that it still agrees with the training script."""

from __future__ import annotations

from pathlib import Path

import pytest

from crackdet.config import (
    CLASS_FOLDERS,
    DEFAULT_CONFIG,
    IMAGE_EXTENSIONS,
    MODEL_PATH_ENV,
    SPLITS,
    Config,
    model_path_override,
)


def test_the_six_split_folders_are_unique_and_in_script_order(config: Config) -> None:
    folders = config.split_dirs()
    assert len(folders) == 6
    assert len(set(folders)) == 6
    assert [folder.relative_to(config.processed_dataset).as_posix() for folder in folders] == [
        "train/Crack",
        "train/NoCrack",
        "validation/Crack",
        "validation/NoCrack",
        "test/Crack",
        "test/NoCrack",
    ]


def test_positive_maps_to_crack_and_negative_to_nocrack(config: Config) -> None:
    sources = config.source_dirs
    assert sources["Crack"].name == "Positive"
    assert sources["NoCrack"].name == "Negative"


def test_split_and_class_names_are_validated(config: Config) -> None:
    with pytest.raises(ValueError, match="split must be"):
        config.class_dir("dev", "Crack")
    with pytest.raises(ValueError, match="class_name must be"):
        config.class_dir("train", "Positive")


def test_the_ratios_add_up() -> None:
    assert DEFAULT_CONFIG.train_ratio + DEFAULT_CONFIG.validation_ratio + DEFAULT_CONFIG.test_ratio == pytest.approx(1.0)


def test_the_input_shape_is_square_rgb() -> None:
    assert DEFAULT_CONFIG.input_shape == (128, 128, 3)


def test_with_root_moves_every_path(tmp_path: Path) -> None:
    moved = Config().with_root(tmp_path)
    assert moved.original_dataset == tmp_path / "CrackDataset"
    assert moved.processed_dataset == tmp_path / "Processed_CrackDataset"
    assert moved.model_dir == tmp_path
    assert moved.image_size == Config().image_size


def test_the_config_is_immutable() -> None:
    with pytest.raises(Exception):
        DEFAULT_CONFIG.image_size = 64  # type: ignore[misc]


def test_the_constants_are_the_ones_the_project_uses() -> None:
    assert CLASS_FOLDERS == ("Crack", "NoCrack")
    assert SPLITS == ("train", "validation", "test")
    assert ".jpg" in IMAGE_EXTENSIONS and ".webp" in IMAGE_EXTENSIONS


def test_the_model_path_override_reads_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MODEL_PATH_ENV, raising=False)
    assert model_path_override() is None
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "m.keras"))
    assert model_path_override() == tmp_path / "m.keras"
    monkeypatch.setenv(MODEL_PATH_ENV, "")
    assert model_path_override() is None
