"""The train / validation / test split: ratios, determinism and no leakage."""

from __future__ import annotations

from pathlib import Path

import pytest

from crackdet.config import CLASS_FOLDERS, SPLITS, Config
from crackdet.data_prep import (
    DatasetNotFoundError,
    count_split,
    create_split_dirs,
    prepare_dataset,
    split_class,
    split_file_names,
)


def test_default_ratios_are_70_15_15(file_names: list[str]) -> None:
    parts = split_file_names(file_names)
    assert {name: len(values) for name, values in parts.items()} == {
        "train": 70,
        "validation": 15,
        "test": 15,
    }


def test_ratios_hold_on_a_realistic_dataset_size() -> None:
    parts = split_file_names([f"{i}.jpg" for i in range(20_000)])
    assert [len(parts[name]) for name in SPLITS] == [14_000, 3_000, 3_000]


def test_every_file_lands_in_exactly_one_split(file_names: list[str]) -> None:
    parts = split_file_names(file_names)
    combined = parts["train"] + parts["validation"] + parts["test"]
    assert sorted(combined) == sorted(file_names)
    assert len(combined) == len(set(combined))


def test_splits_do_not_overlap(file_names: list[str]) -> None:
    parts = split_file_names(file_names)
    train, validation, test = (set(parts[name]) for name in SPLITS)
    assert not train & validation
    assert not train & test
    assert not validation & test


def test_rounding_leftovers_go_to_test() -> None:
    # 7 files: int(7*0.7)=4 train, int(7*0.15)=1 validation, 2 left for test.
    parts = split_file_names([f"{i}.jpg" for i in range(7)])
    assert [len(parts[name]) for name in SPLITS] == [4, 1, 2]
    assert sum(len(parts[name]) for name in SPLITS) == 7


def test_same_seed_gives_the_same_split(file_names: list[str]) -> None:
    assert split_file_names(file_names, random_seed=42) == split_file_names(
        file_names, random_seed=42
    )


def test_different_seeds_give_different_splits(file_names: list[str]) -> None:
    assert split_file_names(file_names, random_seed=42) != split_file_names(
        file_names, random_seed=7
    )


def test_seed_alone_is_not_enough_input_order_matters(file_names: list[str]) -> None:
    """Why ``list_image_files`` sorts.

    ``os.listdir`` order is filesystem-dependent. With the same seed but a
    differently-ordered input list the split changes, so seeding the shuffle
    only reproduces a split once the input order is fixed.
    """
    shuffled_input = list(reversed(file_names))
    assert split_file_names(shuffled_input, random_seed=42) != split_file_names(
        file_names, random_seed=42
    )
    # Sorting first makes the two agree again, whatever order they arrived in.
    assert split_file_names(sorted(shuffled_input), random_seed=42) == split_file_names(
        sorted(file_names), random_seed=42
    )


def test_input_list_is_not_mutated(file_names: list[str]) -> None:
    original = list(file_names)
    split_file_names(file_names)
    assert file_names == original


def test_seedless_split_still_partitions(file_names: list[str]) -> None:
    parts = split_file_names(file_names, random_seed=None)
    combined = parts["train"] + parts["validation"] + parts["test"]
    assert sorted(combined) == sorted(file_names)


def test_empty_input_gives_empty_splits() -> None:
    parts = split_file_names([])
    assert all(parts[name] == [] for name in SPLITS)


def test_tiny_input_keeps_a_test_file() -> None:
    parts = split_file_names(["a.jpg", "b.jpg", "c.jpg"])
    assert len(parts["train"]) == 2
    assert len(parts["validation"]) == 0
    assert len(parts["test"]) == 1


def test_all_to_train_ratio(file_names: list[str]) -> None:
    parts = split_file_names(file_names, train_ratio=1.0, validation_ratio=0.0)
    assert len(parts["train"]) == 100
    assert parts["validation"] == [] and parts["test"] == []


@pytest.mark.parametrize(
    ("train_ratio", "validation_ratio"),
    [(-0.1, 0.15), (0.7, -0.15), (0.9, 0.2), (1.5, 0.0)],
)
def test_bad_ratios_are_rejected(train_ratio: float, validation_ratio: float) -> None:
    with pytest.raises(ValueError):
        split_file_names(["a.jpg"], train_ratio=train_ratio, validation_ratio=validation_ratio)


def test_config_test_ratio_is_the_remainder() -> None:
    assert Config().test_ratio == pytest.approx(0.15)


def test_prepare_dataset_fills_every_folder(raw_dataset: Config) -> None:
    counts = prepare_dataset(raw_dataset)
    assert [count.class_name for count in counts] == list(CLASS_FOLDERS)
    for count in counts:
        assert count.total == 20
        assert count.as_dict() == {"train": 14, "validation": 3, "test": 3}
    assert count_split(raw_dataset) == {
        "train/Crack": 14,
        "train/NoCrack": 14,
        "validation/Crack": 3,
        "validation/NoCrack": 3,
        "test/Crack": 3,
        "test/NoCrack": 3,
    }


def test_prepare_dataset_leaves_the_original_untouched(raw_dataset: Config) -> None:
    before = sorted(p.name for p in raw_dataset.positive_dir.iterdir())
    prepare_dataset(raw_dataset)
    assert sorted(p.name for p in raw_dataset.positive_dir.iterdir()) == before


def test_a_file_is_never_in_two_splits(raw_dataset: Config) -> None:
    prepare_dataset(raw_dataset)
    for class_name in CLASS_FOLDERS:
        members = [
            {p.name for p in raw_dataset.class_dir(split, class_name).iterdir()}
            for split in SPLITS
        ]
        assert not members[0] & members[1]
        assert not members[0] & members[2]
        assert not members[1] & members[2]


def test_rerunning_the_split_is_reproducible(raw_dataset: Config) -> None:
    prepare_dataset(raw_dataset)
    first = {
        f"{split}/{class_name}": sorted(
            p.name for p in raw_dataset.class_dir(split, class_name).iterdir()
        )
        for split in SPLITS
        for class_name in CLASS_FOLDERS
    }
    prepare_dataset(raw_dataset)
    second = {
        f"{split}/{class_name}": sorted(
            p.name for p in raw_dataset.class_dir(split, class_name).iterdir()
        )
        for split in SPLITS
        for class_name in CLASS_FOLDERS
    }
    assert first == second


def test_create_split_dirs_clears_a_stale_split(raw_dataset: Config) -> None:
    stale = raw_dataset.class_dir("train", "Crack")
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "left_over.jpg").write_bytes(b"not an image")
    create_split_dirs(raw_dataset, clean=True)
    assert list(stale.iterdir()) == []


def test_create_split_dirs_makes_six_folders(config: Config) -> None:
    folders = create_split_dirs(config)
    assert len(folders) == 6
    assert all(folder.is_dir() for folder in folders)


def test_missing_dataset_is_reported_clearly(config: Config) -> None:
    with pytest.raises(DatasetNotFoundError) as info:
        prepare_dataset(config)
    assert "Positive" in str(info.value)


def test_split_class_rejects_a_folder_without_images(config: Config, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.txt").write_text("no images here")
    create_split_dirs(config)
    with pytest.raises(DatasetNotFoundError):
        split_class(empty, "Crack", config=config)


def test_count_split_reports_zero_before_preparation(config: Config) -> None:
    assert set(count_split(config).values()) == {0}
