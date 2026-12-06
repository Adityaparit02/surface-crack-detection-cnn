"""The training script is still intact, and the package has not drifted from it.

``crack_detection_cnn.py`` imports TensorFlow at module level and trains on
import, so it cannot be imported here. Instead it is compiled and read as a
syntax tree: that catches a broken edit, and pins the constants the new package
copied so the two cannot silently disagree.
"""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path

import pytest

from crackdet.config import CLASS_FOLDERS, DEFAULT_CONFIG, SPLITS

SCRIPT = Path(__file__).resolve().parent.parent / "crack_detection_cnn.py"


@pytest.fixture(scope="module")
def tree() -> ast.Module:
    """The script's parsed syntax tree."""
    return ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))


@pytest.fixture(scope="module")
def constants(tree: ast.Module) -> dict[str, object]:
    """Module-level literal assignments in the script."""
    found: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    continue
    return found


def test_the_script_is_still_there() -> None:
    assert SCRIPT.is_file()


def test_the_script_still_compiles(tmp_path: Path) -> None:
    py_compile.compile(str(SCRIPT), cfile=str(tmp_path / "out.pyc"), doraise=True)


def test_the_entry_point_still_trains_and_evaluates(tree: ast.Module) -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for expected in ("model.fit(", "model.evaluate(", "model.save(", "confusion_matrix("):
        assert expected in source


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("IMAGE_SIZE", 128),
        ("BATCH_SIZE", 32),
        ("EPOCHS", 15),
        ("RANDOM_SEED", 42),
        ("ORIGINAL_DATASET", "CrackDataset"),
        ("PROCESSED_DATASET", "Processed_CrackDataset"),
    ],
)
def test_the_script_constants_match_the_package(
    constants: dict[str, object], name: str, expected: object
) -> None:
    assert constants[name] == expected


def test_the_package_copied_those_constants() -> None:
    assert DEFAULT_CONFIG.image_size == 128
    assert DEFAULT_CONFIG.batch_size == 32
    assert DEFAULT_CONFIG.epochs == 15
    assert DEFAULT_CONFIG.random_seed == 42
    assert DEFAULT_CONFIG.original_dataset.name == "CrackDataset"
    assert DEFAULT_CONFIG.processed_dataset.name == "Processed_CrackDataset"


def test_the_script_builds_the_same_six_folders(constants: dict[str, object]) -> None:
    expected = [f"{split}/{class_name}" for split in SPLITS for class_name in CLASS_FOLDERS]
    assert constants["folders"] == expected


def test_the_script_still_uses_a_70_15_split() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "0.70" in source and "0.15" in source


def test_the_script_reads_the_class_mapping_rather_than_hard_coding_it() -> None:
    """The note's warning: the verdict must come from ``class_indices``."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'train_data.class_indices["Crack"]' in source
    assert "if crack_index == 1:" in source


def test_the_image_listing_is_sorted_so_the_seed_means_something() -> None:
    """Guards the one-line fix: without sorting, ``os.listdir`` order (and so
    the split) varies between machines even with the seed fixed."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert "return sorted(" in source
