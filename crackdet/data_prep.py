"""Dataset discovery, validation and the train/validation/test split.

This mirrors Steps 2-5 of ``crack_detection_cnn.py``: locate ``Positive/`` and
``Negative/``, build the ``Processed_CrackDataset/<split>/<class>`` tree, filter
to image files, shuffle, and copy a 70 / 15 / 15 split.

Two things are tightened up relative to the script, both so that the seed
actually buys reproducibility:

* :func:`list_image_files` returns a **sorted** list. ``os.listdir`` order is
  filesystem-dependent, so seeding ``random.shuffle`` only reproduces a split
  on the same machine unless the input order is fixed first.
* :func:`resolve_within` refuses a file name that would write outside the
  destination folder.

No TensorFlow import anywhere in this module.
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import CLASS_FOLDERS, DEFAULT_CONFIG, IMAGE_EXTENSIONS, SPLITS, Config


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the original dataset folders are missing or empty."""


@dataclass(frozen=True)
class SplitCounts:
    """How many files landed in each split for one class.

    Attributes:
        class_name: The class folder name (``"Crack"`` or ``"NoCrack"``).
        train: Number of files routed to ``train/<class_name>``.
        validation: Number of files routed to ``validation/<class_name>``.
        test: Number of files routed to ``test/<class_name>``.
    """

    class_name: str
    train: int
    validation: int
    test: int

    @property
    def total(self) -> int:
        """Total files considered for this class."""
        return self.train + self.validation + self.test

    def as_dict(self) -> dict[str, int]:
        """Return the counts keyed by split name."""
        return {"train": self.train, "validation": self.validation, "test": self.test}


def list_image_files(
    folder: Path, extensions: tuple[str, ...] = IMAGE_EXTENSIONS
) -> list[str]:
    """Return the image file names in ``folder``, sorted.

    Non-image entries (``.DS_Store``, ``README.txt``, ``metadata.csv``) and
    subdirectories are skipped. Matching is case-insensitive, so ``IMAGE.JPG``
    is accepted. Sorting makes the result deterministic across filesystems,
    which is what makes the seeded shuffle that follows reproducible.

    Args:
        folder: Directory to scan. Not recursive.
        extensions: Accepted suffixes; compared lowercase.

    Returns:
        Sorted list of file names (not full paths).

    Raises:
        DatasetNotFoundError: If ``folder`` does not exist or is not a directory.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise DatasetNotFoundError(
            f"Expected an image folder at {folder}\n"
            "Download the Surface Crack Detection dataset and lay it out as:\n"
            "  CrackDataset/Positive/*.jpg   (crack)\n"
            "  CrackDataset/Negative/*.jpg   (no crack)"
        )
    lowered = tuple(ext.lower() for ext in extensions)
    return sorted(
        entry.name
        for entry in folder.iterdir()
        if entry.is_file() and entry.name.lower().endswith(lowered)
    )


def is_image_file(name: str, extensions: tuple[str, ...] = IMAGE_EXTENSIONS) -> bool:
    """Return ``True`` if ``name`` looks like a supported image file.

    Args:
        name: A file name or path.
        extensions: Accepted suffixes; compared lowercase.

    Returns:
        Whether the name ends with one of ``extensions``, case-insensitively.
    """
    lowered = tuple(ext.lower() for ext in extensions)
    return str(name).lower().endswith(lowered)


def resolve_within(root: Path, name: str) -> Path:
    """Join ``name`` onto ``root`` and refuse anything that escapes ``root``.

    Guards against a crafted or inherited file name (``../../etc/passwd``, an
    absolute path) being read from or written to outside the dataset tree.

    Args:
        root: The directory the result must stay inside.
        name: A file name, normally from :func:`list_image_files`.

    Returns:
        The resolved path inside ``root``.

    Raises:
        ValueError: If the joined path would fall outside ``root``.
    """
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / name).resolve()
    if candidate == root_resolved or root_resolved not in candidate.parents:
        raise ValueError(f"unsafe path {name!r}: resolves outside {root_resolved}")
    return candidate


def split_file_names(
    file_names: list[str],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    random_seed: int | None = 42,
) -> dict[str, list[str]]:
    """Shuffle and split file names into train / validation / test lists.

    The arithmetic is the script's: ``int(total * train_ratio)`` files to
    train, ``int(total * validation_ratio)`` to validation, and **everything
    left over** to test -- so no file is ever dropped by rounding.

    Args:
        file_names: Names to split. Pass a sorted list for reproducibility.
        train_ratio: Fraction routed to train.
        validation_ratio: Fraction routed to validation.
        random_seed: Seed for the shuffle. ``None`` uses the global random
            state, which is not reproducible.

    Returns:
        Mapping of split name to file names, keyed by :data:`~crackdet.config.SPLITS`.

    Raises:
        ValueError: If a ratio is negative or the two ratios sum above 1.
    """
    if train_ratio < 0 or validation_ratio < 0:
        raise ValueError(
            f"ratios must be non-negative, got train={train_ratio!r} "
            f"validation={validation_ratio!r}"
        )
    if train_ratio + validation_ratio > 1.0:
        raise ValueError(
            f"train_ratio + validation_ratio must be <= 1, got "
            f"{train_ratio!r} + {validation_ratio!r}"
        )

    shuffled = list(file_names)
    random.Random(random_seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = int(total * train_ratio)
    validation_count = int(total * validation_ratio)

    return {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count : train_count + validation_count],
        "test": shuffled[train_count + validation_count :],
    }


def create_split_dirs(config: Config = DEFAULT_CONFIG, clean: bool = True) -> list[Path]:
    """Create the six ``<split>/<class>`` folders (Step 3 of the script).

    Args:
        config: Run configuration.
        clean: Remove the whole processed tree first, so a re-run cannot mix an
            old split with a new one. The script does the same with
            ``shutil.rmtree``.

    Returns:
        The created folders.
    """
    if clean and config.processed_dataset.exists():
        shutil.rmtree(config.processed_dataset)
    folders = config.split_dirs()
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    return folders


def split_class(
    source_folder: Path,
    class_name: str,
    config: Config = DEFAULT_CONFIG,
    move: bool = False,
) -> SplitCounts:
    """Copy one class's images into the train, validation and test folders.

    Args:
        source_folder: Folder of raw images for this class.
        class_name: One of :data:`~crackdet.config.CLASS_FOLDERS`.
        config: Run configuration (ratios, seed, destination paths).
        move: Move instead of copy. Copying is the default, so the original
            dataset is left untouched.

    Returns:
        The per-split counts for this class.

    Raises:
        DatasetNotFoundError: If ``source_folder`` is missing or holds no images.
        ValueError: If a file name would escape its destination folder.
    """
    files = list_image_files(source_folder)
    if not files:
        raise DatasetNotFoundError(f"No image files found in {source_folder}")

    parts = split_file_names(
        files,
        train_ratio=config.train_ratio,
        validation_ratio=config.validation_ratio,
        random_seed=config.random_seed,
    )
    transfer = shutil.move if move else shutil.copy2

    for split in SPLITS:
        destination = config.class_dir(split, class_name)
        destination.mkdir(parents=True, exist_ok=True)
        for name in parts[split]:
            source_path = resolve_within(source_folder, name)
            destination_path = resolve_within(destination, name)
            transfer(str(source_path), str(destination_path))

    return SplitCounts(
        class_name=class_name,
        train=len(parts["train"]),
        validation=len(parts["validation"]),
        test=len(parts["test"]),
    )


def prepare_dataset(
    config: Config = DEFAULT_CONFIG, clean: bool = True
) -> list[SplitCounts]:
    """Run the whole Step 2-5 preparation for both classes.

    ``Positive/`` becomes ``Crack/`` and ``Negative/`` becomes ``NoCrack/``.

    Args:
        config: Run configuration.
        clean: Clear the processed tree first.

    Returns:
        One :class:`SplitCounts` per class, in
        :data:`~crackdet.config.CLASS_FOLDERS` order.

    Raises:
        DatasetNotFoundError: If the original dataset is missing.
    """
    if not config.original_dataset.is_dir():
        raise DatasetNotFoundError(
            f"Original dataset folder not found: {config.original_dataset}\n"
            "Download the Surface Crack Detection dataset (Positive / Negative "
            "concrete images) and unzip it so that it contains "
            f"{config.positive_subdir}/ and {config.negative_subdir}/ folders."
        )

    create_split_dirs(config, clean=clean)
    sources = config.source_dirs
    return [
        split_class(sources[class_name], class_name, config=config)
        for class_name in CLASS_FOLDERS
    ]


def count_split(config: Config = DEFAULT_CONFIG) -> dict[str, int]:
    """Count the images sitting in each split folder.

    Args:
        config: Run configuration.

    Returns:
        Mapping of ``"<split>/<class>"`` to file count; ``0`` where the folder
        does not exist yet.
    """
    counts: dict[str, int] = {}
    for split in SPLITS:
        for class_name in CLASS_FOLDERS:
            folder = config.class_dir(split, class_name)
            counts[f"{split}/{class_name}"] = (
                len(list_image_files(folder)) if folder.is_dir() else 0
            )
    return counts
