"""Central configuration for the crack-detection project.

Every value here is taken from ``crack_detection_cnn.py`` so that the training
script, the prediction CLI, the Streamlit app and the tests all agree. The
script keeps its own inline constants (it stays runnable on its own); this
module is the single place the *new* code reads them from.

Nothing in this module imports TensorFlow, so it can be imported and tested on
a machine where TensorFlow is not installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

#: Project root (the directory that contains this package).
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

#: File extensions accepted as images, matched case-insensitively.
#: Same tuple as ``get_image_files()`` in the training script.
IMAGE_EXTENSIONS: Final[tuple[str, ...]] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

#: Class folder names created inside train/ validation/ test/.
#: NOTE: ``flow_from_directory`` sorts these alphabetically, so the mapping is
#: ``{"Crack": 0, "NoCrack": 1}``. See :mod:`crackdet.labels`.
CLASS_FOLDERS: Final[tuple[str, str]] = ("Crack", "NoCrack")

#: Split names, in the order the training script creates them.
SPLITS: Final[tuple[str, str, str]] = ("train", "validation", "test")

#: Environment variable that overrides model discovery for the CLI and the app.
MODEL_PATH_ENV: Final[str] = "CRACK_MODEL_PATH"


@dataclass(frozen=True)
class Config:
    """Immutable run configuration.

    Attributes:
        original_dataset: Folder holding the downloaded dataset. It must
            contain ``Positive/`` (crack) and ``Negative/`` (no crack).
        positive_subdir: Name of the crack folder inside ``original_dataset``.
        negative_subdir: Name of the no-crack folder inside ``original_dataset``.
        processed_dataset: Folder the train/validation/test copy is written to.
        image_size: Images are resized to ``image_size x image_size``.
        batch_size: Images processed per gradient step.
        epochs: Maximum training epochs.
        train_ratio: Fraction of each class routed to ``train/``.
        validation_ratio: Fraction of each class routed to ``validation/``.
            Whatever is left over goes to ``test/``.
        random_seed: Seed for the shuffle, so a split is reproducible.
        decision_threshold: Crack probability above which "Crack" is reported.
        model_dir: Folder searched for a trained ``.keras`` / ``.h5`` model.
    """

    original_dataset: Path = field(default_factory=lambda: PROJECT_ROOT / "CrackDataset")
    positive_subdir: str = "Positive"
    negative_subdir: str = "Negative"
    processed_dataset: Path = field(
        default_factory=lambda: PROJECT_ROOT / "Processed_CrackDataset"
    )

    image_size: int = 128
    batch_size: int = 32
    epochs: int = 15

    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    random_seed: int = 42

    decision_threshold: float = 0.5
    model_dir: Path = field(default_factory=lambda: PROJECT_ROOT)

    # -- derived paths -------------------------------------------------
    @property
    def positive_dir(self) -> Path:
        """Folder of crack images in the original dataset."""
        return self.original_dataset / self.positive_subdir

    @property
    def negative_dir(self) -> Path:
        """Folder of no-crack images in the original dataset."""
        return self.original_dataset / self.negative_subdir

    @property
    def train_dir(self) -> Path:
        """Training split root (one subfolder per class)."""
        return self.processed_dataset / "train"

    @property
    def validation_dir(self) -> Path:
        """Validation split root (one subfolder per class)."""
        return self.processed_dataset / "validation"

    @property
    def test_dir(self) -> Path:
        """Test split root (one subfolder per class)."""
        return self.processed_dataset / "test"

    @property
    def test_ratio(self) -> float:
        """Fraction left over for ``test/`` after train and validation."""
        return 1.0 - self.train_ratio - self.validation_ratio

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Model input shape, ``(H, W, 3)``."""
        return (self.image_size, self.image_size, 3)

    @property
    def source_dirs(self) -> dict[str, Path]:
        """Map each class folder name to its source folder in the raw dataset."""
        return {
            "Crack": self.positive_dir,
            "NoCrack": self.negative_dir,
        }

    def class_dir(self, split: str, class_name: str) -> Path:
        """Return the folder for one class inside one split.

        Args:
            split: One of :data:`SPLITS`.
            class_name: One of :data:`CLASS_FOLDERS`.

        Returns:
            The path ``processed_dataset/<split>/<class_name>``.

        Raises:
            ValueError: If ``split`` or ``class_name`` is not recognised.
        """
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if class_name not in CLASS_FOLDERS:
            raise ValueError(
                f"class_name must be one of {CLASS_FOLDERS}, got {class_name!r}"
            )
        return self.processed_dataset / split / class_name

    def split_dirs(self) -> list[Path]:
        """Return all six ``<split>/<class>`` folders, in a stable order.

        The order matches the ``folders`` list in the training script.
        """
        return [
            self.class_dir(split, class_name)
            for split in SPLITS
            for class_name in CLASS_FOLDERS
        ]

    def with_root(self, root: Path) -> "Config":
        """Return a copy of this config rooted at ``root``.

        Handy in tests and for anyone keeping the dataset outside the repo.

        Args:
            root: Directory that should contain ``CrackDataset/`` and
                ``Processed_CrackDataset/``.

        Returns:
            A new :class:`Config` with every path moved under ``root``.
        """
        root = Path(root)
        return Config(
            original_dataset=root / self.original_dataset.name,
            positive_subdir=self.positive_subdir,
            negative_subdir=self.negative_subdir,
            processed_dataset=root / self.processed_dataset.name,
            image_size=self.image_size,
            batch_size=self.batch_size,
            epochs=self.epochs,
            train_ratio=self.train_ratio,
            validation_ratio=self.validation_ratio,
            random_seed=self.random_seed,
            decision_threshold=self.decision_threshold,
            model_dir=root,
        )


#: The default configuration used by the CLI, the app and the tests.
DEFAULT_CONFIG: Final[Config] = Config()


def model_path_override() -> Path | None:
    """Return the model path from :data:`MODEL_PATH_ENV`, if it is set.

    Returns:
        The path from the environment variable, or ``None`` when it is unset
        or empty.
    """
    raw = os.environ.get(MODEL_PATH_ENV, "").strip()
    return Path(raw) if raw else None
