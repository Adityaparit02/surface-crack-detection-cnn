"""Class-index handling: folder name -> integer label -> verdict.

The source note warns that the integer a class gets from
``flow_from_directory`` depends on the **alphabetical order of the folder
names**, and that the final decision logic must be written against that mapping
rather than a hard-coded 0/1. ``crack_detection_cnn.py`` does this correctly
with an ``if crack_index == 1`` branch, but only while a live ``train_data``
generator is in memory.

This module makes the same rule explicit, derives it from the folder names
alone (so it is identical at training time and at prediction time), and makes
it testable without TensorFlow.

With the project's folders -- ``Crack`` and ``NoCrack`` -- sorting puts
``Crack`` first, so ``{"Crack": 0, "NoCrack": 1}`` and a sigmoid output near
1.0 means **NoCrack**. Rename the folders and the mapping flips; that is
exactly what :func:`crack_probability` protects against.
"""

from __future__ import annotations

from typing import Iterable, Mapping

#: Verdict text used by the CLI and the Streamlit app.
CRACK_LABEL = "Crack Detected"
NO_CRACK_LABEL = "No Crack"


def class_indices(folder_names: Iterable[str]) -> dict[str, int]:
    """Reproduce Keras' folder-name to class-index mapping.

    ``flow_from_directory`` (and ``image_dataset_from_directory``) sort the
    class subfolder names and assign ``0, 1, ...`` in that order.

    Args:
        folder_names: The class subfolder names, in any order.

    Returns:
        Mapping of folder name to class index.

    Raises:
        ValueError: If fewer than two distinct names are supplied.

    Example:
        >>> class_indices(["NoCrack", "Crack"])
        {'Crack': 0, 'NoCrack': 1}
    """
    names = sorted(set(folder_names))
    if len(names) < 2:
        raise ValueError(f"need at least two distinct class folders, got {names!r}")
    return {name: index for index, name in enumerate(names)}


def crack_index(indices: Mapping[str, int], crack_folder: str = "Crack") -> int:
    """Return the integer class index that means "crack".

    Args:
        indices: A :func:`class_indices` mapping.
        crack_folder: Name of the crack folder.

    Returns:
        The class index of the crack folder.

    Raises:
        KeyError: If ``crack_folder`` is not present in ``indices``.
    """
    if crack_folder not in indices:
        raise KeyError(
            f"{crack_folder!r} missing from class indices {dict(indices)!r}; "
            "the dataset folders were probably named differently"
        )
    return int(indices[crack_folder])


def crack_probability(sigmoid_output: float, crack_idx: int) -> float:
    """Convert a raw sigmoid output into P(crack).

    A single sigmoid unit outputs P(class == 1). If "Crack" is class 0, the
    probability of a crack is therefore ``1 - output``.

    Args:
        sigmoid_output: The model's raw output in ``[0, 1]``.
        crack_idx: ``0`` or ``1``, from :func:`crack_index`.

    Returns:
        Probability that the image shows a crack.

    Raises:
        ValueError: If ``crack_idx`` is not 0 or 1, or the output is outside
            ``[0, 1]``.
    """
    if crack_idx not in (0, 1):
        raise ValueError(f"crack_idx must be 0 or 1, got {crack_idx!r}")
    value = float(sigmoid_output)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"sigmoid output must be in [0, 1], got {value!r}")
    return value if crack_idx == 1 else 1.0 - value


def decide(crack_prob: float, threshold: float = 0.5) -> str:
    """Turn P(crack) into a human-readable verdict.

    Args:
        crack_prob: Probability that the image shows a crack.
        threshold: Probability above which a crack is declared.

    Returns:
        :data:`CRACK_LABEL` or :data:`NO_CRACK_LABEL`.

    Raises:
        ValueError: If ``crack_prob`` is outside ``[0, 1]``.
    """
    value = float(crack_prob)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"crack_prob must be in [0, 1], got {value!r}")
    return CRACK_LABEL if value > threshold else NO_CRACK_LABEL


def confidence(crack_prob: float) -> float:
    """Return how confident the verdict is, in ``[0.5, 1.0]``.

    Confidence is the probability of the class that was actually reported, so
    P(crack)=0.92 and P(crack)=0.08 are both 92% confident -- one in "Crack",
    the other in "No Crack".

    Args:
        crack_prob: Probability that the image shows a crack.

    Returns:
        ``max(crack_prob, 1 - crack_prob)``.

    Raises:
        ValueError: If ``crack_prob`` is outside ``[0, 1]``.
    """
    value = float(crack_prob)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"crack_prob must be in [0, 1], got {value!r}")
    return max(value, 1.0 - value)


def verdict(sigmoid_output: float, crack_idx: int, threshold: float = 0.5) -> str:
    """Decide directly from a raw sigmoid output.

    Equivalent to ``decide(crack_probability(output, crack_idx), threshold)``,
    and to the ``if crack_index == 1`` / ``else`` pair in the training script's
    Step 17.

    Args:
        sigmoid_output: The model's raw output in ``[0, 1]``.
        crack_idx: ``0`` or ``1``, from :func:`crack_index`.
        threshold: Probability above which a crack is declared.

    Returns:
        :data:`CRACK_LABEL` or :data:`NO_CRACK_LABEL`.
    """
    return decide(crack_probability(sigmoid_output, crack_idx), threshold)


def target_names(indices: Mapping[str, int]) -> list[str]:
    """Return class folder names ordered by their class index.

    Useful for ``sklearn.metrics.classification_report(target_names=...)`` and
    for labelling confusion-matrix axes.

    Args:
        indices: A :func:`class_indices` mapping.

    Returns:
        Folder names sorted by index.
    """
    return [name for name, _ in sorted(indices.items(), key=lambda item: item[1])]
