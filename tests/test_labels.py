"""Class-index mapping -- the part that depends on folder alphabetical order.

The source note warns that the integer a class receives comes from sorting the
class folder names, so the prediction logic must read the mapping rather than
assume 1 means crack. These tests pin that down.
"""

from __future__ import annotations

import pytest

from crackdet.config import CLASS_FOLDERS
from crackdet.labels import (
    CRACK_LABEL,
    NO_CRACK_LABEL,
    class_indices,
    confidence,
    crack_index,
    crack_probability,
    decide,
    target_names,
    verdict,
)


def test_project_folders_put_crack_at_zero() -> None:
    """Crack sorts before NoCrack, so a sigmoid near 1.0 means *No Crack*."""
    assert class_indices(CLASS_FOLDERS) == {"Crack": 0, "NoCrack": 1}


def test_mapping_ignores_the_order_the_names_arrive_in() -> None:
    assert class_indices(["NoCrack", "Crack"]) == class_indices(["Crack", "NoCrack"])


def test_renaming_the_folders_flips_the_mapping() -> None:
    """The warning in the note, made concrete.

    Keep the raw dataset's own folder names and 1 means crack; use the
    project's names and 0 does. Code that hard-codes either is wrong for the
    other.
    """
    assert class_indices(["Positive", "Negative"]) == {"Negative": 0, "Positive": 1}
    assert crack_index(class_indices(["Positive", "Negative"]), "Positive") == 1
    assert crack_index(class_indices(CLASS_FOLDERS), "Crack") == 0


def test_mapping_is_alphabetical_for_any_names() -> None:
    assert class_indices(["zebra", "apple", "mango"]) == {
        "apple": 0,
        "mango": 1,
        "zebra": 2,
    }


def test_duplicate_folder_names_collapse() -> None:
    assert class_indices(["Crack", "Crack", "NoCrack"]) == {"Crack": 0, "NoCrack": 1}


@pytest.mark.parametrize("names", [[], ["Crack"], ["Crack", "Crack"]])
def test_fewer_than_two_classes_is_rejected(names: list[str]) -> None:
    with pytest.raises(ValueError):
        class_indices(names)


def test_unknown_crack_folder_is_reported() -> None:
    with pytest.raises(KeyError) as info:
        crack_index({"Positive": 1, "Negative": 0})
    assert "Crack" in str(info.value)


@pytest.mark.parametrize(
    ("output", "crack_idx", "expected"),
    [
        (0.90, 1, 0.90),
        (0.10, 1, 0.10),
        (0.90, 0, 0.10),
        (0.10, 0, 0.90),
        (0.00, 0, 1.00),
        (1.00, 0, 0.00),
    ],
)
def test_crack_probability_inverts_when_crack_is_class_zero(
    output: float, crack_idx: int, expected: float
) -> None:
    assert crack_probability(output, crack_idx) == pytest.approx(expected)


@pytest.mark.parametrize("crack_idx", [-1, 2, 0.5, None])
def test_bad_crack_index_is_rejected(crack_idx: object) -> None:
    with pytest.raises(ValueError):
        crack_probability(0.5, crack_idx)  # type: ignore[arg-type]


@pytest.mark.parametrize("output", [-0.01, 1.01, 2.0])
def test_sigmoid_output_outside_zero_one_is_rejected(output: float) -> None:
    with pytest.raises(ValueError):
        crack_probability(output, 1)


def test_decide_needs_to_exceed_the_threshold() -> None:
    assert decide(0.51) == CRACK_LABEL
    assert decide(0.50) == NO_CRACK_LABEL
    assert decide(0.49) == NO_CRACK_LABEL


def test_decide_respects_a_custom_threshold() -> None:
    assert decide(0.30, threshold=0.25) == CRACK_LABEL
    assert decide(0.30, threshold=0.75) == NO_CRACK_LABEL


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_decide_rejects_an_impossible_probability(value: float) -> None:
    with pytest.raises(ValueError):
        decide(value)


@pytest.mark.parametrize(
    ("output", "crack_idx", "expected"),
    [
        # Crack is class 1 (raw dataset folder names): high output means crack.
        (0.99, 1, CRACK_LABEL),
        (0.01, 1, NO_CRACK_LABEL),
        # Crack is class 0 (this project's folder names): it is the other way.
        (0.99, 0, NO_CRACK_LABEL),
        (0.01, 0, CRACK_LABEL),
    ],
)
def test_verdict_matches_the_training_script_branch(
    output: float, crack_idx: int, expected: str
) -> None:
    assert verdict(output, crack_idx) == expected


@pytest.mark.parametrize(("value", "expected"), [(0.92, 0.92), (0.08, 0.92), (0.5, 0.5)])
def test_confidence_is_the_reported_class_probability(
    value: float, expected: float
) -> None:
    assert confidence(value) == pytest.approx(expected)


def test_confidence_never_drops_below_a_half() -> None:
    assert all(confidence(value / 100) >= 0.5 for value in range(101))


@pytest.mark.parametrize("value", [-0.5, 1.5])
def test_confidence_rejects_an_impossible_probability(value: float) -> None:
    with pytest.raises(ValueError):
        confidence(value)


def test_target_names_follow_the_class_index_order() -> None:
    assert target_names(class_indices(CLASS_FOLDERS)) == ["Crack", "NoCrack"]
    assert target_names({"NoCrack": 1, "Crack": 0}) == ["Crack", "NoCrack"]
