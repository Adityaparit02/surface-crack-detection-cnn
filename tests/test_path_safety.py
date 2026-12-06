"""``resolve_within``: no file name may write outside its destination folder."""

from __future__ import annotations

from pathlib import Path

import pytest

from crackdet.data_prep import resolve_within


def test_a_plain_name_resolves_inside(tmp_path: Path) -> None:
    assert resolve_within(tmp_path, "image.jpg") == (tmp_path / "image.jpg").resolve()


def test_a_subfolder_path_is_allowed(tmp_path: Path) -> None:
    resolved = resolve_within(tmp_path, "sub/image.jpg")
    assert resolved == (tmp_path / "sub" / "image.jpg").resolve()


@pytest.mark.parametrize(
    "name",
    [
        "../escape.jpg",
        "../../etc/passwd",
        "sub/../../escape.jpg",
        "./../escape.jpg",
        "/etc/passwd",
        "/tmp/elsewhere.jpg",
    ],
)
def test_escaping_names_are_refused(tmp_path: Path, name: str) -> None:
    root = tmp_path / "train" / "Crack"
    root.mkdir(parents=True)
    with pytest.raises(ValueError, match="unsafe path"):
        resolve_within(root, name)


@pytest.mark.parametrize("name", ["", ".", "./"])
def test_a_name_that_is_the_folder_itself_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="unsafe path"):
        resolve_within(tmp_path, name)


def test_a_symlink_pointing_out_of_the_folder_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "inside"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.jpg").write_bytes(b"x")
    (root / "link.jpg").symlink_to(outside / "secret.jpg")
    with pytest.raises(ValueError, match="unsafe path"):
        resolve_within(root, "link.jpg")


def test_the_check_does_not_require_the_file_to_exist(tmp_path: Path) -> None:
    assert not (tmp_path / "later.jpg").exists()
    assert resolve_within(tmp_path, "later.jpg").name == "later.jpg"


def test_a_root_given_as_a_string_works(tmp_path: Path) -> None:
    assert resolve_within(str(tmp_path), "image.jpg").name == "image.jpg"
