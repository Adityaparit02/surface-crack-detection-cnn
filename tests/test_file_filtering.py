"""Which directory entries count as images."""

from __future__ import annotations

from pathlib import Path

import pytest

from crackdet.config import IMAGE_EXTENSIONS
from crackdet.data_prep import DatasetNotFoundError, is_image_file, list_image_files


@pytest.fixture
def mixed_folder(tmp_path: Path) -> Path:
    """A folder holding images, non-images and a subdirectory."""
    folder = tmp_path / "Positive"
    folder.mkdir()
    for name in (
        "a.jpg",
        "b.jpeg",
        "c.png",
        "d.bmp",
        "e.webp",
        "F.JPG",
        "G.Png",
        "notes.txt",
        "metadata.csv",
        ".DS_Store",
        "no_extension",
        "archive.jpg.zip",
    ):
        (folder / name).write_bytes(b"x")
    (folder / "nested.jpg").mkdir()
    return folder


def test_every_supported_extension_is_accepted(mixed_folder: Path) -> None:
    found = list_image_files(mixed_folder)
    assert {"a.jpg", "b.jpeg", "c.png", "d.bmp", "e.webp"} <= set(found)


def test_matching_is_case_insensitive(mixed_folder: Path) -> None:
    found = list_image_files(mixed_folder)
    assert "F.JPG" in found
    assert "G.Png" in found


@pytest.mark.parametrize(
    "name", ["notes.txt", "metadata.csv", ".DS_Store", "no_extension", "archive.jpg.zip"]
)
def test_non_images_are_skipped(mixed_folder: Path, name: str) -> None:
    assert name not in list_image_files(mixed_folder)


def test_subdirectories_are_skipped_even_with_an_image_name(mixed_folder: Path) -> None:
    assert "nested.jpg" not in list_image_files(mixed_folder)


def test_result_is_sorted(mixed_folder: Path) -> None:
    found = list_image_files(mixed_folder)
    assert found == sorted(found)


def test_a_custom_extension_tuple_is_honoured(mixed_folder: Path) -> None:
    # Still case-insensitive, so G.Png comes along with c.png.
    assert list_image_files(mixed_folder, extensions=(".png",)) == ["G.Png", "c.png"]


def test_a_dotfile_with_an_image_suffix_is_kept(tmp_path: Path) -> None:
    """Documents the behaviour: the filter looks at the suffix, not the dot."""
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / ".hidden.jpg").write_bytes(b"x")
    assert list_image_files(folder) == [".hidden.jpg"]


def test_empty_folder_gives_an_empty_list(tmp_path: Path) -> None:
    folder = tmp_path / "empty"
    folder.mkdir()
    assert list_image_files(folder) == []


def test_missing_folder_raises_with_layout_help(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError) as info:
        list_image_files(tmp_path / "absent")
    assert "Negative" in str(info.value)


def test_a_file_in_place_of_a_folder_raises(tmp_path: Path) -> None:
    target = tmp_path / "file.jpg"
    target.write_bytes(b"x")
    with pytest.raises(DatasetNotFoundError):
        list_image_files(target)


@pytest.mark.parametrize("extension", IMAGE_EXTENSIONS)
def test_is_image_file_accepts_each_extension(extension: str) -> None:
    assert is_image_file(f"photo{extension}")
    assert is_image_file(f"photo{extension.upper()}")


@pytest.mark.parametrize("name", ["photo.gif", "photo.tif", "photo", "photo.jpg.txt", ""])
def test_is_image_file_rejects_others(name: str) -> None:
    assert not is_image_file(name)


def test_is_image_file_accepts_a_path(tmp_path: Path) -> None:
    assert is_image_file(tmp_path / "x.PNG")
