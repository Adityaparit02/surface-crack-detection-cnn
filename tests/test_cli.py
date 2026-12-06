"""The ``python predict.py image.jpg`` command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from predict import build_parser, main


def test_a_cracked_tile_prints_a_crack_verdict(
    cracked_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(cracked_file)]) == 0
    output = capsys.readouterr().out
    assert "Crack Detected" in output
    assert "Confidence" in output


def test_a_clean_tile_prints_no_crack(
    clean_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(clean_file)]) == 0
    assert "No Crack" in capsys.readouterr().out


def test_the_placeholder_is_announced(
    cracked_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main([str(cracked_file), "--baseline"])
    output = capsys.readouterr().out
    assert "WARNING" in output
    assert "NOT the CNN" in output


def test_json_output_is_valid(
    cracked_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(cracked_file), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["predictions"][0]["label"] == "Crack Detected"
    assert payload["predictions"][0]["is_placeholder"] is True
    assert "reason" in payload


def test_quiet_output_is_one_line_per_image(
    cracked_file: Path, clean_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(cracked_file), str(clean_file), "--quiet"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0].endswith("Crack Detected")
    assert lines[1].endswith("No Crack")


def test_several_images_are_all_reported(
    cracked_file: Path, clean_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(cracked_file), str(clean_file), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["predictions"]) == 2


def test_a_missing_image_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(tmp_path / "absent.png")]) == 1
    assert "not found" in capsys.readouterr().out


def test_an_impossible_threshold_exits_two(
    cracked_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(cracked_file), "--threshold", "1.4"]) == 2
    assert "threshold" in capsys.readouterr().out


def test_a_threshold_on_the_command_line_is_applied(
    clean_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main([str(clean_file), "--threshold", "0.05", "--quiet"])
    assert "Crack Detected" in capsys.readouterr().out


def test_the_parser_defaults_are_sane() -> None:
    args = build_parser().parse_args(["x.jpg"])
    assert args.threshold == 0.5
    assert args.baseline is False
    assert args.model is None
    assert args.images == ["x.jpg"]


def test_at_least_one_image_is_required() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
