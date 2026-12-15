"""Tests for CP3 ASL Citizen opt-in importer and webcam recorder helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from motion_pipeline.importers import load_asl_citizen_index
from motion_pipeline.record_webcam import sanitize_sign_id


def test_asl_citizen_importer_enforces_license_and_datasets_dir(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    (videos_dir / "12345_hello.mp4").write_bytes(b"fake")
    (videos_dir / "67890_hello2.mp4").write_bytes(b"fake")
    (videos_dir / "11111_thank_you.mp4").write_bytes(b"fake")

    csv_path = tmp_path / "train.csv"
    csv_path.write_text(
        "Participant ID,Video file,Gloss,ASL-LEX Code\n"
        "P1,12345_hello.mp4,HELLO,H001\n"
        "P2,67890_hello2.mp4,HELLO,H001\n"
        "P1,11111_thank_you.mp4,thank you,T001\n",
        encoding="utf-8",
    )

    with pytest.raises(PermissionError):
        load_asl_citizen_index(
            csv_path,
            videos_dir,
            output_dir=tmp_path / "datasets" / "asl_citizen",
            accept_non_commercial_license=False,
        )

    with pytest.raises(ValueError, match="datasets/"):
        load_asl_citizen_index(
            csv_path,
            videos_dir,
            output_dir=tmp_path / "packs" / "public",
            accept_non_commercial_license=True,
        )

    items = load_asl_citizen_index(
        csv_path,
        videos_dir,
        output_dir=tmp_path / "datasets" / "asl_citizen",
        accept_non_commercial_license=True,
    )
    # Deduplicates per gloss while preserving distinct signs
    assert [i.sign_id for i in items] == ["HELLO", "THANK_YOU"]
    assert all(i.dataset_name == "ASL_CITIZEN" for i in items)


def test_sanitize_sign_id() -> None:
    assert sanitize_sign_id(" thank-you ") == "THANK_YOU"
    with pytest.raises(ValueError):
        sanitize_sign_id("   ")
