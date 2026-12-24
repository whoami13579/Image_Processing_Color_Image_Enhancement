"""Archive layout, stale-artifact checks, and student metadata validation."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from color_image_enhancement.artifacts import read_student, verify_results
from color_image_enhancement.pipeline import IMAGE_NAMES, file_hash
from scripts.build_submission import file_map, stage_submission, verify_zip

ROOT = Path(__file__).resolve().parents[1]


def test_archive_contents_and_existing_submission_preservation(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text("verified data", encoding="utf-8")
    files = {Path("outputs/result.txt"): first}
    directory = tmp_path / "deliveries"
    target = stage_submission(directory, "example", files)
    verify_zip(target, "example", {"outputs/result.txt": file_hash(first)})
    first_hash = file_hash(target)
    assert stage_submission(directory, "example", files) == target
    first.write_text("different", encoding="utf-8")
    with pytest.raises(ValueError, match="Existing submission differs"):
        stage_submission(directory, "example", files)
    assert file_hash(target) == first_hash


def test_verify_zip_rejects_wrong_path_and_hash(tmp_path):
    archive = tmp_path / "wrong.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as stream:
        stream.writestr("example/file.txt", "wrong")
    with pytest.raises(ValueError, match="layout"):
        verify_zip(archive, "example", {"other.txt": "wrong"})
    with pytest.raises(ValueError, match="differs"):
        verify_zip(archive, "example", {"file.txt": "wrong"})


def test_non_homework_result_cannot_pass_verifier(tmp_path):
    if not (ROOT / "HW4_test_image").exists():
        pytest.skip("Local course PNGs are unavailable.")
    (tmp_path / "results.json").write_text('{"schema": 1, "dataset": "synthetic"}')
    with pytest.raises(ValueError, match="full homework results"):
        verify_results(ROOT, ROOT / "HW4_test_image", tmp_path, ROOT / "configs/selected.json")


def test_file_map_includes_source_exe_report_and_all_six_images(tmp_path):
    files = file_map(tmp_path, tmp_path / "input", tmp_path / "output", tmp_path / "student.json",
                     {"files": {"summary.csv": "unused"}}, ["parameter_trials/trials.json"])
    assert {p.name for p in files if p.parent == Path("HW4_test_image")} == set(IMAGE_NAMES)
    for expected in ("ColorEnhancement.exe", "Color_Image_Enhancement_Report.pdf", "README.md",
                     "source/configs/selected.json", "source/report/report.md", "source/pyproject.toml",
                     "outputs/parameter_trials/trials.json", "outputs/results.json"):
        assert Path(expected) in files


def test_student_metadata_validation(tmp_path):
    path = tmp_path / "student.json"
    path.write_text(json.dumps({"name": "Example", "student_id": "A123", "due_date": "2027-01-01"}), encoding="utf-8")
    assert read_student(path)["student_id"] == "A123"
    for data in ({"name": "", "student_id": "A1"}, {"name": "X", "student_id": "../x"},
                 {"name": "X", "student_id": "CON"}, {"name": "X", "student_id": "A1", "due_date": 3}):
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            read_student(path)
