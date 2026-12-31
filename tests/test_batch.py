from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np

from splatforgeply import batch


def _fake_result():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return b"glb-test-data", vertices, faces, colors


def test_zip_batch_exports_all_formats_and_obj_sidecars(tmp_path: Path, monkeypatch):
    source_zip = tmp_path / "models.zip"
    with zipfile.ZipFile(source_zip, "w") as archive:
        archive.writestr("fish/one.ply", "placeholder")
        archive.writestr("two.ply", "placeholder")

    calls = []

    def fake_convert(input_path, output_path=None, **options):
        calls.append(Path(input_path).name)
        return _fake_result()

    monkeypatch.setattr(batch, "convert", fake_convert)
    output_zip = tmp_path / "converted.zip"
    progress_events = []
    result = batch.convert_batch_to_zip(
        [source_zip], output_zip, "all",
        lambda done, total, name: progress_events.append((done, total, name)),
    )

    assert len(calls) == 2
    assert len(result["completed"]) == 2
    assert result["errors"] == []
    assert progress_events[-1][0:2] == (2, 2)
    assert output_zip.is_file()

    with zipfile.ZipFile(output_zip) as archive:
        names = set(archive.namelist())
        assert "fish/one.glb" in names
        assert "fish/one.fbx" in names
        assert "fish/one.obj" in names
        assert "fish/one.mtl" in names
        assert "fish/one_texture.png" in names
        assert "two.glb" in names
        assert "two.fbx" in names
        assert "two.obj" in names
        assert "two.mtl" in names
        assert "two_texture.png" in names
        assert "conversion-report.txt" in names


def test_batch_reports_bad_zip_member_and_continues(tmp_path: Path, monkeypatch):
    source_zip = tmp_path / "models.zip"
    with zipfile.ZipFile(source_zip, "w") as archive:
        archive.writestr("good.ply", "good")
        archive.writestr("bad.ply", "bad")

    def fake_convert(input_path, output_path=None, **options):
        if Path(input_path).read_text() == "bad":
            raise ValueError("broken PLY")
        return _fake_result()

    monkeypatch.setattr(batch, "convert", fake_convert)
    result = batch.convert_batch_to_zip(
        [source_zip], tmp_path / "partial.zip", "glb"
    )

    assert result["completed"] == [f"{source_zip.name}:good.ply"]
    assert len(result["errors"]) == 1
    with zipfile.ZipFile(result["archive_path"]) as archive:
        assert "good.glb" in archive.namelist()
        report = archive.read("conversion-report.txt").decode("utf-8")
        assert "broken PLY" in report


def test_sources_rejects_archive_without_ply(tmp_path: Path):
    source_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(source_zip, "w") as archive:
        archive.writestr("readme.txt", "not a model")

    try:
        batch.convert_batch([source_zip], tmp_path / "out")
    except ValueError as exc:
        assert "No .ply files" in str(exc)
    else:
        raise AssertionError("Expected empty PLY archive to be rejected")


def test_batch_never_overwrites_input_archive(tmp_path: Path):
    source_zip = tmp_path / "models.zip"
    with zipfile.ZipFile(source_zip, "w") as archive:
        archive.writestr("model.ply", "placeholder")

    try:
        batch.convert_batch_to_zip([source_zip], source_zip, "glb")
    except ValueError as exc:
        assert "different from every input" in str(exc)
    else:
        raise AssertionError("Expected input archive overwrite to be rejected")
