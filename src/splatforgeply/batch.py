"""Batch conversion helpers for PLY files and ZIP archives."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import os
import shutil
import tempfile
from typing import Any, Callable, Iterable
import zipfile

import numpy as np

from splatforgeply.core.pipeline import convert
from splatforgeply.formats.mesh.exporters import write_fbx, write_obj
from splatforgeply.formats.png.encoder import encode_png
from splatforgeply.meshing.mesh_utils import compute_vertex_normals
from splatforgeply.uvwrapping.naive_packer import unwrap
from splatforgeply.uvwrapping.rasterizer import rasterize

Progress = Callable[[int, int, str], None]
SUPPORTED_FORMATS = ("glb", "fbx", "obj")


@dataclass(frozen=True)
class _Source:
    """A PLY file on disk or one member inside a ZIP archive."""

    input_path: Path
    relative_path: Path
    member_name: str | None = None


def _normalise_formats(export_formats: str | Iterable[str]) -> list[str]:
    if isinstance(export_formats, str):
        value = export_formats.strip().lower().replace("+", ",")
        if value in {"all", "all (zip)", "glb + fbx + obj"}:
            formats = list(SUPPORTED_FORMATS)
        else:
            formats = [part.strip().lstrip(".") for part in value.split(",") if part.strip()]
    else:
        formats = [str(part).strip().lower().lstrip(".") for part in export_formats]
    formats = list(dict.fromkeys(formats))
    if not formats:
        raise ValueError("Select at least one export format: GLB, FBX, or OBJ")
    invalid = [fmt for fmt in formats if fmt not in SUPPORTED_FORMATS]
    if invalid:
        raise ValueError(f"Unsupported export format(s): {', '.join(invalid)}")
    return formats


def _sources(inputs: Iterable[str | Path]) -> list[_Source]:
    found: list[_Source] = []
    for item in inputs:
        path = Path(item).expanduser()
        suffix = path.suffix.lower()
        if suffix == ".zip":
            if not path.is_file():
                raise FileNotFoundError(f"Input archive not found: {path}")
            try:
                with zipfile.ZipFile(path) as archive:
                    for info in archive.infolist():
                        if info.is_dir() or info.filename.endswith("/"):
                            continue
                        # ZIP paths always use forward slashes. Reject absolute,
                        # parent-traversal, and Windows-drive-style names.
                        member = PurePosixPath(info.filename.replace("\\", "/"))
                        if (member.is_absolute() or ".." in member.parts
                                or (member.parts and ":" in member.parts[0])):
                            continue
                        if member.suffix.lower() != ".ply":
                            continue
                        rel = Path(*member.parts)
                        found.append(_Source(path, rel, info.filename))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Not a valid ZIP archive: {path.name}") from exc
        elif suffix == ".ply":
            if not path.is_file():
                raise FileNotFoundError(f"Input PLY file not found: {path}")
            found.append(_Source(path, Path(path.name)))
        else:
            raise ValueError(f"Unsupported input: {path.name} (choose .ply or .zip)")
    if not found:
        raise ValueError("No .ply files were found in the selected input(s).")
    return found


def _reserve_model_path(relative_path: Path, used: set[str]) -> Path:
    """Avoid collisions while retaining ZIP directory structure and filenames."""
    candidate = relative_path.with_suffix("")
    key = candidate.as_posix().casefold()
    index = 2
    while key in used:
        candidate = relative_path.with_name(f"{relative_path.stem}_{index}").with_suffix("")
        key = candidate.as_posix().casefold()
        index += 1
    used.add(key)
    return candidate


def convert_batch(
    inputs: Iterable[str | Path],
    output_dir: str | Path,
    export_format: str | Iterable[str] = "glb",
    progress: Progress | None = None,
    **options: Any,
) -> dict[str, list[str]]:
    """Convert PLY files and PLY members of ZIPs without opening a preview.

    ``export_format`` may be ``glb``, ``fbx``, ``obj``, ``all`` or an iterable
    such as ``("glb", "fbx", "obj")``. ZIP subfolders are preserved.
    """
    formats = _normalise_formats(export_format)
    destination = Path(output_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    sources = _sources(inputs)
    completed: list[str] = []
    errors: list[str] = []
    used_stems: set[str] = set()
    total = len(sources)

    for index, source in enumerate(sources, 1):
        label = (f"{source.input_path.name}:{source.member_name}"
                 if source.member_name is not None else source.input_path.name)
        try:
            relative_stem = _reserve_model_path(source.relative_path, used_stems)
            if source.member_name is None:
                result = convert(source.input_path, output_path=None, **options)
                model_output_dir = destination / relative_stem.parent
                for fmt in formats:
                    _export(result, model_output_dir / f"{relative_stem.name}.{fmt}", fmt)
            else:
                with zipfile.ZipFile(source.input_path) as archive, tempfile.TemporaryDirectory() as temp:
                    local_input = Path(temp) / "input.ply"
                    # Stream the archive member to disk instead of holding a
                    # potentially large PLY payload in memory.
                    with archive.open(source.member_name) as source_stream:
                        with local_input.open("wb") as target_stream:
                            shutil.copyfileobj(source_stream, target_stream)
                    result = convert(local_input, output_path=None, **options)
                    model_output_dir = destination / relative_stem.parent
                    for fmt in formats:
                        _export(result, model_output_dir / f"{relative_stem.name}.{fmt}", fmt)
            completed.append(label)
        except Exception as exc:  # one bad model must not cancel the remaining batch
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
        finally:
            if progress:
                progress(index, total, label)

    return {"completed": completed, "errors": errors}


def convert_batch_to_zip(
    inputs: Iterable[str | Path],
    output_zip: str | Path,
    export_formats: str | Iterable[str] = "all",
    progress: Progress | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Convert all selected PLYs and package models/sidecars into one ZIP.

    Failed files are listed in ``conversion-report.txt`` while successful
    exports remain available in the output archive.
    """
    input_list = [Path(item).expanduser() for item in inputs]
    output_path = Path(output_zip).expanduser()
    if output_path.suffix.lower() != ".zip":
        output_path = output_path.with_suffix(".zip")
    if output_path.resolve() in {item.resolve() for item in input_list}:
        raise ValueError("The output ZIP must be different from every input file.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    formats = _normalise_formats(export_formats)

    with tempfile.TemporaryDirectory(prefix="splatforgeply_batch_") as temp:
        export_dir = Path(temp) / "exports"
        result = convert_batch(input_list, export_dir, formats, progress, **options)
        report_lines = [
            "SplatForgePLY batch conversion report",
            f"Formats: {', '.join(fmt.upper() for fmt in formats)}",
            f"Successful models: {len(result['completed'])}",
            f"Failed models: {len(result['errors'])}",
            "",
            "SUCCESSFUL:",
            *(f"  {item}" for item in result["completed"]),
            "",
            "ERRORS:",
            *(f"  {item}" for item in result["errors"]),
        ]
        report = export_dir / "conversion-report.txt"
        report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        # Build beside the destination and atomically replace it only when complete.
        fd, temporary_zip_name = tempfile.mkstemp(
            prefix=f".{output_path.stem}_", suffix=".tmp", dir=output_path.parent
        )
        os.close(fd)
        temporary_zip = Path(temporary_zip_name)
        try:
            with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=6) as archive:
                for file_path in sorted(export_dir.rglob("*")):
                    if file_path.is_file():
                        archive.write(file_path, file_path.relative_to(export_dir).as_posix())
            os.replace(temporary_zip, output_path)
        finally:
            temporary_zip.unlink(missing_ok=True)

    result["archive_path"] = str(output_path)
    result["formats"] = formats
    return result


def export_mesh_to_zip(
    result: tuple[bytes, np.ndarray, np.ndarray, np.ndarray],
    output_zip: str | Path,
    export_formats: str | Iterable[str] = "all",
    model_name: str = "model",
) -> Path:
    """Package several formats of an already reconstructed single mesh."""
    formats = _normalise_formats(export_formats)
    output_path = Path(output_zip).expanduser()
    if output_path.suffix.lower() != ".zip":
        output_path = output_path.with_suffix(".zip")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="splatforgeply_model_") as temp:
        export_dir = Path(temp)
        for fmt in formats:
            _export(result, export_dir / f"{Path(model_name).stem}.{fmt}", fmt)
        temporary_zip = export_dir / "exports.zip"
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6) as archive:
            for file_path in sorted(export_dir.iterdir()):
                if file_path.is_file() and file_path != temporary_zip:
                    archive.write(file_path, file_path.name)
        shutil.copy2(temporary_zip, output_path)
    return output_path


def _export(result, path: Path, fmt: str) -> None:
    glb, vertices, faces, colors = result
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "glb":
        path.write_bytes(glb)
    elif fmt == "fbx":
        write_fbx(path, vertices, faces, colors, compute_vertex_normals(vertices, faces))
    elif fmt == "obj":
        normals = compute_vertex_normals(vertices, faces)
        mapping = texture_faces = uvs = None
        texture_size = 0

        # OBJ is commonly used for larger reconstructed meshes too. A 1024px
        # atlas can be far too small once chart padding is included, so try a
        # practical 2K atlas first and 4K only when the chart layout needs it.
        for candidate_size in (2048, 4096):
            try:
                mapping, texture_faces, uvs = unwrap(
                    vertices, faces, texture_size=candidate_size, padding=5
                )
                texture_size = candidate_size
                break
            except RuntimeError as exc:
                if "Could not pack" not in str(exc):
                    raise

        if mapping is None:
            # A valid mesh must remain exportable even when no non-overlapping
            # texture atlas can be fitted. OBJ's vertex-color extension keeps
            # the original per-vertex colors; the MTL remains standards-valid.
            _obj_path, mtl_path = write_obj(
                path, vertices, faces, colors, normals
            )
            note = (
                "# Texture atlas omitted because the mesh could not be packed "
                "without UV overlap. Vertex colors are stored on OBJ vertices.\n"
            )
            mtl_path.write_text(
                note + mtl_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
        else:
            atlas = rasterize(
                uvs, texture_faces, colors[mapping], texture_size, padding=4
            )
            texture_path = path.with_name(path.stem + "_texture.png")
            texture_path.write_bytes(encode_png(atlas))
            write_obj(
                path, vertices[mapping], texture_faces, colors[mapping],
                normals[mapping], uvs,
                texture_name=texture_path.name,
            )
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
