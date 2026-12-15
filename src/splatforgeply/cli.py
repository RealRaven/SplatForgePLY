"""Command-line interface for SplatForgePLY."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from splatforgeply import __version__, convert
from splatforgeply.presets import load_preset


def _is_position_only_ply(path: Path) -> bool:
    """Return True when the PLY vertex schema contains positions only.

    Gaussian-splat PLY files normally contain additional properties such as
    opacity, scale, rotation, or spherical-harmonic coefficients. The legacy
    level-fraction option is only forwarded for files without those fields.
    """
    try:
        with path.open("rb") as ply_file:
            header = ply_file.read(1024 * 1024).decode("ascii", errors="ignore")
    except OSError:
        return False

    if not header.startswith("ply") or "end_header" not in header:
        return False

    header = header.split("end_header", 1)[0].lower()
    gaussian_property_markers = (
        "property float opacity",
        "property float scale_",
        "property float rot_",
        "property float f_dc_",
        "property float f_rest_",
    )
    return not any(marker in header for marker in gaussian_property_markers)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert 3D Gaussian Splatting PLY files to GLB meshes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=str, help="Input .ply file")
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output .glb file (default: same name as input)",
    )
    parser.add_argument(
        "--preset",
        choices=["fast", "balanced", "high_quality"],
        default=None,
        help="Use a quality preset (overrides other conversion settings)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Compute backend for volume voxelization (GPU requires optional CuPy/CUDA)",
    )
    parser.add_argument(
        "--bake",
        action="store_true",
        help="Bake appearance into a texture instead of exporting vertex colors",
    )
    parser.add_argument(
        "-r", "--resolution",
        type=int,
        default=576,
        help="Voxel resolution (higher = more detail)",
    )
    parser.add_argument(
        "-t", "--texture-size",
        type=int,
        default=18432,
        help="Texture size in pixels (bake mode only)",
    )
    parser.add_argument(
        "-s", "--smooth",
        type=float,
        default=0.0,
        help="Gaussian-field smoothing sigma",
    )
    parser.add_argument(
        "--opacity-threshold",
        type=float,
        default=0.05,
        help="Absolute occupancy threshold for Gaussian surface extraction",
    )
    parser.add_argument(
        "--support-sigma",
        type=float,
        default=3.0,
        help="Gaussian support radius in standard deviations",
    )
    parser.add_argument(
        "--mesh-smoothing",
        type=int,
        default=1,
        help="Taubin smoothing iterations; zero disables smoothing",
    )
    parser.add_argument("--rotate-x", type=float, default=0.0, help="Rotate output around X axis (degrees)")
    parser.add_argument("--rotate-y", type=float, default=0.0, help="Rotate output around Y axis (degrees)")
    parser.add_argument("--rotate-z", type=float, default=0.0, help="Rotate output around Z axis (degrees)")
    parser.add_argument(
        "--lighting",
        action="store_true",
        help="Include lighting when baking the appearance",
    )
    parser.add_argument(
        "--level-fraction",
        type=float,
        default=None,
        help="Legacy isosurface level fraction; used only for position-only PLY files",
    )
    parser.add_argument(
        "-v", "--version", action="version",
        version=f"SplatForgePLY {__version__}",
    )

    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: Input file '{in_path}' not found.", file=sys.stderr)
        sys.exit(1)

    if in_path.suffix.lower() != ".ply":
        print("Error: Input file must have a .ply extension.", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output) if args.output else in_path.with_suffix(".glb")

    if args.preset:
        options = load_preset(args.preset)
        # Presets define quality parameters; explicit output mode and transforms
        # remain controlled by the corresponding CLI options.
        options.update({
            "mode": "bake" if args.bake else "vertex",
            "device": args.device,
            "rotation_x": args.rotate_x,
            "rotation_y": args.rotate_y,
            "rotation_z": args.rotate_z,
            "bake_lighting": args.lighting,
        })
        print(f"Using preset: {args.preset}")
    else:
        options = {
            "mode": "bake" if args.bake else "vertex",
            "device": args.device,
            "voxel_resolution": args.resolution,
            "texture_size": args.texture_size,
            "smooth_sigma": args.smooth,
            "opacity_threshold": args.opacity_threshold,
            "support_sigma": args.support_sigma,
            "mesh_smoothing": args.mesh_smoothing,
            "rotation_x": args.rotate_x,
            "rotation_y": args.rotate_y,
            "rotation_z": args.rotate_z,
            "bake_lighting": args.lighting,
        }

    # Retain the old level-fraction path only for legacy position-only PLYs.
    if args.level_fraction is not None and _is_position_only_ply(in_path):
        options["level_fraction"] = args.level_fraction

    print(f"Converting {in_path.name} -> {out_path.name}")
    print(f"  Mode:          {options['mode']}")
    print(f"  Device:        {options.get('device', args.device)}")
    print(f"  Resolution:    {options.get('voxel_resolution', 'preset')}")
    if options["mode"] == "bake":
        print(f"  Texture:       {options.get('texture_size', 'preset')}px")
    print(f"  Field smooth:  {options.get('smooth_sigma', 'preset')}")
    print(f"  Opacity:       {options.get('opacity_threshold', 'preset')}")
    print(f"  Support sigma: {options.get('support_sigma', 'preset')}")
    print(f"  Mesh smooth:   {options.get('mesh_smoothing', 'preset')}")
    print(
        "  Rotation:      "
        f"X={options['rotation_x']} Y={options['rotation_y']} Z={options['rotation_z']}"
    )
    if options["mode"] == "bake":
        print(f"  Bake lighting: {options['bake_lighting']}")

    try:
        convert(in_path, out_path, **options)
        print(f"\nSuccess! Saved to: {out_path}")
    except Exception as exc:
        print(f"\nConversion failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
