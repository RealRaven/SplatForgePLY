"""Command-line interface for SplatForgePLY."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from splatforgeply import __version__, convert
from splatforgeply.presets import load_preset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert 3D Gaussian Splatting PLY files to GLB meshes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", type=str, help="Input .ply file")
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output .glb file (default: same name as input)"
    )
    parser.add_argument(
        "--preset", choices=["fast", "balanced", "high_quality"], default=None,
        help="Use a quality preset (overrides other flags)"
    )
    parser.add_argument(
        "-m", "--mode", choices=["vertex", "bake"], default="bake",
        help="Export mode"
    )
    parser.add_argument(
        "-r", "--resolution", type=int, default=128,
        help="Voxel resolution (higher = more detail)"
    )
    parser.add_argument(
        "-t", "--texture-size", type=int, default=1024,
        help="Texture size in pixels (bake mode only)"
    )
    parser.add_argument(
        "-s", "--smooth", type=float, default=1.0,
        help="Smoothing sigma (higher = closes more gaps)"
    )
    parser.add_argument(
        "-v", "--version", action="version",
        version=f"SplatForgePLY {__version__}"
    )

    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Error: Input file '{in_path}' not found.", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output) if args.output else in_path.with_suffix(".glb")

    # Load options from preset if provided, otherwise use CLI args
    if args.preset:
        options = load_preset(args.preset)
        print(f"Using preset: {args.preset}")
    else:
        options = {
            "mode": args.mode,
            "voxel_resolution": args.resolution,
            "texture_size": args.texture_size,
            "smooth_sigma": args.smooth,
        }

    print(f"Converting {in_path.name} → {out_path.name}")
    print(f"  Mode:      {options['mode']}")
    print(f"  Res:       {options['voxel_resolution']}³")
    if options['mode'] == "bake":
        print(f"  Texture:   {options['texture_size']}px")
    print(f"  Smoothing: {options['smooth_sigma']}")
    
    try:
        convert(in_path, out_path, **options)
        print(f"\nSuccess! Saved to: {out_path}")
    except Exception as e:
        print(f"\nConversion failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()