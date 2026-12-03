"""depth2stl command line: depth2stl photo-depth.png out.stl --width 100 --base 2 --relief 3"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .mesh import heightmap_to_mesh, load_heightmap, prepare
from .stl import write_stl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="depth2stl",
        description="Turn a grayscale depth map (white is raised) into a watertight STL relief in millimetres.",
    )
    parser.add_argument("input", help="8 or 16-bit grayscale PNG or TIFF")
    parser.add_argument("output", help="STL file to write")
    parser.add_argument("--width", type=float, default=100.0, help="width of the relief in mm (default 100); the depth follows the image's aspect")
    parser.add_argument("--base", type=float, default=2.0, help="solid thickness under the lowest point in mm (default 2)")
    parser.add_argument("--relief", type=float, default=3.0, help="height of white above black in mm (default 3)")
    parser.add_argument("--invert", action="store_true", help="make black raised and white deep")
    parser.add_argument("--smooth", type=float, default=0.0, help="blur radius in pixels before meshing (default 0)")
    parser.add_argument("--max-side", type=int, default=1024, help="shrink the map to at most this many pixels on its longer side (default 1024, 0 for no limit)")
    parser.add_argument("--ascii", action="store_true", help="write an ASCII STL instead of binary")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        height = load_heightmap(args.input)
        source = height.shape
        height = prepare(height, invert=args.invert, smooth=args.smooth, max_side=args.max_side or None)
        vertices, faces = heightmap_to_mesh(height, width=args.width, base=args.base, relief=args.relief)
        count = write_stl(args.output, vertices, faces, ascii=args.ascii)
    except (OSError, ValueError) as error:
        print(f"depth2stl: {error}", file=sys.stderr)
        return 1
    size = vertices.max(axis=0) - vertices.min(axis=0)
    resized = f" (from {source[1]} by {source[0]})" if height.shape != source else ""
    print(
        f"{args.output}: {count:,} triangles from a {height.shape[1]} by {height.shape[0]} px map{resized}, "
        f"{size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
