"""STL output, binary or ASCII. Units are whatever the mesh uses; depth2stl uses millimetres."""
from __future__ import annotations

import os
from typing import Union

import numpy as np

PathLike = Union[str, os.PathLike]

_RECORD = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals from the winding: (v1 - v0) x (v2 - v0). Zero for a degenerate triangle."""
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    return np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)


def write_stl(path: PathLike, vertices: np.ndarray, faces: np.ndarray, ascii: bool = False, name: str = "depth2stl") -> int:
    """Write a mesh to an STL file and return the number of triangles written."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    normals = face_normals(vertices, faces)
    if ascii:
        with open(path, "w", encoding="ascii") as fh:
            fh.write(f"solid {name}\n")
            for normal, tri in zip(normals, vertices[faces]):
                fh.write("  facet normal {:.6e} {:.6e} {:.6e}\n    outer loop\n".format(*normal))
                for v in tri:
                    fh.write("      vertex {:.6e} {:.6e} {:.6e}\n".format(*v))
                fh.write("    endloop\n  endfacet\n")
            fh.write(f"endsolid {name}\n")
        return len(faces)
    records = np.zeros(len(faces), dtype=_RECORD)
    records["normal"] = normals
    records["vertices"] = vertices[faces]
    header = f"binary STL from {name}, units mm".encode("ascii")[:80].ljust(80, b" ")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.uint32(len(faces)).tobytes())
        fh.write(records.tobytes())
    return len(faces)


def read_stl(path: PathLike) -> np.ndarray:
    """Read a binary or ASCII STL and return its triangles as a float (M, 3, 3) array."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        count = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
        if len(data) == 84 + 50 * count:
            return np.frombuffer(data, dtype=_RECORD, count=count, offset=84)["vertices"].astype(np.float64)
    values = [line.split()[1:4] for line in data.decode("ascii").splitlines() if line.strip().startswith("vertex")]
    return np.array(values, dtype=np.float64).reshape(-1, 3, 3)
