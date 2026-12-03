"""depth2stl: grayscale depth map to watertight STL relief.

    from depth2stl import load_heightmap, prepare, heightmap_to_mesh, write_stl

    height = prepare(load_heightmap("photo-depth.png"), smooth=1)
    vertices, faces = heightmap_to_mesh(height, width=100, base=2, relief=3)
    write_stl("relief.stl", vertices, faces)
"""
__version__ = "0.1.0"

from .mesh import heightmap_to_mesh, load_heightmap, prepare
from .stl import face_normals, read_stl, write_stl

__all__ = ["heightmap_to_mesh", "load_heightmap", "prepare", "write_stl", "read_stl", "face_normals", "__version__"]
