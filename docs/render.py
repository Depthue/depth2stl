"""Make docs/lion.stl with the depth2stl command and render it to docs/lion-render.png.

    pip install ".[docs]"
    python docs/render.py

The picture in the README is this render of the STL file, shaded with matplotlib. It is not a photo.
"""
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from depth2stl import face_normals, read_stl  # noqa: E402

DOCS = Path(__file__).parent
DEPTH = DOCS / "lion-depth.png"
STL = DOCS / "lion.stl"
PNG = DOCS / "lion-render.png"

# The same command the README shows, with a coarser mesh so the render stays quick.
command = [sys.executable, "-m", "depth2stl", str(DEPTH), str(STL), "--width", "100", "--base", "2", "--relief", "6", "--smooth", "1", "--max-side", "240"]
subprocess.run(command, check=True)

triangles = read_stl(STL)
v = triangles.reshape(-1, 3)
normals = face_normals(v, np.arange(len(v)).reshape(-1, 3))

ELEV, AZIM = 52, -100
# matplotlib paints polygons back to front by their average depth, which goes wrong for long
# triangles, so draw only the triangles that face the camera (back-face culling).
e, a = np.radians(ELEV), np.radians(AZIM)
to_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
visible = normals @ to_camera > 0
triangles, normals = triangles[visible], normals[visible]

# Lambert shading from a low light at the upper left, so the relief reads, on a clay colour.
light = np.array([-0.75, 0.45, 0.5])
light /= np.linalg.norm(light)
shade = 0.12 + 0.88 * np.clip(normals @ light, 0, 1)
clay = np.array([0.86, 0.82, 0.76])
colors = np.clip(shade[:, None] * clay, 0, 1)

fig = plt.figure(figsize=(7, 7), dpi=110)
ax = fig.add_subplot(projection="3d")
ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors="none", linewidths=0, antialiased=False))
low, high = v.min(axis=0), v.max(axis=0)
ax.set_xlim(low[0], high[0])
ax.set_ylim(low[1], high[1])
ax.set_zlim(low[2], high[2])
ax.set_box_aspect(high - low)
ax.set_proj_type("ortho")
ax.view_init(elev=ELEV, azim=AZIM)
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
fig.savefig(PNG, facecolor="white", bbox_inches="tight", pad_inches=0.05)
print(f"{PNG}: render of {STL.name}, {visible.sum():,} of {len(visible):,} triangles face the camera")
