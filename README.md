# depth2stl

Turn a grayscale depth map into a watertight STL relief. White is raised, black is deep. Use it for 3D printed reliefs, CNC relief carving and laser work.

| Photo | Depth map | STL made by depth2stl (render) |
| --- | --- | --- |
| <img src="docs/lion-photo.jpg" width="240" alt="Photo of a cast lion head sculpture"> | <img src="docs/lion-depth.png" width="240" alt="Grayscale depth map of the lion head, white is near"> | <img src="docs/lion-render.png" width="300" alt="Render of the STL relief made from the depth map"> |

The right image is a render of the STL file, drawn with matplotlib by [`docs/render.py`](docs/render.py). It is not a photo of a print.

## What it does

- Reads an 8 or 16-bit grayscale PNG or TIFF. A 16-bit map keeps all of its 65,536 levels. Color images are converted to grayscale first.
- Writes a binary STL in millimetres, or ASCII with `--ascii`: a top surface with one vertex per pixel, four walls and a flat bottom.
- The mesh is a closed solid. Every edge is shared by exactly two triangles, the winding is consistent, and the normals point outward.
- Black sits at the base and white at base plus relief. `--width` sets the X size, and the Y size follows the image's aspect ratio.

## Install

Not on PyPI yet. Install from this repository:

```
git clone https://github.com/Depthue/depth2stl
cd depth2stl
pip install .
```

Python 3.9 or newer. The only dependencies are numpy and Pillow.

## Usage

```
depth2stl photo-depth.png out.stl --width 100 --base 2 --relief 3
```

| Option | Default | What it does |
| --- | --- | --- |
| `--width` | 100 | Width of the relief in mm. The depth follows the image's aspect. |
| `--base` | 2 | Solid thickness under the lowest point, in mm. |
| `--relief` | 3 | Height of white above black, in mm. |
| `--invert` | off | Make black raised and white deep. |
| `--smooth` | 0 | Blur radius in pixels before meshing. 1 softens the steps of an 8-bit map. |
| `--max-side` | 1024 | Shrink the map so its longer side has at most this many pixels. 0 for no limit. |
| `--ascii` | off | Write an ASCII STL instead of binary. |

File size grows with the pixel count. A 1024 by 1024 map makes about 2.1 million triangles, a binary STL of about 105 MB. `--max-side 512` gives about a quarter of that.

The example above:

```
depth2stl docs/lion-depth.png lion.stl --width 100 --base 2 --relief 6 --smooth 1
```

### From Python

```python
from depth2stl import load_heightmap, prepare, heightmap_to_mesh, write_stl

height = load_heightmap("photo-depth.png")       # floats from 0 (black) to 1 (white)
height = prepare(height, smooth=1, max_side=512)  # optional: invert, smooth, shrink
vertices, faces = heightmap_to_mesh(height, width=100, base=2, relief=3)
write_stl("relief.stl", vertices, faces)
```

`heightmap_to_mesh` takes any 2D numpy array of values from 0 to 1, so a depth map from your own model works without saving it first. It returns the vertices in millimetres and the triangles as index triples.

## Making the depth map

depth2stl needs a grayscale depth map where white is near. Two ways to make one from a photo:

- **Free, in your browser:** the [Depthue depth map generator](https://depthue.com/tools/depth-map-generator/) runs Depth Anything V2 in the browser. Nothing is uploaded. It downloads an 8-bit grayscale PNG. Use `--smooth 1` on 8-bit maps.
- **Offline, 16-bit:** [DepthGen Pro](https://depthue.com/products/depthgen-pro/) is a desktop app for Windows and macOS that runs offline and exports 16-bit PNG depth maps.

The example depth map was made with Depth Anything V2 Small, the model the free generator runs, from a [photo by Markus Winkler on Pexels](https://www.pexels.com/photo/a-decorative-sculpture-of-a-lion-s-head-12506732/).

## How the mesh is built

- One vertex sits on each pixel centre. Each square of four pixels becomes two triangles.
- The walls join the border of the surface to a copy of it at z = 0.
- The bottom is a fan of triangles from its centre to the border, which keeps the file small.

The tests check every one of these: each edge in exactly two triangles and walked once in each direction, a positive volume, the exact bounding box, the aspect of a non-square image, more distinct heights from 16-bit input than from 8-bit, and invert.

```
pip install ".[test]"
pytest
```

## License

MIT. Copyright (c) 2026 Depthue. Made by [Depthue](https://depthue.com).
