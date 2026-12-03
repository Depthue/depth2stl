from collections import Counter

import numpy as np
import pytest
from PIL import Image

from depth2stl import heightmap_to_mesh, load_heightmap, prepare, read_stl, write_stl
from depth2stl.cli import main


def dome(rows, cols):
    """A smooth bump from 0 at the corners to 1 in the middle."""
    y, x = np.mgrid[0:rows, 0:cols]
    r = np.hypot((x - (cols - 1) / 2) / (cols / 2), (y - (rows - 1) / 2) / (rows / 2))
    return np.clip(1 - r, 0, 1) / np.clip(1 - r, 0, 1).max()


def save_png(path, height, bits):
    top = 65535 if bits == 16 else 255
    data = np.round(np.clip(height, 0, 1) * top).astype(np.uint16 if bits == 16 else np.uint8)
    image = Image.fromarray(data)
    if bits == 16 and image.mode != "I;16":
        image = image.convert("I;16")
    image.save(path)
    return path


def check_closed(faces):
    """Every edge in exactly two triangles, walked once in each direction."""
    directed = Counter()
    for a, b, c in faces.tolist():
        directed.update([(a, b), (b, c), (c, a)])
    assert all(n == 1 for n in directed.values()), "an edge is walked twice in the same direction"
    for (a, b) in directed:
        assert (b, a) in directed, f"edge {a}-{b} has only one triangle"
    undirected = Counter(tuple(sorted(e)) for e in directed)
    assert set(undirected.values()) == {2}


def signed_volume(triangles):
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6)


@pytest.mark.parametrize("shape", [(2, 2), (3, 5), (40, 40), (37, 64)])
def test_watertight_and_outward(shape):
    vertices, faces = heightmap_to_mesh(dome(*shape), width=50, base=2, relief=3)
    check_closed(faces)
    rows, cols = shape
    ring = 2 * (rows - 1) + 2 * (cols - 1)
    assert len(faces) == 2 * (rows - 1) * (cols - 1) + 3 * ring
    # Closed, consistently wound and outward: the signed volume is positive.
    assert signed_volume(vertices[faces]) > 0


def test_flat_map_volume_is_exact():
    vertices, faces = heightmap_to_mesh(np.full((20, 30), 0.5), width=60, base=2, relief=4)
    depth = 60 * 19 / 29
    assert signed_volume(vertices[faces]) == pytest.approx(60 * depth * (2 + 0.5 * 4))


def test_bounding_box_matches_settings(tmp_path):
    height = dome(64, 64)
    vertices, faces = heightmap_to_mesh(height, width=100, base=2, relief=3)
    path = tmp_path / "out.stl"
    write_stl(path, vertices, faces)
    triangles = read_stl(path)
    points = triangles.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    assert low == pytest.approx([0, 0, 0], abs=1e-4)
    assert high == pytest.approx([100, 100, 5], abs=1e-4)
    assert len(triangles) == len(faces)


def test_ascii_matches_binary(tmp_path):
    vertices, faces = heightmap_to_mesh(dome(8, 12), width=30, base=1, relief=2)
    write_stl(tmp_path / "b.stl", vertices, faces)
    write_stl(tmp_path / "a.stl", vertices, faces, ascii=True)
    assert (tmp_path / "a.stl").read_text().startswith("solid ")
    assert read_stl(tmp_path / "a.stl") == pytest.approx(read_stl(tmp_path / "b.stl"), abs=1e-4)


def test_normals_in_file_point_outward(tmp_path):
    vertices, faces = heightmap_to_mesh(np.zeros((4, 4)), width=10, base=1, relief=1)
    path = tmp_path / "flat.stl"
    write_stl(path, vertices, faces)
    data = path.read_bytes()
    records = np.frombuffer(data, dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")], offset=84)
    centre = vertices.mean(axis=0)
    centroids = records["v"].mean(axis=1)
    # A flat map is a box, so every outward normal points away from the middle.
    assert np.all(np.einsum("ij,ij->i", records["n"], centroids - centre) > 0)


def test_non_square_keeps_aspect():
    vertices, _ = heightmap_to_mesh(dome(60, 120), width=120, base=2, relief=3)
    size = vertices.max(axis=0) - vertices.min(axis=0)
    assert size[0] == pytest.approx(120)
    assert size[1] == pytest.approx(120 * 59 / 119)
    assert size[1] / size[0] == pytest.approx(59 / 119)


def test_sixteen_bit_keeps_more_heights(tmp_path):
    ramp = np.tile(np.linspace(0, 1, 2048), (4, 1))
    eight = load_heightmap(save_png(tmp_path / "ramp8.png", ramp, 8))
    sixteen = load_heightmap(save_png(tmp_path / "ramp16.png", ramp, 16))
    assert Image.open(tmp_path / "ramp16.png").mode in ("I;16", "I")
    z8 = heightmap_to_mesh(eight, width=100, base=2, relief=3)[0][:, 2]
    z16 = heightmap_to_mesh(sixteen, width=100, base=2, relief=3)[0][:, 2]
    assert len(np.unique(z8)) <= 257  # 256 gray levels plus the floor
    assert len(np.unique(z16)) > 2000
    assert sixteen.max() == 1.0 and eight.max() == 1.0


def test_reads_16_bit_tiff(tmp_path):
    ramp = np.tile(np.linspace(0, 1, 1000), (3, 1))
    path = tmp_path / "ramp16.tif"
    Image.fromarray(np.round(ramp * 65535).astype(np.uint16)).save(path)
    height = load_heightmap(path)
    assert height.shape == (3, 1000)
    assert height.min() == 0.0 and height.max() == 1.0
    assert len(np.unique(height)) == 1000


def test_invert_swaps_raised_and_deep():
    ramp = np.tile(np.linspace(0, 1, 10), (3, 1))
    normal = heightmap_to_mesh(ramp, width=9, base=2, relief=3)[0]
    inverted = heightmap_to_mesh(prepare(ramp, invert=True), width=9, base=2, relief=3)[0]
    top = 3 * 10  # top-surface vertices come first, row by row
    assert normal[:top][0, 2] == pytest.approx(2) and normal[:top][9, 2] == pytest.approx(5)
    assert inverted[:top][0, 2] == pytest.approx(5) and inverted[:top][9, 2] == pytest.approx(2)


def test_prepare_max_side_and_smooth():
    height = dome(300, 200)
    small = prepare(height, max_side=100)
    assert small.shape == (100, 67)
    noisy = np.random.default_rng(1).random((50, 50))
    assert prepare(noisy, smooth=2).std() < noisy.std() / 3


def test_image_top_row_is_far_edge():
    height = np.zeros((5, 5))
    height[0, :] = 1  # a raised strip along the image's top row
    vertices, _ = heightmap_to_mesh(height, width=4, base=1, relief=1)
    raised = vertices[: 25][vertices[: 25, 2] > 1.5]
    assert np.all(raised[:, 1] == pytest.approx(4))


def test_rejects_bad_settings():
    with pytest.raises(ValueError):
        heightmap_to_mesh(np.zeros((1, 5)))
    with pytest.raises(ValueError):
        heightmap_to_mesh(np.zeros((5, 5)), base=0)
    with pytest.raises(ValueError):
        heightmap_to_mesh(np.zeros((5, 5)), relief=-1)


def test_cli_end_to_end(tmp_path, capsys):
    source = save_png(tmp_path / "depth.png", dome(90, 120), 16)
    out = tmp_path / "relief.stl"
    code = main([str(source), str(out), "--width", "80", "--base", "1.5", "--relief", "2.5", "--smooth", "1", "--max-side", "60"])
    assert code == 0
    triangles = read_stl(out)
    points = triangles.reshape(-1, 3)
    size = points.max(axis=0) - points.min(axis=0)
    assert size[0] == pytest.approx(80, abs=1e-3)
    assert size[2] <= 4.0 + 1e-3
    assert "triangles" in capsys.readouterr().out
    # the written file is closed too: rebuild the indices from the coordinates
    _, inverse = np.unique(np.round(points, 4), axis=0, return_inverse=True)
    check_closed(inverse.reshape(-1, 3))


def test_cli_reports_errors(tmp_path, capsys):
    assert main([str(tmp_path / "missing.png"), str(tmp_path / "x.stl")]) == 1
    assert "depth2stl:" in capsys.readouterr().err
