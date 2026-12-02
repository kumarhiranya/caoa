"""SN-Indoor partial scans: generation from ShapeNetCore v2 CADs.

A port of the notebook `ShapeNetAugmentation_3DV2026.ipynb` (Minhas Kamal, 27 Feb 2025) with the same computations and
the same random draws in the same order. Per sample:

1. the CAD mesh is rotated at random about x, y and z (Euler angles in [-pi, pi]);
2. four pinhole cameras (640 x 480 px, focal length 500 px), at (x, y) = (+-0.2, 0) and (0, +-0.2) and z = 1, raycast
   it; the hit points of the four depth images are merged and duplicate points removed;
3. 4,000 of them are drawn with replacement;
4. recipe "notebook" only: the points are cropped by a random non-linear surface (the larger side is kept) and jittered
   with Gaussian noise (sigma 0.003);
5. the points are rotated back into the CAD's frame and saved as `<synset>/<model>/<i>.ply` (binary PLY, double).

The SN-Indoor files were made with recipe "cache" (steps 1-3 and 5; the notebook with its commented-out line
`final_pcd.points = ...(sampled_points)` active): they are a cache of the view sampling, and the training loader
(`caoa.data.snindoor_dataset`) crops them and adds noise (sigma 0.005) every time it loads one.

Randomness comes from a `random.Random` (`rng`) and a `np.random.RandomState` (`np_rng`). Seeded with the same value,
they reproduce the notebook's module-level `random` / `np.random` draws exactly. The original seeds nothing; here every
sample gets its own seed (`sample_seed`), so the output doesn't depend on the order or the number of workers.
"""

import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from caoa.data.snindoor_dataset import _SPLIT_PREFIX
from caoa.paths import RESOURCES

# bathtub, bed, bookshelf, cabinet, chair, sofa, table
SYNSETS = ("02808440", "02818832", "02871439", "02933112", "03001627", "04256520", "04379243")
VIEWS = ((0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2))
SAMPLE_SIZE = 4000
COUNT = 8  # samples per CAD
RECIPES = ("cache", "notebook")
CAD_FILE = "models/model_normalized.obj"


def read_mesh(path: str | os.PathLike) -> o3d.geometry.TriangleMesh:
    """The CAD as one Open3D mesh (vertices and faces only; a trimesh scene is concatenated)."""
    mesh = trimesh.load_mesh(str(path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([mesh.geometry[g] for g in mesh.geometry])
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    out.triangles = o3d.utility.Vector3iVector(mesh.faces)
    return out


def rotate_randomly(mesh: o3d.geometry.TriangleMesh, rng: random.Random) -> tuple[float, float, float]:
    angles = (rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi))
    mesh.rotate(o3d.geometry.get_rotation_matrix_from_xyz(angles), center=(0, 0, 0))
    return angles


def rotate_back(pcd: o3d.geometry.PointCloud, angles: tuple[float, float, float]) -> None:
    pcd.rotate(o3d.geometry.get_rotation_matrix_from_xyz(angles).T, center=(0, 0, 0))


def camera_parameters(film_width: int = 640, film_height: int = 480, focal_length: int = 500, x: float = 0,
                      y: float = 0, z: float = 0) -> tuple[o3d.camera.PinholeCameraIntrinsic, np.ndarray]:
    intrinsic = o3d.camera.PinholeCameraIntrinsic(film_width, film_height, focal_length, focal_length,
                                                  film_width // 2, film_height // 2)
    extrinsic = np.eye(4)
    extrinsic[:3, 3] = [x, y, z]
    return intrinsic, extrinsic


def view_point_cloud(t_mesh: o3d.t.geometry.TriangleMesh, x: float, y: float) -> o3d.geometry.PointCloud:
    """The points one camera sees: raycast depth image -> point cloud (camera at (x, y), z = 1)."""
    intrinsic, extrinsic = camera_parameters(x=x, y=y, z=1)
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        intrinsic_matrix=intrinsic.intrinsic_matrix, extrinsic_matrix=extrinsic,
        width_px=intrinsic.width, height_px=intrinsic.height)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    depth = scene.cast_rays(rays)["t_hit"].numpy()
    pcd = o3d.geometry.PointCloud.create_from_depth_image(
        depth=o3d.geometry.Image(depth), intrinsic=intrinsic, extrinsic=extrinsic)
    pcd.remove_non_finite_points()
    return pcd


def sample_from_views(mesh: o3d.geometry.TriangleMesh, np_rng: np.random.RandomState, views=VIEWS,
                      sample_size: int = SAMPLE_SIZE) -> np.ndarray:
    """`sample_size` points drawn with replacement from what the cameras at `views` see."""
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    pcd = o3d.geometry.PointCloud()
    for x, y in views:
        pcd += view_point_cloud(t_mesh, x, y)
    pcd.remove_duplicated_points()
    points = np.asarray(pcd.points)
    return points[np_rng.choice(len(points), sample_size, replace=True)]


class RandomNonlinearSurface:
    """z = m sin(a x + p) + n cos(b y + q) + u x + v y + k, through (0, 0, shift); the notebook's `RandomNonlinearPlane`."""

    def __init__(self, rng: random.Random, max_shift: float = 0.5):
        self.a = rng.random() * 10
        self.b = rng.random() * 10
        self.m = rng.random() / 2
        self.n = rng.random()
        self.p = rng.random() * 5
        self.q = rng.random() * 5
        self.u = rng.choice([-3, -2, 2, 3])
        self.v = rng.choice([-3, -2, 2, 3])
        shift = rng.uniform(-max_shift, max_shift)
        self.k = 0
        self.k = -self.f(0, 0) + shift

    def f(self, x, y):
        return self.m * np.sin(self.a * x + self.p) + self.n * np.cos(self.b * y + self.q) + self.u * x + self.v * y + self.k

    def mesh(self, x_min: float = -0.30, x_max: float = 0.30, y_min: float = -0.30,
             y_max: float = 0.30) -> o3d.geometry.TriangleMesh:
        """The surface over a 100 x 100 grid, for display."""
        X, Y = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
        rows, cols = X.shape
        idx = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]).ravel()
        triangles = np.stack([np.stack([idx, idx + 1, idx + cols], 1), np.stack([idx + 1, idx + cols + 1, idx + cols], 1)],
                             1).reshape(-1, 3)
        out = o3d.geometry.TriangleMesh()
        out.vertices = o3d.utility.Vector3dVector(np.c_[X.ravel(), Y.ravel(), self.f(X, Y).ravel()])
        out.triangles = o3d.utility.Vector3iVector(triangles)
        return out


def crop(points: np.ndarray, surface: RandomNonlinearSurface) -> np.ndarray:
    """The larger of the two sides of `surface` (the other side on a tie). Point by point, as the notebook: a vectorised
    sin / cos may differ in the last bit and flip a point that lies on the surface."""
    below, above = [], []
    for point in points:
        (below if point[2] < surface.f(point[0], point[1]) else above).append(point)
    return np.array(below) if len(below) > len(above) else np.array(above)


def add_gaussian_noise(points: np.ndarray, np_rng: np.random.RandomState, degree: float = 0.003) -> np.ndarray:
    return points + np_rng.normal(0, degree, points.shape)


def partial_scan(mesh: o3d.geometry.TriangleMesh, rng: random.Random, np_rng: np.random.RandomState,
                 recipe: str = "cache") -> o3d.geometry.PointCloud:
    """One simulated partial scan of `mesh` (not modified), in the mesh's frame."""
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {RECIPES}: {recipe}")
    mesh = o3d.geometry.TriangleMesh(mesh)
    angles = rotate_randomly(mesh, rng)
    points = sample_from_views(mesh, np_rng)
    if recipe == "notebook":
        points = add_gaussian_noise(crop(points, RandomNonlinearSurface(rng)), np_rng)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    rotate_back(pcd, angles)
    return pcd


def sample_seed(seed: int, synset: str, model_id: str, index: int) -> int:
    """32-bit seed of one sample, from the run seed and the sample's identity."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{synset}/{model_id}/{index}".encode()).digest()[:4], "little")


def sample_rngs(seed: int) -> tuple[random.Random, np.random.RandomState]:
    return random.Random(seed), np.random.RandomState(seed)


def generate_cad(shapenet_root: Path, out_root: Path, synset: str, model_id: str, count: int = COUNT, seed: int = 0,
                 recipe: str = "cache", overwrite: bool = False) -> int:
    """Writes `<out_root>/<synset>/<model_id>/{0..count-1}.ply`; returns how many files were written."""
    out_dir = Path(out_root) / synset / model_id
    todo = [i for i in range(count) if overwrite or not (out_dir / f"{i}.ply").exists()]
    if not todo:
        return 0
    mesh = read_mesh(Path(shapenet_root) / synset / model_id / CAD_FILE)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in todo:
        pcd = partial_scan(mesh, *sample_rngs(sample_seed(seed, synset, model_id, i)), recipe=recipe)
        tmp = out_dir / f"{i}.tmp.ply"  # Open3D picks the format from the extension
        if not o3d.io.write_point_cloud(str(tmp), pcd):
            raise OSError(f"could not write {tmp}")
        os.replace(tmp, out_dir / f"{i}.ply")
    return len(todo)


def split_ids() -> dict[str, dict[str, list[str]]]:
    """{synset: {"train" | "val": [model ids]}}: the CAD split of SN-Indoor (the legacy ShapeNetV2 `splits.json`,
    restricted to `SYNSETS`)."""
    with open(RESOURCES / "snindoor_splits.json") as f:
        return json.load(f)


def build_split(shapenet_root: Path, augmented_root: Path) -> tuple[dict[str, list[tuple[str, str]]], int]:
    """`aug_train_test_splits.pkl` content: per phase, (mesh, partial) path pairs under the legacy prefix the loader
    expects, in sorted model order, for the split's models that have a CAD and generated files. Also returns how many
    split models were skipped for lacking either."""
    ids = split_ids()
    out, skipped = {}, 0
    for phase in ("train", "val"):
        pairs = []
        for synset in sorted(ids):
            for model_id in sorted(ids[synset][phase]):
                aug_dir = Path(augmented_root) / synset / model_id
                if not (Path(shapenet_root) / synset / model_id).is_dir() or not aug_dir.is_dir():
                    skipped += 1
                    continue
                files = sorted((p.name for p in aug_dir.glob("*.ply") if p.stem.isdigit()), key=lambda n: int(n[:-4]))
                mesh = f"{_SPLIT_PREFIX}/{synset}/{model_id}/{CAD_FILE}"
                pairs += [(mesh, f"{_SPLIT_PREFIX}-augmented/{synset}/{model_id}/{name}") for name in files]
        out[phase] = pairs
    return out, skipped
