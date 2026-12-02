"""SN-Indoor generation: the port against the original notebook code (tests/snindoor_ref.py), draw for draw."""

import pickle
import random
import types
from pathlib import Path

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
trimesh = pytest.importorskip("trimesh")

from caoa.data import snindoor_generation as gen  # noqa: E402
from caoa.paths import load_paths  # noqa: E402

REF_FILE = Path(__file__).with_name("snindoor_ref.py")
NOISY_LINE = "    final_pcd.points = o3d.utility.Vector3dVector(noisy_cropped_sampled_points)\n"
CACHE_LINE = "    # final_pcd.points = o3d.utility.Vector3dVector(sampled_points)\n"


def cache_variant_source(src: str) -> str:
    """The notebook with its commented-out line `final_pcd.points = ...(sampled_points)` active: how the SN-Indoor files
    were made. The crop and noise are still computed, after the sampling, and then discarded."""
    assert src.count(NOISY_LINE + CACHE_LINE) == 1
    return src.replace(CACHE_LINE, CACHE_LINE.replace("# ", "", 1))


def load_ref(variant: str) -> types.ModuleType:
    src = REF_FILE.read_text()
    module = types.ModuleType(f"snindoor_ref_{variant}")
    exec(compile(src if variant == "notebook" else cache_variant_source(src), str(REF_FILE), "exec"), module.__dict__)
    return module


REFS = {recipe: load_ref(recipe) for recipe in gen.RECIPES}
PATHS = load_paths()
needs_shapenet = pytest.mark.skipif(not (PATHS.shapenet / "03001627").is_dir(), reason="ShapeNetCore v2 not available")
needs_snindoor = pytest.mark.skipif(not (PATHS.shapenet.parent / "ShapeNetV2-augmented").is_dir(),
                                    reason="SN-Indoor partials not available")


def ref_sample(recipe: str, mesh, seed: int) -> np.ndarray:
    random.seed(seed)
    np.random.seed(seed)
    return np.asarray(REFS[recipe].simulate_real_life_occlusion_and_noise(o3d.geometry.TriangleMesh(mesh)).points)


def port_sample(recipe: str, mesh, seed: int) -> np.ndarray:
    return np.asarray(gen.partial_scan(mesh, *gen.sample_rngs(seed), recipe=recipe).points)


@pytest.fixture(scope="module")
def synthetic_obj(tmp_path_factory) -> Path:
    """A small non-convex mesh, as an .obj like the ShapeNet files."""
    body = trimesh.creation.box(extents=(0.5, 0.3, 0.4))
    leg = trimesh.creation.cylinder(radius=0.05, height=0.4)
    leg.apply_translation((0.15, -0.3, 0.1))
    path = tmp_path_factory.mktemp("mesh") / "model_normalized.obj"
    trimesh.util.concatenate([body, leg, trimesh.creation.icosphere(radius=0.12).apply_translation((-0.2, 0.2, 0.2))]
                             ).export(path)
    return path


def test_read_mesh(synthetic_obj):
    ref, port = REFS["notebook"].read_scene_mesh(str(synthetic_obj)), gen.read_mesh(synthetic_obj)
    assert np.array_equal(np.asarray(ref.vertices), np.asarray(port.vertices))
    assert np.array_equal(np.asarray(ref.triangles), np.asarray(port.triangles))


@pytest.mark.parametrize("recipe", gen.RECIPES)
@pytest.mark.parametrize("seed", [0, 1, 12345, 2**32 - 1])
def test_partial_scan_matches_notebook(synthetic_obj, recipe, seed):
    mesh = gen.read_mesh(synthetic_obj)
    ref, port = ref_sample(recipe, mesh, seed), port_sample(recipe, mesh, seed)
    assert ref.shape == port.shape and np.array_equal(ref, port)
    if recipe == "cache":
        assert len(port) == gen.SAMPLE_SIZE


@pytest.mark.parametrize("seed", range(5))
def test_surface_and_crop_match_notebook(seed):
    random.seed(seed)
    ref_surface = REFS["notebook"].RandomNonlinearPlane()
    surface = gen.RandomNonlinearSurface(random.Random(seed))
    assert vars(ref_surface) == vars(surface)
    ref_mesh, mesh = ref_surface.generate_graph(), surface.mesh()
    assert np.array_equal(np.asarray(ref_mesh.vertices), np.asarray(mesh.vertices))
    assert np.array_equal(np.asarray(ref_mesh.triangles), np.asarray(mesh.triangles))
    points = np.random.default_rng(seed).uniform(-0.5, 0.5, (2000, 3))
    assert np.array_equal(REFS["notebook"].crop_points(points, ref_surface), gen.crop(points, surface))


def test_generate_cad_resumes_identically(synthetic_obj, tmp_path):
    """Per-sample seeds: a regenerated file equals the first one, whatever else was generated before it."""
    root = tmp_path / "ShapeNetV2"
    (root / "00000000" / "m").mkdir(parents=True)
    (root / "00000000" / "m" / "models").symlink_to(synthetic_obj.parent, target_is_directory=True)
    out = tmp_path / "ShapeNetV2-augmented"
    assert gen.generate_cad(root, out, "00000000", "m", count=3, seed=7) == 3
    first = [(out / "00000000" / "m" / f"{i}.ply").read_bytes() for i in range(3)]
    (out / "00000000" / "m" / "1.ply").unlink()
    assert gen.generate_cad(root, out, "00000000", "m", count=3, seed=7) == 1
    assert [(out / "00000000" / "m" / f"{i}.ply").read_bytes() for i in range(3)] == first
    mesh = gen.read_mesh(synthetic_obj)
    pcd = o3d.io.read_point_cloud(str(out / "00000000" / "m" / "2.ply"))
    assert np.array_equal(np.asarray(pcd.points), ref_sample("cache", mesh, gen.sample_seed(7, "00000000", "m", 2)))


@needs_shapenet
@pytest.mark.parametrize("recipe", gen.RECIPES)
def test_shapenet_cads_match_notebook(recipe):
    """The first CAD of each SN-Indoor synset, one sample each."""
    keys = [(s, sorted(p.name for p in (PATHS.shapenet / s).iterdir() if p.is_dir())[0]) for s in gen.SYNSETS]
    for synset, model_id in keys:
        obj = PATHS.shapenet / synset / model_id / gen.CAD_FILE
        ref_mesh, mesh = REFS[recipe].read_scene_mesh(str(obj)), gen.read_mesh(obj)
        seed = gen.sample_seed(0, synset, model_id, 0)
        assert np.array_equal(ref_sample(recipe, ref_mesh, seed), port_sample(recipe, mesh, seed)), (synset, model_id)


@needs_snindoor
def test_split_matches_existing_file():
    with open(PATHS.shapenet / "aug_train_test_splits.pkl", "rb") as f:
        existing = pickle.load(f)
    split, skipped = gen.build_split(PATHS.shapenet, PATHS.shapenet.parent / "ShapeNetV2-augmented")
    assert skipped == 0 and split == existing
