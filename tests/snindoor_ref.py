# Original SN-Indoor generation code, for parity tests: the code cell of ShapeNetAugmentation_3DV2026.ipynb
# (Minhas Kamal, 27 Feb 2025; a Colab notebook), copied verbatim. Only the cell's last line, the demo call
# `augment_files("/content", "obj")`, is left out. The notebook's other cells are demos and are not needed.
#
# This code never seeds `random` or `np.random`. Seed both before a call to make its output reproducible.
# The SN-Indoor files were made with the line `final_pcd.points = o3d.utility.Vector3dVector(sampled_points)` (commented
# out below) active, i.e. without the crop and noise, which the training loader adds at load time instead.
# tests/test_snindoor_generation.py applies that swap to this source with `cache_variant_source()`.

"""
Minhas Kamal 27-Feb-25
"""

import numpy as np
import open3d as o3d
import math
import random
import os
import trimesh
from tqdm import tqdm
import matplotlib.pyplot as plt
# import multiprocessing as mp


# todo: o3d.pybind.geometry vs o3d.t.geometry o3d.geometry
def randomly_rotate_mesh(mesh: o3d.geometry.TriangleMesh): #-> tuple[float, float, float]:

    Rx = random.uniform(-math.pi, math.pi)
    Ry = random.uniform(-math.pi, math.pi)
    Rz = random.uniform(-math.pi, math.pi)
    R = o3d.pybind.geometry.get_rotation_matrix_from_xyz((Rx, Ry, Rz))
    mesh.rotate(R, center=(0, 0, 0))
    return (Rx, Ry, Rz)


def inv_rotate_point_cloud(
        pcd: o3d.geometry.PointCloud, Rx: float, Ry: float, Rz: float) -> None:

    # angles are in radian
    R = o3d.pybind.geometry.get_rotation_matrix_from_xyz((Rx, Ry, Rz))
    pcd.rotate(R.T, center=(0, 0, 0))
    return


def create_camera_parameters(
        film_width: int = 640, film_height: int = 480, focal_length: int = 500,
        x: int = 0, y: int = 0, z: int = 0): # -> tuple[o3d.camera.PinholeCameraIntrinsic, np.ndarray]:

    camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
        film_width, film_height, focal_length, focal_length,
        film_width // 2, film_height // 2
    )
    # print(camera_intrinsic.intrinsic_matrix)

    camera_extrinsic = np.eye(4)
    camera_extrinsic[:3, 3] = [x, y, z]
    # print(camera_extrinsic)

    return (camera_intrinsic, camera_extrinsic)


def sample_point_cloud_from_view_point(
        t_mesh: o3d.t.geometry.TriangleMesh, x: int, y: int) -> o3d.geometry.PointCloud:

    # z=1 to position the camera in front of the mesh
    camera_intrinsic, camera_extrinsic = create_camera_parameters(x=x, y=y, z=1)

    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        intrinsic_matrix=camera_intrinsic.intrinsic_matrix,
        extrinsic_matrix=camera_extrinsic,
        width_px=camera_intrinsic.width,
        height_px=camera_intrinsic.height
    )

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    depth_map = scene.cast_rays(rays)
    # plt.imshow(depth_map['t_hit'].numpy())

    pcd = o3d.geometry.PointCloud.create_from_depth_image(
        depth = o3d.geometry.Image(depth_map['t_hit'].numpy()),
        intrinsic = camera_intrinsic,
        extrinsic = camera_extrinsic
    )
    pcd.remove_non_finite_points()

    return pcd


def sample_point_cloud_from_view_points(
        mesh: o3d.geometry.TriangleMesh, x_y_list, #: list[(int, int)],
        sample_size: int = 4000) -> np.ndarray:

    # converting to o3d.t.geometry also supports gpu based computation
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)

    pcd = o3d.geometry.PointCloud()
    for x, y in x_y_list:
        pcd += sample_point_cloud_from_view_point(t_mesh, x, y)

    pcd.remove_duplicated_points()

    points = np.asarray(pcd.points)
    indices = np.random.choice(len(points), sample_size, replace=True)

    return points[indices]


class RandomNonlinearPlane:
    def __init__(self, max_shift: float = 0.5) -> None:
        self.a = random.random() * 10
        self.b = random.random() * 10
        self.m = random.random() / 2
        self.n = random.random()
        self.p = random.random() * 5
        self.q = random.random() * 5
        self.u = random.choice([-3, -2, 2, 3])
        self.v = random.choice([-3, -2, 2, 3])
        self.k = 0
        self._calc_k(max_shift)
        return

    def _calc_k(self, max_shift: float) -> None:
        shift = random.uniform(-max_shift, max_shift)
        self.k = 0
        self.k = - self.f(0, 0) + shift
        return

    def f(self, x: float, y: float) -> float:
        return self.m * np.sin(self.a*x + self.p) + \
               self.n * np.cos(self.b*y + self.q) + \
               self.u*x + self.v*y + self.k

    def generate_graph(
            self, x_min = -0.30, x_max = 0.30, y_min = -0.30, y_max = 0.30) -> o3d.geometry.TriangleMesh:
        # Generate grid points
        x = np.linspace(x_min, x_max, 100)
        y = np.linspace(y_min, y_max, 100)
        X, Y = np.meshgrid(x, y)
        Z = self.f(X, Y)

        # Flatten arrays for Open3D
        vertices = np.c_[X.ravel(), Y.ravel(), Z.ravel()]

        # Create triangles (mesh faces)
        triangles = []
        rows, cols = X.shape
        for i in range(rows - 1):
            for j in range(cols - 1):
                idx = i * cols + j
                triangles.append([idx, idx + 1, idx + cols])
                triangles.append([idx + 1, idx + cols + 1, idx + cols])

        # Convert to Open3D mesh
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        # mesh.compute_vertex_normals()  # Compute normals for shading
        return mesh


def crop_points(points: np.ndarray, plane: RandomNonlinearPlane) -> np.ndarray:

    cropped_points_1 = []
    cropped_points_2 = []
    for point in points:
        if point[2] < plane.f(point[0], point[1]):
            cropped_points_1.append(point)
        else:
            cropped_points_2.append(point)

    if len(cropped_points_1) > len(cropped_points_2):
        return np.array(cropped_points_1)
    else:
        return np.array(cropped_points_2)


def add_gaussian_noise(points: np.ndarray, degree: float = 0.003) -> np.ndarray:

    noise = np.random.normal(0, degree, points.shape)
    return points + noise


def translate_to_center(pcd: o3d.geometry.PointCloud) -> None:

    center = pcd.get_center()
    pcd.translate(-center)
    return


def simulate_real_life_occlusion_and_noise(
        mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.PointCloud:

    # TODO: rotate the camera -> no need to reverse rotate and more efficient
    # simulate different camera angles
    Rx, Ry, Rz = randomly_rotate_mesh(mesh)

    # simulate occlusion and pcd irregularity caused by camera position and angle
    sampled_points = sample_point_cloud_from_view_points(
            mesh, [(0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2)])

    # simulate occlusion caused by neighboring objects
    cropping_plane = RandomNonlinearPlane()
    cropped_sampled_points = crop_points(sampled_points, cropping_plane)

    # simulate noise caused by sensor
    noisy_cropped_sampled_points = add_gaussian_noise(cropped_sampled_points)

    # convert back to point cloud
    final_pcd = o3d.geometry.PointCloud()
    final_pcd.points = o3d.utility.Vector3dVector(noisy_cropped_sampled_points)
    # final_pcd.points = o3d.utility.Vector3dVector(sampled_points)

    # TODO: rotate the camera -> no need to reverse rotate and more efficient
    # rotate back the point cloud to match the source mesh
    inv_rotate_point_cloud(final_pcd, Rx, Ry, Rz)

    # TODO: Do not translate here as the original mesh is required to be translated as well
    # removes any information related to the original mesh size
    # translate_to_center(inv_pcd)

    # TODO: remove disjoint point clusters to simulate segmentation algorithm (k-means clustering)
    # TODO: remove small chunks of points from any surface to simulate segmentation algorithm
    # TODO: simulate noise coming from parts of neighboring objects (randomly add noise to the input mesh)
    # TODO: simulate artifacts caused by surface smoothing algorithm
    # TODO: remove sparse point from the pcd

    return final_pcd


def read_scene_mesh(path: str) -> o3d.geometry.TriangleMesh():
    trimesh_mesh = trimesh.load_mesh(path, force='mesh')
    # trimesh_mesh.show()

    if isinstance(trimesh_mesh, trimesh.Scene):
        mesh_list = []
        for g in trimesh_mesh.geometry:
            mesh_list.append(trimesh_mesh.geometry[g])
            # print("concatenating from scene mesh")
        trimesh_mesh = trimesh.util.concatenate(mesh_list)

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(trimesh_mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(trimesh_mesh.faces)
    # o3d_mesh = trimesh_mesh.as_open3d
    # o3d.visualization.draw_plotly([o3d_mesh])

    return o3d_mesh


def augment_mesh(in_file_path: str, out_dir_path: str, out_count: int = 8) -> None:
    # mesh = o3d.io.read_triangle_mesh(in_file_path)
    mesh = read_scene_mesh(in_file_path)

    os.makedirs(out_dir_path, exist_ok=True)
    for i in range(out_count):
        pcd = simulate_real_life_occlusion_and_noise(o3d.geometry.TriangleMesh(mesh))

        augmented_mesh_path = os.path.join(out_dir_path, f"{i}.ply")
        # augmented_mesh_path = out_dir_path + ".ply"
        o3d.io.write_point_cloud(augmented_mesh_path, pcd)
        # print(f"augmented: {augmented_mesh_path}")

    return


def create_in_out_file_list_for_shapenet(
        root_in_dir: str,
        model_object_path: str = "models/model_normalized.obj"): # -> tuple[list[str], list[str]]:

    root_out_dir = root_in_dir + "-augmented"

    class_category_list = [f for f in os.listdir(root_in_dir)
                          if os.path.isdir(os.path.join(root_in_dir, f)) and not f.startswith(".")]
    class_category_list.sort()
    # print(class_categories)

    cad_path_list, augmented_cad_dir_path_list = [], []
    for class_category in class_category_list:
        class_category_dir = os.path.join(root_in_dir, class_category)
        cad_id_list = [f for f in os.listdir(class_category_dir)
                        if os.path.isdir(os.path.join(class_category_dir, f)) and not f.startswith(".")]
        cad_id_list.sort()
        # print(cad_id_list)

        for cad_id in cad_id_list:
            cad_path = os.path.join(
                class_category_dir, cad_id, model_object_path)
            augmented_cad_dir_path = os.path.join(
                root_out_dir, class_category, cad_id)
            # augmented_cad_dir_path = os.path.join(os.path.dirname(cad_path), out_dir)

            cad_path_list.append(cad_path)
            augmented_cad_dir_path_list.append(augmented_cad_dir_path)

    return (cad_path_list, augmented_cad_dir_path_list)


def augment_shapenet_dataset(
        root_dir: str, thread_count: int = 4) -> None:

    in_path_list, out_path_list = create_in_out_file_list_for_shapenet(root_dir)

    for ip, op in tqdm(list(zip(in_path_list, out_path_list))):
        augment_mesh(ip, op)

    # print(f"START: thread count- {thread_count}")
    # pool = mp.Pool(processes=thread_count)
    # pool.starmap(augment_cad, list(zip(in_path_list, out_path_list)))
    # pool.close()
    # pool.join()
    # print(f"FINISH")

    return

def augment_files(root_dir: str, extension: str):
    file_list = [f for f in os.listdir(root_dir)
                if os.path.isfile(os.path.join(root_dir, f))
                    and f.endswith(extension)
                    and not f.startswith(".")]

    for file in file_list:
        file_path = os.path.join(root_dir, file)
        augment_mesh(file_path, file_path)


# augment_shapenet_dataset(root_dir="/home/mmlab/data/hiranya/3D Datasets/ShapeNetV2", thread_count=16)
