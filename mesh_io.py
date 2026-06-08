import numpy as np
from typing import Tuple, Union
import h5py
import open3d as o3d
from skimage import measure
from scipy import ndimage


def hdf5_to_mesh(hdf5_filepath, dataset_name, smooth_iters=10, cluster_voxel_size=0.005):
    with h5py.File(hdf5_filepath, 'r') as f:
        flat_array = f[dataset_name][:]

    dim = round(flat_array.size ** (1 / 3))
    voxel_grid = flat_array.reshape((dim, dim, dim))

    voxel_grid = np.pad(ndimage.binary_fill_holes(voxel_grid > 0),pad_width=1, mode='constant',).astype(np.float32)

    verts, faces, *_ = measure.marching_cubes(voxel_grid, level=0.5)
    verts = (verts - 1.0) / dim

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),o3d.utility.Vector3iVector(faces.astype(np.int32)),)

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()

    if smooth_iters > 0:
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=smooth_iters)

    mesh.compute_vertex_normals()

    verts_np = np.asarray(mesh.vertices)
    if len(verts_np):
        top_idx = np.argmax(verts_np[:, 2])
        if np.asarray(mesh.vertex_normals)[top_idx, 2] < 0:
            mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, ::-1])
            mesh.compute_vertex_normals()

    mesh.merge_close_vertices(cluster_voxel_size)
    mesh = mesh.simplify_vertex_clustering(voxel_size=cluster_voxel_size, contraction=o3d.geometry.SimplificationContraction.Average,)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)


def load(filename):
    with h5py.File(filename, 'r') as f:
        return np.array(f['verts']), np.array(f['faces'])


def load_first_region(filename):
    with h5py.File(filename, 'r') as f:
        bubbles = f['bubbles']
        keys = sorted(bubbles.keys())
        if not keys:
            raise ValueError(f'no regions in {filename}')
        best_key = max(keys, key=lambda k: bubbles[k]['vertices'].shape[0])
        g = bubbles[best_key]
        verts = np.array(g['vertices'], dtype=np.float64)
        faces = np.array(g['faces'], dtype=np.int64)
    return verts, faces


def load_regions(filename):
    regions = []
    with h5py.File(filename, 'r') as f:
        bubbles = f['bubbles']
        for key in sorted(bubbles.keys()):
            g = bubbles[key]
            verts = np.array(g['vertices'], dtype=np.float64)
            faces = np.array(g['faces'], dtype=np.int64)
            regions.append((key, verts, faces))
    return regions


def make_spherical_bubble(
    radius: float = 1.0,
    center: Union[Tuple[float, float, float], np.ndarray] = (0.0, 0.0, 0.0),
    subdivisions: int = 4,) -> Tuple[np.ndarray, np.ndarray]:
    mesh = o3d.geometry.TriangleMesh.create_icosahedron()
    for _ in range(subdivisions):
        mesh = mesh.subdivide_midpoint(number_of_iterations=1)
        v = np.asarray(mesh.vertices, dtype=np.float64)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        mesh.vertices = o3d.utility.Vector3dVector(v / np.maximum(n, 1e-15))

    verts = np.asarray(mesh.vertices, dtype=np.float64) * float(radius)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    verts = verts + c
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    return verts, faces
