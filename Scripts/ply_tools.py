import argparse
import glob
import os
from pathlib import Path
import numpy as np
import open3d as o3d

import gen_io


def make_camera_pyramid_mesh(size: float = 0.05):
    """
    Creates a unit camera pyramid in camera coordinates (apex at origin, looking +Z),
    then scaled by `size`. Returns an Open3D TriangleMesh with red vertex colors.
    """
    z = size
    a = size * 0.5

    # Apex at origin, square base at z
    verts = np.array([
        [0.0,  0.0,  0.0],   # apex (lens center)
        [-a,  -a,   z],      # base corners
        [ a,  -a,   z],
        [ a,   a,   z],
        [-a,   a,   z],
    ], dtype=np.float64)

    # 4 side faces + base (2 triangles)
    tris = np.array([
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [1, 2, 3],
        [1, 3, 4],
    ], dtype=np.int32)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)

    # Per-vertex red color (Open3D expects [0..1] floats)
    colors = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (verts.shape[0], 1))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    return mesh


def apply_transform_to_mesh(mesh: o3d.geometry.TriangleMesh, R: np.ndarray, t: np.ndarray):
    """Applies world transform X_world = R_cw * X_cam + C in place"""
    V = np.asarray(mesh.vertices)
    V[:] = (R @ V.T).T + t.reshape(1, 3)
    mesh.vertices = o3d.utility.Vector3dVector(V)
    return mesh


def concatenate_mesh(src: o3d.geometry.TriangleMesh, dst: o3d.geometry.TriangleMesh):
    """Appends src into dst (verts, tris, colors) preserving indices."""
    if dst.is_empty():
        return src

    vDst = np.asarray(dst.vertices)
    tDst = np.asarray(dst.triangles)
    cDst = np.asarray(dst.vertex_colors) if dst.has_vertex_colors() else None

    vSrc = np.asarray(src.vertices)
    tSrc = np.asarray(src.triangles)
    cSrc = np.asarray(src.vertex_colors) if src.has_vertex_colors() else None

    # Index offset
    off = vDst.shape[0]
    
    v = np.vstack([vDst, vSrc])
    t = np.vstack([tDst, tSrc + off])
    c = np.vstack([cDst, cSrc])

    dst.vertices = o3d.utility.Vector3dVector(v)
    dst.triangles = o3d.utility.Vector3iVector(t)
    dst.vertex_colors = o3d.utility.Vector3dVector(c)

    return dst


def load_ply(inputPlyFilename: str) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(inputPlyFilename)
    
    if mesh.is_empty():
        raise SystemExit(f"Failed to read mesh: {inputPlyFilename}")
    
    return mesh


def write_ply_no_normals_uv(mesh: o3d.geometry.TriangleMesh, outputPlyFilename: str) -> bool:
    ok = o3d.io.write_triangle_mesh(outputPlyFilename, mesh, write_vertex_normals=False, write_triangle_uvs=False)
    
    if not ok:
        raise SystemExit(f"Failed to write: {outputPlyFilename}")
    
    return ok


def add_camera_pyramids_to_mesh(mesh: o3d.geometry.TriangleMesh, camDir: str, camSize: float = 0.05):
    # Get a list of all .cam files
    cams = sorted(glob.glob(str(Path(camDir) / "*.cam")))
    if not cams:
        raise SystemExit(f"No .cam files found in: {camDir} with pattern *.cam")
    
    camPyramid = make_camera_pyramid_mesh(camSize)
    
    for cam in cams:
        R, t, _, _, _, _, _ = gen_io.read_cam_file(cam)
        t = -R.T @ t
        R = R.T
        
        camMesh = o3d.geometry.TriangleMesh(camPyramid)
        
        apply_transform_to_mesh(camMesh, R, t)
        
        mesh = concatenate_mesh(camMesh, mesh)
        
    print(f"Added {len(cams)} camera meshes.")


def scale_mesh(mesh: o3d.geometry.TriangleMesh, factors: np.ndarray, pivot: np.ndarray):
    """Scale vertices about pivot by factors (sx,sy,sz), adjust normals properly"""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    V[:] = (V - pivot) * factors.reshape(1,3) + pivot
    
    mesh.vertices = o3d.utility.Vector3dVector(V)

    if mesh.has_vertex_normals():
        N = np.asarray(mesh.vertex_normals, dtype=np.float64)
        # For uniform scale normals unchanged, for non-uniform apply inverse transpose of scale
        if not np.allclose(factors[0], factors) :
            S_inv_T = np.diag(1.0 / factors)  # scale is diagonal, inverse-transpose == inverse
            N[:] = (S_inv_T @ N.T).T
            # renormalize
            nrm = np.linalg.norm(N, axis=1, keepdims=True)
            nrm[nrm == 0] = 1.0
            N[:] = N / nrm
        # write back (even for uniform, keep them normalized)
        mesh.vertex_normals = o3d.utility.Vector3dVector(N)


def get_mesh_center(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    return np.asarray(mesh.vertices).mean(axis=0)


def color_mesh(mesh: o3d.geometry.TriangleMesh, color: np.ndarray):
    # Normalize color
    colorN = color / 255.
    
    # Get vertex count
    n = np.asarray(mesh.vertices).shape[0]
    
    # Apply color
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.tile(color, (n, 1)))