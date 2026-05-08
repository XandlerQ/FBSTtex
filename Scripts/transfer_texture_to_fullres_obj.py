#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import open3d as o3d


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a full-resolution OBJ by transferring UVs and material assignments "
            "from a textured proxy OBJ onto the geometry of a target PLY mesh."
        )
    )
    parser.add_argument("--proxy-obj", required=True, help="Input textured proxy OBJ.")
    parser.add_argument("--target-ply", required=True, help="Input full-resolution target PLY geometry.")
    parser.add_argument("--out-obj", required=True, help="Output OBJ path.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting the output OBJ.")
    return parser.parse_args(argv)


def _closest_proxy_triangle_for_faces(
    proxy_mesh: o3d.geometry.TriangleMesh,
    face_centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes closest trangle of obj mesh for a given input centroids"""
    proxy_tmesh = o3d.t.geometry.TriangleMesh.from_legacy(proxy_mesh)
    
    # Create an Open3D scene
    scene = o3d.t.geometry.RaycastingScene()
    # Add triangles from the proxy mesh
    scene.add_triangles(proxy_tmesh)
    
    # Get the closest points
    closest = scene.compute_closest_points(o3d.core.Tensor(face_centroids.astype(np.float32), dtype=o3d.core.Dtype.Float32))
    
    # Extract the closest primitives and UVs
    primitive_ids = closest["primitive_ids"].numpy().astype(np.int64)
    primitive_uvs = closest["primitive_uvs"].numpy().astype(np.float64)
    
    return primitive_ids, primitive_uvs


def _barycentric_on_triangle(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    a = tri[0]
    b = tri[1]
    c = tri[2]
    
    v0 = b - a
    v1 = c - a
    
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    
    denom = d00 * d11 - d01 * d01

    if abs(denom) < 1e-20:
        out = np.zeros((points.shape[0], 3), dtype=np.float64)
        out[:, 0] = 1.0
        return out

    out = np.empty((points.shape[0], 3), dtype=np.float64)
    
    for i, p in enumerate(points):
        v2 = p - a
        d20 = float(np.dot(v2, v0))
        d21 = float(np.dot(v2, v1))
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0 - v - w
        out[i] = np.array([u, v, w], dtype=np.float64)
    
    return out


def transfer_uvs_to_fullres(
    proxy_mesh: o3d.geometry.TriangleMesh,
    target_mesh: o3d.geometry.TriangleMesh,
) -> o3d.geometry.TriangleMesh:
    
    proxy_vertices = np.asarray(proxy_mesh.vertices, dtype=np.float64)
    proxy_triangles = np.asarray(proxy_mesh.triangles, dtype=np.int64)
    proxy_triangle_uvs = np.asarray(proxy_mesh.triangle_uvs, dtype=np.float64)
    
    target_vertices = np.asarray(target_mesh.vertices, dtype=np.float64)
    target_triangles = np.asarray(target_mesh.triangles, dtype=np.int64)

    if target_triangles.shape[0] == 0:
        raise RuntimeError("Target mesh has no triangles.")
    
    if proxy_triangles.shape[0] == 0:
        raise RuntimeError("Proxy mesh has no triangles.")
    
    if proxy_triangle_uvs.shape[0] != proxy_triangles.shape[0] * 3:
        raise RuntimeError("Proxy mesh triangle UVs do not match proxy triangle count.")

    # Get vertices for faces
    face_vertices = target_vertices[target_triangles]
    # Compute face centroids
    face_centroids = face_vertices.mean(axis=1)
    # Compute closest faces using o3d
    proxy_face_ids, _ = _closest_proxy_triangle_for_faces(proxy_mesh, face_centroids)

    # Grab the material ids for the proxy triangles
    proxy_triangle_material_ids = (
        np.asarray(proxy_mesh.triangle_material_ids, dtype=np.int32)
        if proxy_mesh.has_triangle_material_ids()
        else np.zeros((proxy_triangles.shape[0],), dtype=np.int32)
    )

    # Init transfered UVs and material ids
    transferred_uvs = np.zeros((target_triangles.shape[0] * 3, 2), dtype=np.float64)
    transferred_material_ids = np.zeros((target_triangles.shape[0],), dtype=np.int32)

    # For each face in the target mesh and the respective proxy face id
    for face_id, proxy_face_id in enumerate(proxy_face_ids):
        if proxy_face_id < 0 or proxy_face_id >= proxy_triangles.shape[0]:
            raise RuntimeError(f"Invalid proxy triangle id {proxy_face_id} for target face {face_id}")

        # Get the vertex coords of the proxy triangle
        proxy_tri_pos = proxy_vertices[proxy_triangles[proxy_face_id]]
        # Compute barycentric coords
        bary = _barycentric_on_triangle(face_vertices[face_id], proxy_tri_pos)
        
        # Get UV coords for the proxy triangle
        proxy_tri_uv = proxy_triangle_uvs[3 * proxy_face_id : 3 * proxy_face_id + 3]
        # Set the resulting transferred UVs as a barycentric interpolation of proxy UVs
        transferred_uvs[3 * face_id : 3 * face_id + 3] = bary @ proxy_tri_uv

        # Copy over material id
        if proxy_triangle_material_ids.size:
            transferred_material_ids[face_id] = int(proxy_triangle_material_ids[proxy_face_id])

    # Make the output mesh
    out_mesh = o3d.geometry.TriangleMesh()
    out_mesh.vertices = o3d.utility.Vector3dVector(target_vertices)
    out_mesh.triangles = o3d.utility.Vector3iVector(target_triangles)
    out_mesh.triangle_uvs = o3d.utility.Vector2dVector(transferred_uvs)
    out_mesh.triangle_material_ids = o3d.utility.IntVector(transferred_material_ids.tolist())
    out_mesh.textures = proxy_mesh.textures
    
    return out_mesh


def _copy_sidecars(proxy_obj: Path, out_obj: Path) -> None:
    for src in proxy_obj.parent.iterdir():
        if not src.is_file():
            continue
        if src.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        dst = out_obj.parent / src.name
        if dst.resolve() == src.resolve():
            continue
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    
    # Proxy obj from MVS
    proxy_obj = Path(args.proxy_obj)
    # Target ply geometry
    target_ply = Path(args.target_ply)
    # Output obj
    out_obj = Path(args.out_obj)

    if not proxy_obj.is_file():
        raise FileNotFoundError(f"Proxy OBJ not found: {proxy_obj}")
    
    if not target_ply.is_file():
        raise FileNotFoundError(f"Target PLY not found: {target_ply}")
    
    if out_obj.exists() and not args.overwrite:
        raise FileExistsError(f"Output OBJ already exists: {out_obj}")

    # Read input obj
    proxy_mesh = o3d.io.read_triangle_mesh(str(proxy_obj), enable_post_processing=True)
    
    if proxy_mesh.is_empty():
        raise RuntimeError(f"Failed to read proxy OBJ: {proxy_obj}")
    
    if not proxy_mesh.has_triangle_uvs():
        raise RuntimeError(f"Proxy OBJ has no triangle UVs: {proxy_obj}")
    
    if not proxy_mesh.has_textures():
        raise RuntimeError(f"Proxy OBJ has no textures: {proxy_obj}")

    # Read target geometry from ply
    target_mesh = o3d.io.read_triangle_mesh(str(target_ply))
    
    if target_mesh.is_empty():
        raise RuntimeError(f"Failed to read target mesh: {target_ply}")

    # Perform UV transfer
    out_mesh = transfer_uvs_to_fullres(proxy_mesh, target_mesh)

    # Write output mesh
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    
    ok = o3d.io.write_triangle_mesh(
        str(out_obj),
        out_mesh,
        write_vertex_normals=False,
        write_vertex_colors=False,
        write_triangle_uvs=True,
    )
    
    if not ok:
        raise RuntimeError(f"Failed to write full-resolution OBJ: {out_obj}")

    # Copy sidecar files
    _copy_sidecars(proxy_obj, out_obj)
    
    print(f"Wrote full-resolution textured OBJ: {out_obj}")


if __name__ == "__main__":
    main()
