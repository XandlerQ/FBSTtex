#!/usr/bin/env python3
"""Transform a PLY with volume/rig/camera matrices."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

try:
    import open3d as o3d
except ImportError as e:
    raise SystemExit("open3d is required: pip install open3d") from e


def read_volpose(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    nums: list[float] = []
    
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            nums.extend(float(x) for x in line.split())

    if len(nums) < 32:
        raise ValueError(f"{path} does not contain 32 floats (two 4x4 matrices). Got {len(nums)}.")

    vol_to_viewer = np.array(nums[:16], dtype=np.float64).reshape(4, 4)
    rig_to_viewer = np.array(nums[16:32], dtype=np.float64).reshape(4, 4)
    
    return vol_to_viewer, rig_to_viewer


def read_cam_extrinsics(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    
    with path.open("r", encoding="utf-8") as f:
        line1 = f.readline()
        
        if not line1:
            raise ValueError(f"Empty .cam file: {path}")
        
        vals = [float(x) for x in line1.split()]
        
        if len(vals) != 12:
            raise ValueError(f"Expected 12 values on first line, got {len(vals)} in {path}")

    t = np.array(vals[:3], dtype=np.float64)
    R = np.array(vals[3:], dtype=np.float64).reshape(3, 3)
    
    return R, t


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = t
    
    return M


def invert_transform(M: np.ndarray) -> np.ndarray:
    R = M[:3, :3]
    t = M[:3, 3]
    Rinv = R.T
    tinv = -Rinv @ t

    Minv = np.eye(4, dtype=np.float64)
    Minv[:3, :3] = Rinv
    Minv[:3, 3] = tinv
    
    return Minv


def apply_transform_to_vertices(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    points_h = np.ones((points.shape[0], 4), dtype=np.float64)
    points_h[:, :3] = points
    points_t = (M @ points_h.T).T
    
    return points_t[:, :3]


def apply_transform_to_normals(normals: np.ndarray, M: np.ndarray) -> np.ndarray:
    R = M[:3, :3]
    normals_t = (R @ normals.T).T
    nrm = np.linalg.norm(normals_t, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    
    return normals_t / nrm


def load_geometry(ply_path: str | Path):
    ply_path = str(ply_path)
    mesh = o3d.io.read_triangle_mesh(ply_path)
    
    if mesh is not None and not mesh.is_empty():
        return "mesh", mesh

    pcd = o3d.io.read_point_cloud(ply_path)
    
    if pcd is not None and not pcd.is_empty():
        return "pcd", pcd

    raise SystemExit(f"Failed to read PLY as mesh or point cloud: {ply_path}")


def write_geometry(kind: str, geom, out_path: str | Path, write_normals: bool = False) -> None:
    out_path = str(out_path)
    
    if kind == "mesh":
        ok = o3d.io.write_triangle_mesh(
            out_path,
            geom,
            write_vertex_normals=write_normals,
            write_triangle_uvs=False,
        )
    else:
        ok = o3d.io.write_point_cloud(out_path, geom, write_ascii=True)

    if not ok:
        raise SystemExit(f"Failed to write output: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Transform a PLY using .volpose and a single .cam file.")
    ap.add_argument("ply", help="Path to input .ply")
    ap.add_argument("volpose", help="Path to CopyMe3D .volpose (contains volume_to_viewer and rig_to_viewer 4x4)")
    ap.add_argument("cam", help="Path to the 0th frame 0th sensor .cam file for Blender generated sequence")
    ap.add_argument("-o", "--out", default=None, help="Output .ply path (default: <input>_xformed.ply)")
    ap.add_argument("--write-normals", action="store_true", help="Write vertex normals to output (mesh only).")
    ap.add_argument("--print-matrices", action="store_true", help="Print matrices used.")
    args = ap.parse_args()

    in_ply = Path(args.ply)
    out_ply = Path(args.out) if args.out else in_ply.with_name(in_ply.stem + "_xformed.ply")

    # Read volume pose from the CopyMe3D export
    # Rig pose = initial pose of 0th sensor
    vol_to_viewer, rig_to_viewer = read_volpose(args.volpose)
    
    # Read extrinsics of the initial pose of the 0th sensor of the blender generated synthetic sequence
    cam_R, cam_t = read_cam_extrinsics(args.cam)
    w_to_cam_blender = make_transform(cam_R, cam_t)


    cam_to_w_blender = invert_transform(w_to_cam_blender)

    # Compose total transform: vol -> viewer -> rig -> blender world
    total = cam_to_w_blender @ invert_transform(rig_to_viewer) @ vol_to_viewer

    if args.print_matrices:
        np.set_printoptions(precision=6, suppress=True)
        print("vol_to_viewer:\n", vol_to_viewer)
        print("rig_to_viewer:\n", rig_to_viewer)
        print("cam_to_viewer (from .cam first line):\n", w_to_cam_blender)
        print("inv(cam_to_viewer):\n", cam_to_w_blender)
        print("total = inv(cam) @ inv(rig) @ vol:\n", total)

    # Transform the geometry with the created transformation
    kind, geom = load_geometry(in_ply)

    if kind == "mesh":
        vertices = np.asarray(geom.vertices, dtype=np.float64)
        vertices_t = apply_transform_to_vertices(vertices, total)
        geom.vertices = o3d.utility.Vector3dVector(vertices_t)

        if geom.has_vertex_normals():
            normals = np.asarray(geom.vertex_normals, dtype=np.float64)
            normals_t = apply_transform_to_normals(normals, total)
            geom.vertex_normals = o3d.utility.Vector3dVector(normals_t)

        if geom.has_triangle_normals():
            tri_normals = np.asarray(geom.triangle_normals, dtype=np.float64)
            tri_normals_t = apply_transform_to_normals(tri_normals, total)
            geom.triangle_normals = o3d.utility.Vector3dVector(tri_normals_t)

    else:
        points = np.asarray(geom.points, dtype=np.float64)
        points_t = apply_transform_to_vertices(points, total)
        geom.points = o3d.utility.Vector3dVector(points_t)

        if geom.has_normals():
            normals = np.asarray(geom.normals, dtype=np.float64)
            normals_t = apply_transform_to_normals(normals, total)
            geom.normals = o3d.utility.Vector3dVector(normals_t)

    write_geometry(kind, geom, out_ply, write_normals=args.write_normals)
    print(f"Wrote: {out_ply}")


if __name__ == "__main__":
    main()
