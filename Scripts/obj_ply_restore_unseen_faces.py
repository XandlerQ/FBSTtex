#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import itertools
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open3d as o3d


@dataclass
class ObjFace:
    v: Tuple[int, int, int]
    vt: Tuple[Optional[int], Optional[int], Optional[int]]
    vn: Tuple[Optional[int], Optional[int], Optional[int]]
    material: Optional[str]
    group: Optional[str]
    object_name: Optional[str]


@dataclass
class ObjData:
    mtllib_line: Optional[str]
    vertices: np.ndarray
    texcoords: List[Tuple[float, float]]
    normals: List[Tuple[float, float, float]]
    faces: List[ObjFace]




def _resolve_index(i: int, n: int) -> int:
    """Obj index resolve, obj starts indexing from 1"""
    if i == 0:
        raise ValueError("OBJ index 0 is invalid.")
    if i > 0:
        return i - 1
    return n + i


def _parse_face_token(tok: str) -> Tuple[int, Optional[int], Optional[int]]:
    parts = tok.split("/")
    if len(parts) == 1:
        return int(parts[0]), None, None
    if len(parts) == 2:
        return int(parts[0]), int(parts[1]) if parts[1] else None, None
    if len(parts) == 3:
        vt = int(parts[1]) if parts[1] else None
        vn = int(parts[2]) if parts[2] else None
        return int(parts[0]), vt, vn
    raise ValueError(f"Unsupported OBJ face token: {tok}")


def read_obj(obj_path: Path) -> ObjData:
    """Custom obj file reader"""
    # Lists
    verts: List[Tuple[float, float, float]] = []
    vts: List[Tuple[float, float]] = []
    vns: List[Tuple[float, float, float]] = []
    faces: List[ObjFace] = []
    mtllib_line: Optional[str] = None

    current_mtl: Optional[str] = None
    current_group: Optional[str] = None
    current_obj: Optional[str] = None

    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("mtllib "):
                if mtllib_line is None:
                    mtllib_line = line[7:].strip()
                continue
            if line.startswith("usemtl "):
                current_mtl = line[7:].strip()
                continue
            if line.startswith("g "):
                current_group = line[2:].strip()
                continue
            if line.startswith("o "):
                current_obj = line[2:].strip()
                continue
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
                continue
            if line.startswith("vt "):
                p = line.split()
                vts.append((float(p[1]), float(p[2])))
                continue
            if line.startswith("vn "):
                p = line.split()
                vns.append((float(p[1]), float(p[2]), float(p[3])))
                continue
            if line.startswith("f "):
                toks = line[2:].split()
                if len(toks) < 3:
                    continue
                poly: List[Tuple[int, Optional[int], Optional[int]]] = [_parse_face_token(t) for t in toks]
                # Triangulate polygons as a fan.
                for i in range(1, len(poly) - 1):
                    tri = [poly[0], poly[i], poly[i + 1]]
                    v_idx = tuple(t[0] for t in tri)
                    vt_idx = tuple(t[1] for t in tri)
                    vn_idx = tuple(t[2] for t in tri)
                    faces.append(
                        ObjFace(
                            v=v_idx, vt=vt_idx, vn=vn_idx, material=current_mtl, group=current_group, object_name=current_obj
                        )
                    )
                continue

    if not verts:
        raise RuntimeError(f"OBJ has no vertices: {obj_path}")
    return ObjData(
        mtllib_line=mtllib_line,
        vertices=np.asarray(verts, dtype=np.float64),
        texcoords=vts,
        normals=vns,
        faces=faces,
    )


def face_key_from_positions(tri_xyz: np.ndarray, decimals: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    q = np.round(tri_xyz, decimals=decimals)
    s = sorted((tuple((p * (10**decimals)).astype(np.int64)) for p in q))
    return (s[0], s[1], s[2])


def _triangle_centroid(tri_xyz: np.ndarray) -> np.ndarray:
    return np.mean(tri_xyz, axis=0)


def _triangle_edge_lengths_sorted(tri_xyz: np.ndarray) -> np.ndarray:
    edges = np.array(
        [
            np.linalg.norm(tri_xyz[1] - tri_xyz[0]),
            np.linalg.norm(tri_xyz[2] - tri_xyz[1]),
            np.linalg.norm(tri_xyz[0] - tri_xyz[2]),
        ],
        dtype=np.float64,
    )
    return np.sort(edges)


def _triangle_match_with_tolerance(tri_a: np.ndarray, tri_b: np.ndarray, tol: float) -> bool:
    for perm in itertools.permutations((0, 1, 2)):
        d = np.linalg.norm(tri_a - tri_b[list(perm)], axis=1)
        if float(np.max(d)) <= tol:
            return True
    return False


def load_ply_mesh(ply_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh = o3d.io.read_triangle_mesh(str(ply_path))
    if mesh.is_empty():
        raise RuntimeError(f"Failed to read PLY mesh or mesh is empty: {ply_path}")
    if not mesh.has_vertex_colors():
        raise RuntimeError(f"PLY must contain vertex colors: {ply_path}")

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int64)
    c = np.asarray(mesh.vertex_colors, dtype=np.float64)
    if c.shape[0] != v.shape[0]:
        raise RuntimeError("PLY vertex color count does not match vertex count.")
    return v, f, c


def build_missing_face_list(
    obj_data: ObjData,
    ply_vertices: np.ndarray,
    ply_faces: np.ndarray,
    match_decimals: int,
) -> List[np.ndarray]:
    """Creates a list of faces that are missing in the obj compared to the ply"""
    obj_face_keys = set()
    n_obj_v = obj_data.vertices.shape[0]
    quant_step = 10.0 ** (-match_decimals)
    
    fuzzy_tol = 3.0 * quant_step
    centroid_tol = 4.0 * quant_step
    edge_tol = 4.0 * quant_step

    obj_face_bucket: Dict[Tuple[int, int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    
    for face in obj_data.faces:
        idx = np.array([_resolve_index(i, n_obj_v) for i in face.v], dtype=np.int64)
        tri_xyz = obj_data.vertices[idx]
        
        key = face_key_from_positions(tri_xyz, match_decimals)
        obj_face_keys.add(key)
        
        centroid = _triangle_centroid(tri_xyz)
        centroid_key = tuple(np.round(centroid / quant_step).astype(np.int64))
        edge_lengths = _triangle_edge_lengths_sorted(tri_xyz)
        obj_face_bucket.setdefault(centroid_key, []).append((tri_xyz, centroid, edge_lengths))


    missing: List[np.ndarray] = []

    # First try the 3 vertex key match
    for tri in ply_faces:
        tri_xyz = ply_vertices[tri]
        key = face_key_from_positions(tri_xyz, match_decimals)
        
        # Otherwise fall back to more robust matching
        if key not in obj_face_keys:
            centroid = _triangle_centroid(tri_xyz)
            edge_lengths = _triangle_edge_lengths_sorted(tri_xyz)
            centroid_key = tuple(np.round(centroid / quant_step).astype(np.int64))

            found_match = False
            
            # Go over neighbors for centroid key
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        neighbor_key = (centroid_key[0] + dx, centroid_key[1] + dy, centroid_key[2] + dz)
                        candidates = obj_face_bucket.get(neighbor_key, [])
                        
                        if not candidates:
                            continue
                        
                        # For each candidate
                        for cand_tri_xyz, cand_centroid, cand_edges in candidates:
                            # Try to separate on centroid key
                            if float(np.linalg.norm(centroid - cand_centroid)) > centroid_tol:
                                continue
                            # Try to separate on edge lengths
                            if float(np.max(np.abs(edge_lengths - cand_edges))) > edge_tol:
                                continue
                            # Try to separate on vertex coordinate permutations
                            if _triangle_match_with_tolerance(tri_xyz, cand_tri_xyz, fuzzy_tol):
                                # If couldn't separate, consider a match
                                found_match = True
                                break
                        if found_match:
                            break
                    if found_match:
                        break
                if found_match:
                    break

            # Save missing faces
            if not found_match:
                missing.append(tri)
    
    return missing


def build_restored_vertex_map(
    obj_vertices: np.ndarray,
    ply_vertices: np.ndarray,
    missing_faces: List[np.ndarray],
    match_decimals: int,
) -> Tuple[Dict[int, int], List[int]]:
    """Builds a map of ply vertex indexes to obj vertex indexes of restored faces.
    Handles the case of obj missing vertices required for restored faces"""
    
    quant_step = 10.0 ** (-match_decimals)
    fuzzy_tol = 3.0 * quant_step

    # Create a key bucket for odj vertices using 3 coordinates with talerance
    obj_vertex_bucket: Dict[Tuple[int, int, int], List[Tuple[int, np.ndarray]]] = {}
    for obj_idx, xyz in enumerate(obj_vertices):
        key = tuple(np.round(xyz / quant_step).astype(np.int64))
        obj_vertex_bucket.setdefault(key, []).append((obj_idx, xyz))

    # Create a dictionary that maps ply vertex indexes to obj vertex indexes
    ply_to_out_vertex: Dict[int, int] = {}
    
    appended_ply_vertices: List[int] = []
    # A list of vertices from the ply that are required by the restored faces
    required_ply_vertices = sorted({int(v) for tri in missing_faces for v in tri})

    # For all vertices required by the restored faces (in the ply indexing)
    for ply_idx in required_ply_vertices:
        # Get ply vertex key
        xyz = ply_vertices[ply_idx]
        key = tuple(np.round(xyz / quant_step).astype(np.int64))

        # Fuzzy vertex match
        best_match: Optional[Tuple[int, float]] = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neighbor_key = (key[0] + dx, key[1] + dy, key[2] + dz)
                    for obj_idx, obj_xyz in obj_vertex_bucket.get(neighbor_key, []):
                        dist = float(np.linalg.norm(xyz - obj_xyz))
                        if dist > fuzzy_tol:
                            continue
                        if best_match is None or dist < best_match[1]:
                            best_match = (obj_idx, dist)

        # If matched, save the match to the index map
        if best_match is not None:
            ply_to_out_vertex[ply_idx] = best_match[0]
            continue

        # Otherwise define a new vertex to add to obj
        out_idx = int(obj_vertices.shape[0] + len(appended_ply_vertices))
        appended_ply_vertices.append(ply_idx)
        ply_to_out_vertex[ply_idx] = out_idx

    return ply_to_out_vertex, appended_ply_vertices


def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def estimate_atlas_size_pow2(num_faces: int, tile_size: int) -> int:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")
    if num_faces <= 0:
        return max(4, _next_pow2(tile_size))
    tiles_side = int(math.ceil(math.sqrt(float(num_faces))))
    needed_side = tiles_side * tile_size
    return max(64, _next_pow2(needed_side))


def build_color_atlas(
    missing_faces: List[np.ndarray],
    ply_colors: np.ndarray,
    atlas_size: int,
    tile_size: int,
) -> Tuple[np.ndarray, List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]]:
    """Creates a texture atlas for missing faces, monochrome from vertex color average, canonical shape"""
    if atlas_size <= 0 or tile_size <= 0:
        raise ValueError("--tile-size must be positive.")
    
    tiles_per_row = atlas_size // tile_size

    atlas = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    uv_triplets: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []

    # For all missing faces
    for i, tri in enumerate(missing_faces):
        # Get tile coords
        row = i // tiles_per_row
        col = i % tiles_per_row
        y0 = row * tile_size
        x0 = col * tile_size

        # Get color as mean over vertices of the restored face
        color = ply_colors[np.asarray(tri, dtype=np.int64)].mean(axis=0)
        color_u8 = np.clip(np.round(color * 255.0), 0, 255).astype(np.uint8)
        
        # Monochrome tile
        atlas[y0 : y0 + tile_size, x0 : x0 + tile_size, :] = color_u8

        # Place a canonical UV triangle inside each tile
        margin = max(0.5, 0.125 * float(tile_size))
        local_pts = (
            (x0 + margin, y0 + tile_size - margin),
            (x0 + tile_size - margin, y0 + tile_size - margin),
            (x0 + margin, y0 + margin),
        )

        uv_triplet: List[Tuple[float, float]] = []
        for px, py in local_pts:
            # Obj UV origin is bottom-left.
            u = px / float(atlas_size)
            v = 1.0 - (py / float(atlas_size))
            uv_triplet.append((u, v))
        uv_triplets.append((uv_triplet[0], uv_triplet[1], uv_triplet[2]))

    atlas_bgr = atlas[:, :, ::-1]
    return atlas_bgr, uv_triplets


def write_mtl_extended(
    src_mtl: Path,
    out_mtl: Path,
    new_material_name: str,
    atlas_filename: str,
) -> None:
    text = src_mtl.read_text(encoding="utf-8", errors="ignore")
    block = (
        "\n"
        f"newmtl {new_material_name}\n"
        "Ka 1.000000 1.000000 1.000000\n"
        "Kd 1.000000 1.000000 1.000000\n"
        "Ks 0.000000 0.000000 0.000000\n"
        "d 1.000000\n"
        f"map_Kd {atlas_filename}\n"
    )
    out_mtl.write_text(text.rstrip() + "\n" + block, encoding="utf-8")


def _format_face_vertex(v: int, vt: Optional[int], vn: Optional[int]) -> str:
    if vt is None and vn is None:
        return str(v)
    if vt is None and vn is not None:
        return f"{v}//{vn}"
    if vt is not None and vn is None:
        return f"{v}/{vt}"
    return f"{v}/{vt}/{vn}"


def write_obj_extended(
    out_obj: Path,
    out_mtl_name: str,
    obj_data: ObjData,
    missing_faces: List[np.ndarray],
    uv_triplets: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
    ply_vertices: np.ndarray,
    ply_to_out_vertex: Dict[int, int],
    appended_ply_vertices: List[int],
    missing_material_name: str,
    group_name: str,
) -> None:
    lines: List[str] = []
    lines.append(f"mtllib {out_mtl_name}")

    # Vertices: keep OBJ vertices first and append only the missing PLY vertices needed by restored faces.
    for v in obj_data.vertices:
        lines.append(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}")

    obj_v_count = obj_data.vertices.shape[0]
    for ply_idx in appended_ply_vertices:
        v = ply_vertices[ply_idx]
        lines.append(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}")

    # Keep original texcoords and append new atlas texcoords.
    for t in obj_data.texcoords:
        lines.append(f"vt {t[0]:.9g} {t[1]:.9g}")
    vt_offset = len(obj_data.texcoords)
    for uv_triplet in uv_triplets:
        for uv in uv_triplet:
            lines.append(f"vt {uv[0]:.9g} {uv[1]:.9g}")

    # Keep original normals.
    for n in obj_data.normals:
        lines.append(f"vn {n[0]:.9g} {n[1]:.9g} {n[2]:.9g}")

    # Original faces.
    cur_obj = None
    cur_group = None
    cur_mtl = None
    for face in obj_data.faces:
        if face.object_name != cur_obj:
            cur_obj = face.object_name
            if cur_obj:
                lines.append(f"o {cur_obj}")
        if face.group != cur_group:
            cur_group = face.group
            if cur_group:
                lines.append(f"g {cur_group}")
        if face.material != cur_mtl:
            cur_mtl = face.material
            if cur_mtl:
                lines.append(f"usemtl {cur_mtl}")

        tri_tokens: List[str] = []
        for j in range(3):
            v_raw = face.v[j]
            v_idx = _resolve_index(v_raw, obj_v_count) + 1
            vt_idx = face.vt[j]
            vn_idx = face.vn[j]
            tri_tokens.append(_format_face_vertex(v_idx, vt_idx, vn_idx))
        lines.append("f " + " ".join(tri_tokens))

    # Restored faces.
    lines.append(f"g {group_name}")
    lines.append(f"usemtl {missing_material_name}")
    for i, tri in enumerate(missing_faces):
        vt_idx0 = vt_offset + 3 * i + 1
        vt_idx1 = vt_idx0 + 1
        vt_idx2 = vt_idx0 + 2
        v0 = ply_to_out_vertex[int(tri[0])] + 1
        v1 = ply_to_out_vertex[int(tri[1])] + 1
        v2 = ply_to_out_vertex[int(tri[2])] + 1
        lines.append(f"f {v0}/{vt_idx0} {v1}/{vt_idx1} {v2}/{vt_idx2}")

    out_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Restore triangles removed by mvs-texturing by appending missing PLY faces "
            "to a textured OBJ and assigning them colors from PLY vertex colors."
        )
    )
    p.add_argument("--obj", required=True, help="Input textured OBJ from mvs-texturing.")
    p.add_argument("--ply", required=True, help="Input source PLY mesh used for texturing (with vertex colors).")
    p.add_argument("--out-obj", required=True, help="Output OBJ path.")
    p.add_argument(
        "--match-decimals",
        type=int,
        default=4,
        help=(
            "Decimals used when rounding vertex coordinates to compare OBJ and PLY face geometry. "
            "Higher values are stricter. Default: 4."
        ),
    )
    p.add_argument(
        "--missing-material",
        default="restored_vertexcolor",
        help="Material name for restored faces in output MTL. Default: restored_vertexcolor.",
    )
    p.add_argument(
        "--group-name",
        default="restored_unseen_faces",
        help="Group name for restored faces in output OBJ. Default: restored_unseen_faces.",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=8,
        help="Square texture tile size in pixels for each restored face. Default: 8.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files.",
    )
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    
    # Target obj
    obj_path = Path(args.obj)
    # Proxy ply
    ply_path = Path(args.ply)
    # Output obj
    out_obj = Path(args.out_obj)
    tile_size = int(args.tile_size)

    if not obj_path.is_file():
        raise FileNotFoundError(f"OBJ not found: {obj_path}")
    if not ply_path.is_file():
        raise FileNotFoundError(f"PLY not found: {ply_path}")
    if tile_size <= 0:
        raise ValueError(f"--tile-size must be positive, got {tile_size}")

    out_obj.parent.mkdir(parents=True, exist_ok=True)

    if out_obj.exists() and not args.overwrite:
        raise FileExistsError(f"Output OBJ already exists: {out_obj}. Use --overwrite to replace.")

    # Read the obj with a custom parser
    obj_data = read_obj(obj_path)
    # Read ply
    ply_vertices, ply_faces, ply_colors = load_ply_mesh(ply_path)
    
    # Determine the faces that are missing in the target obj
    missing_faces = build_missing_face_list(obj_data, ply_vertices, ply_faces, args.match_decimals)
    
    # Determine if any new vertices need to be added, and map ply vertice indices to output mesh vertex indices
    ply_to_out_vertex, appended_ply_vertices = build_restored_vertex_map(
        obj_vertices=obj_data.vertices,
        ply_vertices=ply_vertices,
        missing_faces=missing_faces,
        match_decimals=args.match_decimals,
    )

    # Expect to restore the difference in face counts
    expected_missing = int(ply_faces.shape[0]) - len(obj_data.faces)
    reused_vertices = sum(1 for i in ply_to_out_vertex.values() if i < obj_data.vertices.shape[0])

    print(f"OBJ faces: {len(obj_data.faces)}")
    print(f"PLY faces: {int(ply_faces.shape[0])}")
    print(f"Expected missing faces by count: {expected_missing}")
    print(f"Detected missing faces to restore: {len(missing_faces)}")
    print(f"Unique vertices used by restored faces: {len(ply_to_out_vertex)}")
    print(f"Unique restored vertices matched to existing OBJ vertices: {reused_vertices}")
    print(f"Unique restored vertices appended from PLY: {len(appended_ply_vertices)}")

    out_dir = out_obj.parent
    stem = out_obj.stem
    out_mtl = out_dir / f"{stem}.mtl"
    out_atlas = out_dir / f"{stem}_restored_vertexcolor.png"

    if not missing_faces:
        if out_obj.resolve() != obj_path.resolve():
            shutil.copy2(obj_path, out_obj)

        # Keep copied OBJ usable when written to a different folder.
        for sidecar in list(obj_path.parent.glob("*.mtl")) + list(obj_path.parent.glob("*_map_Kd.*")):
            dst = out_dir / sidecar.name
            if dst.resolve() == sidecar.resolve():
                continue
            if not dst.exists() or args.overwrite:
                shutil.copy2(sidecar, dst)

        print("No missing faces detected; copied input OBJ without creating a restored atlas.")
        print(f"Wrote OBJ: {out_obj}")
        return

    # Resolve source material
    src_mtl: Optional[Path] = None
    if obj_data.mtllib_line:
        candidate = (obj_path.parent / obj_data.mtllib_line).resolve()
        if candidate.is_file():
            src_mtl = candidate
    if src_mtl is None:
        mtls = sorted(obj_path.parent.glob("*.mtl"))
        if len(mtls) == 1:
            src_mtl = mtls[0]
        else:
            raise RuntimeError(
                "Could not resolve source MTL from OBJ. Ensure OBJ has mtllib line "
                "or folder contains exactly one .mtl."
            )

    # Generate a new texture atlas for missing faces
    atlas_size = estimate_atlas_size_pow2(len(missing_faces), tile_size)
    print(f"Restored face tile size: {tile_size}x{tile_size}px")
    print(f"Restored atlas size: {atlas_size}x{atlas_size}")

    # Build color atlas for missing faces
    atlas_bgr, uv_triplets = build_color_atlas(
        missing_faces=missing_faces,
        ply_colors=ply_colors,
        atlas_size=atlas_size,
        tile_size=tile_size,
    )
    ok = cv2.imwrite(str(out_atlas), atlas_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write atlas image: {out_atlas}")

    # Write extended material
    write_mtl_extended(
        src_mtl=src_mtl,
        out_mtl=out_mtl,
        new_material_name=args.missing_material,
        atlas_filename=out_atlas.name,
    )

    # Write extended obj
    write_obj_extended(
        out_obj=out_obj,
        out_mtl_name=out_mtl.name,
        obj_data=obj_data,
        missing_faces=missing_faces,
        uv_triplets=uv_triplets,
        ply_vertices=ply_vertices,
        ply_to_out_vertex=ply_to_out_vertex,
        appended_ply_vertices=appended_ply_vertices,
        missing_material_name=args.missing_material,
        group_name=args.group_name,
    )

    # Copy original texture maps into output folder
    for tex in obj_path.parent.glob("*_map_Kd.*"):
        dst = out_dir / tex.name
        if dst.resolve() == tex.resolve():
            continue
        if not dst.exists() or args.overwrite:
            shutil.copy2(tex, dst)

    print(f"Wrote OBJ: {out_obj}")
    print(f"Wrote MTL: {out_mtl}")
    print(f"Wrote restored atlas: {out_atlas}")


if __name__ == "__main__":
    main()
