import numpy as np
import open3d as o3d


def apply_rigid_transform_in_place(
    mesh: o3d.geometry.TriangleMesh,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    """Apply X' = R * X + t to all mesh vertices in place."""
    if mesh.is_empty():
        return mesh

    vertices = np.asarray(mesh.vertices)
    vertices[:] = (rotation @ vertices.T).T + translation.reshape(1, 3)
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    
    return mesh


def concatenate_triangle_meshes(
    dst: o3d.geometry.TriangleMesh,
    src: o3d.geometry.TriangleMesh,
) -> o3d.geometry.TriangleMesh:
    """Append src mesh into dst mesh"""
    
    if dst.is_empty():
        return src
    
    if src.is_empty():
        return dst

    dst_vertices = np.asarray(dst.vertices)
    dst_triangles = np.asarray(dst.triangles)
    dst_colors = np.asarray(dst.vertex_colors) if dst.has_vertex_colors() else None

    src_vertices = np.asarray(src.vertices)
    src_triangles = np.asarray(src.triangles)
    src_colors = np.asarray(src.vertex_colors) if src.has_vertex_colors() else None

    offset = dst_vertices.shape[0]
    
    merged_vertices = np.vstack([dst_vertices, src_vertices])
    merged_triangles = np.vstack([dst_triangles, src_triangles + offset])

    dst.vertices = o3d.utility.Vector3dVector(merged_vertices)
    dst.triangles = o3d.utility.Vector3iVector(merged_triangles)

    if dst_colors is not None and src_colors is not None:
        dst.vertex_colors = o3d.utility.Vector3dVector(np.vstack([dst_colors, src_colors]))
    elif dst_colors is None and src_colors is not None:
        # Fill existing vertices as white when only src has colors.
        fill = np.ones((offset, 3), dtype=np.float64)
        dst.vertex_colors = o3d.utility.Vector3dVector(np.vstack([fill, src_colors]))

    return dst
