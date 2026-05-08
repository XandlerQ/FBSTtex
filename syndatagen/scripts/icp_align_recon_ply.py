import bpy
import numpy as np

# Path to CopyMe3D reconstruction ply
SOURCE_PLY = r"source/ply/path"

# Output path for aligned ply
OUTPUT_PLY = r"output/ply/path"

# Only uses objects from this collection as target (None to use whole scene).
TARGET_COLLECTION_NAME = "Scene"

# Exclude objects by name prefix (handy if you have helper meshes).
EXCLUDE_NAME_PREFIXES = ("ICP_", "HELPER_", "recon", "Reconstruction")

# ICP parameters
VOXEL_SIZES = [0.05, 0.02, 0.01]
MAX_CORR_MULT = 2.0
TARGET_SAMPLE_POINTS = 200000
NORMAL_RADIUS_MULT = 2.5
MAX_NN = 30
ALLOW_SCALING = True

# Assumes that the mesh was already transformed using transform_r3d_recon_ply.py, initializes with id
INIT_TRANSFORM = np.eye(4)

try:
    import open3d as o3d
except Exception as e:
    raise RuntimeError(
        "Failed to import open3d inside Blender.\n"
        "You must install Open3D into Blender's Python environment.\n"
        f"Original error: {e}"
    )

def iter_target_objects(scene, collection_name=None):
    if collection_name:
        col = bpy.data.collections.get(collection_name)
        
        if col is None:
            raise ValueError(f"Collection '{collection_name}' not found.")
        objs = list(col.all_objects)
    else:
        objs = list(scene.objects)

    for obj in objs:
        if obj.type != "MESH":
            continue
        
        if obj.hide_get() or obj.hide_render:
            continue
        
        if any(obj.name.startswith(pfx) for pfx in EXCLUDE_NAME_PREFIXES):
            continue
        
        yield obj

def evaluated_mesh(obj, depsgraph):
    obj_eval = obj.evaluated_get(depsgraph)
    mesh_eval = obj_eval.to_mesh()
    
    return obj_eval, mesh_eval

def collect_world_mesh_as_tris(scene, depsgraph, collection_name=None):
    all_vertices = []
    all_triangles = []
    v_offset = 0

    used = 0
    
    for obj in iter_target_objects(scene, collection_name):
        obj_eval, me = evaluated_mesh(obj, depsgraph)
        try:
            me.calc_loop_triangles()
            
            if len(me.loop_triangles) == 0 or len(me.vertices) == 0:
                continue

            M = obj.matrix_world

            verts = np.array([(M @ v.co)[:] for v in me.vertices], dtype=np.float64)
            triangles = np.array(
                [[lt.vertices[0], lt.vertices[1], lt.vertices[2]] for lt in me.loop_triangles],
                dtype=np.int32,
            )

            all_vertices.append(verts)
            all_triangles.append(triangles + v_offset)
            v_offset += verts.shape[0]
            used += 1
        finally:
            obj_eval.to_mesh_clear()

    if used == 0:
        raise RuntimeError("No target mesh objects found (check collection / visibility / excludes).")

    vertices = np.vstack(all_vertices) if all_vertices else np.zeros((0, 3), dtype=np.float64)
    triangles = np.vstack(all_triangles) if all_triangles else np.zeros((0, 3), dtype=np.int32)
    
    return vertices, triangles, used

def make_o3d_mesh(vertices, triangles):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    
    return mesh

def preprocess_pcd(pcd, voxel):
    if voxel and voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    
    pcd.remove_non_finite_points()
    
    return pcd

def estimate_normals(pcd, voxel):
    radius = max(1e-9, NORMAL_RADIUS_MULT * voxel)
    
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=MAX_NN)
    )
    
    pcd.normalize_normals()
    
    return pcd

def uniform_scale_from_transform(transform):
    linear = transform[:3, :3]
    
    return float(np.cbrt(abs(np.linalg.det(linear))))


def make_icp_estimation(max_corr):
    if ALLOW_SCALING:
        return o3d.pipelines.registration.TransformationEstimationPointToPoint(
            with_scaling=True
        )

    try:
        loss = o3d.pipelines.registration.TukeyLoss(k=max_corr)
        return o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
    except Exception:
        return o3d.pipelines.registration.TransformationEstimationPointToPlane()


def icp_multiscale(source_full, target_full, init=np.eye(4)):
    transform = init.copy()

    for voxel in VOXEL_SIZES:
        max_corr = MAX_CORR_MULT * voxel

        src = preprocess_pcd(source_full, voxel)
        tgt = preprocess_pcd(target_full, voxel)

        if not ALLOW_SCALING:
            tgt = estimate_normals(tgt, voxel)

        estimation = make_icp_estimation(max_corr)

        reg = o3d.pipelines.registration.registration_icp(
            src, tgt, max_corr, transform, estimation
        )

        transform = reg.transformation
        scale = uniform_scale_from_transform(transform)
        print(
            f"[ICP] voxel={voxel:.6f}  max_corr={max_corr:.6f}  "
            f"fitness={reg.fitness:.4f}  rmse={reg.inlier_rmse:.6f}  scale={scale:.6f}"
        )

    return transform


def main():
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    print("Building target mesh from Blender scene (in-memory)...")
    vertices, triangles, used_count = collect_world_mesh_as_tris(scene, depsgraph, TARGET_COLLECTION_NAME)
    print(f"Target objects used: {used_count}, combined verts={len(vertices)}, tris={len(triangles)}")

    tgt_mesh = make_o3d_mesh(vertices, triangles)

    print(f"Sampling {TARGET_SAMPLE_POINTS} points from target surface...")
    tgt_pcd = tgt_mesh.sample_points_uniformly(number_of_points=TARGET_SAMPLE_POINTS)
    tgt_pcd.remove_non_finite_points()

    print(f"Loading source from: {SOURCE_PLY}")

    src_mesh = o3d.io.read_triangle_mesh(SOURCE_PLY)
    has_faces = len(src_mesh.triangles) > 0

    if has_faces:
        src_mesh.compute_vertex_normals()
        src_full = src_mesh.sample_points_uniformly(number_of_points=200000)
        src_full.remove_non_finite_points()
    else:
        src_full = o3d.io.read_point_cloud(SOURCE_PLY)
        src_full.remove_non_finite_points()

    mode = "point-to-point ICP with scaling" if ALLOW_SCALING else "point-to-plane ICP"
    print(f"Running multi-scale {mode}...")
    
    transform = icp_multiscale(src_full, tgt_pcd, init=INIT_TRANSFORM)
    print("Final transform:\n", transform)
    print(f"Estimated uniform scale: {uniform_scale_from_transform(transform):.6f}")

    print("Applying transform and exporting...")
    
    if has_faces:
        src_mesh_aligned = o3d.geometry.TriangleMesh(src_mesh)
        src_mesh_aligned.transform(transform)
        ok = o3d.io.write_triangle_mesh(OUTPUT_PLY, src_mesh_aligned, write_ascii=False, compressed=False)
    else:
        src_aligned = o3d.geometry.PointCloud(src_full)
        src_aligned.transform(transform)
        ok = o3d.io.write_point_cloud(OUTPUT_PLY, src_aligned, write_ascii=False, compressed=False)

    if not ok:
        raise RuntimeError(f"Failed to write output ply: {OUTPUT_PLY}")

    print(f"Wrote aligned output to: {OUTPUT_PLY}")


main()
