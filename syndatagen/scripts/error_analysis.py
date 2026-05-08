import bpy
import bmesh
from mathutils import Vector, bvhtree
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless-friendly backend.
import matplotlib.pyplot as plt
import numpy as np
import struct
import os
from datetime import datetime

try:
    import open3d as o3d
except Exception as e:
    raise RuntimeError(
        "Failed to import open3d inside Blender.\n"
        "You must install Open3D into Blender's Python environment.\n"
        f"Original error: {e}"
    )

# Config
VIS_COLOR_ERROR_CUTOFF = 0.01
TETRA_MAX = 1000
TARGET_COLLECTION = "Scene"

WRITE_ERRORS_TXT = True
WRITE_COLORED_PLY = True
WRITE_HISTOGRAMS = True
WRITE_ERRORS_NPZ = True
WRITE_ERRORS_CSV = False
CREATE_TETRA_CLOUD = False
COMPUTE_BACKWARD_METRIC = True
WRITE_BACKWARD_PLY = True
COMPUTE_INPUT_PAIR_STATS = False

BASE_OUT_PATH = bpy.path.abspath("//error_analysis")
os.makedirs(BASE_OUT_PATH, exist_ok=True)

INPUT_PLY_PATH = r"Path/to/input/ply"

FWD_ERROR_PLY_PATH = os.path.join(BASE_OUT_PATH, "fwd_err_colored.ply")
BACKWARD_ERROR_PLY_PATH = os.path.join(BASE_OUT_PATH, "bwd_err_colored.ply")

COLOR_MIN = np.array([20, 20, 255])  # Blue
COLOR_MAX = np.array([225, 0, 0])  # Red

OBJECT_NAME = "ColoredPC"  # Name to give the Blender point object

def load_input_ply(filepath):
    mesh = o3d.io.read_triangle_mesh(filepath)
    
    if mesh is not None and not mesh.is_empty() and len(mesh.vertices) > 0:
        points = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles) if len(mesh.triangles) > 0 else None
        return points, faces

    pcd = o3d.io.read_point_cloud(filepath)
    
    if pcd is not None and not pcd.is_empty():
        points = np.asarray(pcd.points)
        return points, None

    raise RuntimeError(f"Failed to read PLY: {filepath}")

def get_all_bvhtrees():
    bvhs = []
    
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            mesh = obj.data
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.transform(obj.matrix_world)
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bvh = bvhtree.BVHTree.FromBMesh(bm)
            bvhs.append((bvh, obj.name))
            bm.free()
    
    return bvhs

def compute_errors(input_points, bvhs):
    distances = []
    labels = []
    
    for p in input_points:
        point = Vector(p)
        min_dist = float('inf')
        min_obj = None
        
        for bvh, obj_name in bvhs:
            loc, norm, idx, dist = bvh.find_nearest(point)
            
            if loc is not None and dist < min_dist:
                min_dist = dist
                min_obj = obj_name
        
        distances.append(min_dist)
        
        labels.append(min_obj)
    
    return distances, labels


def lerp_color(c1, c2, t):
    return tuple(c1[i] * (1 - t) + c2[i] * t for i in range(3))

def create_colored_tetrahedron_cloud(points, errors, color1, color2, obj_name):
    import math

    min_err, max_err = min(errors), max(errors)
    max_err = min(max_err, VIS_COLOR_ERROR_CUTOFF)
    norm_errors = [(e - min_err) / (max_err - min_err + 1e-8) for e in errors]

    def create_base_tetrahedron_mesh(name):
        verts = [
            (1, 1, 1),
            (-1, -1, 1),
            (-1, 1, -1),
            (1, -1, -1)
        ]
        faces = [
            (0, 1, 2),
            (0, 3, 1),
            (0, 2, 3),
            (1, 3, 2)
        ]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        return mesh

    base_mesh = create_base_tetrahedron_mesh(f"{obj_name}_TetraBase")
    collection = bpy.data.collections.new(obj_name)
    bpy.context.scene.collection.children.link(collection)

    total_points = len(points)
    max_tetra = max(1, int(TETRA_MAX))
    step = max(1, math.ceil(total_points / max_tetra))
    ctr = 0
    
    for i, (p, norm_err, abs_err) in enumerate(zip(points, norm_errors, errors)):
        if ctr != 0:
            if ctr >= step:
                ctr = 0
            else:
                ctr += 1
                continue
        
        if norm_err >= 1.: color = color2
        else: color = lerp_color(color1 / 255.0, color2 / 255.0, norm_err)
        
        radius = max(0.001, min(abs_err, 0.02))  # Clamp size

        mesh_copy = base_mesh.copy()
        mesh_copy.name = f"{obj_name}_mesh_{i:04d}"

        tetra_obj = bpy.data.objects.new(f"{obj_name}_tetra_{i:04d}", mesh_copy)
        tetra_obj.location = p
        tetra_obj.scale = (radius, radius, radius)

        mat = bpy.data.materials.new(name=f"{tetra_obj.name}_Mat")
        mat.diffuse_color = (*color, 1.0)
        mat.use_nodes = False
        
        tetra_obj.data.materials.append(mat)

        collection.objects.link(tetra_obj)
        
        ctr += 1
        
        
def save_histogram(errors, title, out_path, bins=100, color='blue'):
    plt.figure(figsize=(8, 8))
    plt.hist(errors, bins=bins, color=color, edgecolor='black')
    plt.title(title)
    plt.xlabel('Error')
    plt.ylabel('Count')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()        

def save_errors_npz(
    out_path,
    input_points,
    errors,
    labels,
    target_mask,
    target_errors,
    backward_vertices=None,
    backward_distances=None,
    meta=None,
):
    safe_labels = [l if l is not None else "" for l in labels]
    payload = dict(
        input_points=np.asarray(input_points, dtype=np.float64),
        errors=np.asarray(errors, dtype=np.float64),
        labels=np.asarray(safe_labels, dtype=np.unicode_),
        target_mask=np.asarray(target_mask, dtype=bool),
        target_errors=np.asarray(target_errors, dtype=np.float64),
    )
    
    if backward_vertices is not None and backward_distances is not None:
        payload["backward_vertices"] = np.asarray(backward_vertices, dtype=np.float64)
        payload["backward_distances"] = np.asarray(backward_distances, dtype=np.float64)
    
    if meta:
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.asarray([v])
    
    np.savez_compressed(out_path, **payload)

def save_errors_csv(out_path, input_points, errors, labels, target_mask):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("index,x,y,z,error,label,is_target\n")
        
        for i, (p, e, l, t) in enumerate(zip(input_points, errors, labels, target_mask)):
            label = l if l is not None else ""
            f.write(f"{i},{p[0]:.9f},{p[1]:.9f},{p[2]:.9f},{e:.9f},{label},{int(t)}\n")

def export_colored_ply(points, errors, color1, color2, out_path, faces=None):
    min_err, max_err = min(errors), max(errors)
    max_err = min(max_err, VIS_COLOR_ERROR_CUTOFF)
    norm_errors = [(e - min_err) / (max_err - min_err + 1e-8) for e in errors]

    colors = []
    
    for p, t in zip(points, norm_errors):
        if t >= 1. : r, g, b = color2
        else: r, g, b = lerp_color(color1, color2, t)
        colors.append((r / 255.0, g / 255.0, b / 255.0))

    if faces is not None and len(faces) > 0:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
        ok = o3d.io.write_triangle_mesh(out_path, mesh, write_ascii=False, compressed=False)
    else:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
        ok = o3d.io.write_point_cloud(out_path, pcd, write_ascii=False, compressed=False)

    if not ok:
        raise RuntimeError(f"Failed to write output ply: {out_path}")

def get_collection_object_names(collection_name):
    collection = bpy.data.collections.get(collection_name)
    if collection is None:
        return set()

    object_names = set()
    stack = [collection]
    
    while stack:
        current = stack.pop()
        object_names.update(obj.name for obj in current.objects)
        stack.extend(list(current.children))
    
    return object_names

def iter_target_objects(scene, collection_name):
    collection = bpy.data.collections.get(collection_name)
    
    if collection is None:
        return []
    objs = list(collection.all_objects)

    for obj in objs:
        if obj.type != "MESH":
            continue
        if obj.hide_get() or obj.hide_render:
            continue
        yield obj

def evaluated_mesh(obj, depsgraph):
    obj_eval = obj.evaluated_get(depsgraph)
    mesh_eval = obj_eval.to_mesh()
    return obj_eval, mesh_eval

def collect_collection_mesh_as_tris(scene, depsgraph, collection_name):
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
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    vertices = np.vstack(all_vertices)
    triangles = np.vstack(all_triangles)
    
    return vertices, triangles

def load_input_geometry(filepath):
    mesh = o3d.io.read_triangle_mesh(filepath)
    
    if mesh is not None and not mesh.is_empty() and len(mesh.vertices) > 0:
        return "mesh", mesh

    pcd = o3d.io.read_point_cloud(filepath)
    
    if pcd is not None and not pcd.is_empty():
        return "pcd", pcd

    raise RuntimeError(f"Failed to read PLY: {filepath}")

def compute_distances_to_mesh(points, mesh):
    try:
        mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh_t)
        pts = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
        
        return scene.compute_distance(pts).numpy()
    except Exception:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
        kdtree = o3d.geometry.KDTreeFlann(pcd)
        distances = np.empty(len(points), dtype=np.float64)
        
        for i, p in enumerate(points):
            _, _, d2 = kdtree.search_knn_vector_3d(p, 1)
            distances[i] = np.sqrt(d2[0]) if d2 else float("inf")
        
        return distances

def compute_distances_to_points(points, target_points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(target_points, dtype=np.float64))
    kdtree = o3d.geometry.KDTreeFlann(pcd)
    distances = np.empty(len(points), dtype=np.float64)
    
    for i, p in enumerate(points):
        _, _, d2 = kdtree.search_knn_vector_3d(p, 1)
        distances[i] = np.sqrt(d2[0]) if d2 else float("inf")
    
    return distances

def compute_pairwise_distance_stats(points):
    import math

    pts = np.asarray(points)
    n = len(pts)
    
    if n < 2:
        return (0.0, 0.0, 0.0)

    min_d = float("inf")
    max_d = 0.0
    sum_d = 0.0
    count = n * (n - 1) // 2

    for i in range(n - 1):
        pi = pts[i]
        
        for j in range(i + 1, n):
            pj = pts[j]
            dx = pi[0] - pj[0]
            dy = pi[1] - pj[1]
            dz = pi[2] - pj[2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            sum_d += d
            
            if d < min_d:
                min_d = d
            
            if d > max_d:
                max_d = d

    mean_d = sum_d / count if count else 0.0
    
    return (min_d, max_d, mean_d)

print("[error_analysis] Loading input geometry...")
input_points, input_faces = load_input_ply(INPUT_PLY_PATH)
input_kind, input_geom = load_input_geometry(INPUT_PLY_PATH)
print(f"[error_analysis] Input loaded: {len(input_points)} points, kind={input_kind}")
print("[error_analysis] Building BVH trees...")
bvhs = get_all_bvhtrees()
print("[error_analysis] Computing forward distances...")
errors, labels = compute_errors(input_points, bvhs)

unique_points = np.unique(input_points, axis=0)
num_duplicates = len(input_points) - len(unique_points)
print(f"Number of duplicate points: {num_duplicates}")

min_d_input = max_d_input = mean_d_input = 0.0

if COMPUTE_INPUT_PAIR_STATS:
    print("[error_analysis] Computing input point pair stats...")
    min_d_input, max_d_input, mean_d_input = compute_pairwise_distance_stats(unique_points)

target_object_names = get_collection_object_names(TARGET_COLLECTION)

if not target_object_names:
    print(f"Target collection not found or empty: {TARGET_COLLECTION}")

num_total_points = len(input_points)
num_target_total = sum(1 for l in labels if l in target_object_names)

sum_sq_all = sum(e**2 for e in errors)
sum_sq_target_all = sum(e**2 for e, l in zip(errors, labels) if l in target_object_names)

sum_all = sum(errors)
sum_target_all = sum(e for e, l in zip(errors, labels) if l in target_object_names)

mean_all = sum_all / num_total_points if num_total_points else 0
mean_target_all = sum_target_all / num_target_total if num_target_total else 0

target_points = [p for p, l in zip(input_points, labels) if l in target_object_names]
target_errors = [e for e, l in zip(errors, labels) if l in target_object_names]
target_mask = [l in target_object_names for l in labels]

if WRITE_ERRORS_TXT:
    print("[error_analysis] Writing stats text file...")
    errors_txt_path = os.path.join(BASE_OUT_PATH, "errors.txt")
    with open(errors_txt_path, "a") as f:
        f.write(f"File: {INPUT_PLY_PATH}\n")
        f.write(f"--- All Points ---\n")
        f.write(f"Total points: {num_total_points}\n")
        f.write(f"Target collection points: {num_target_total}\n")
        f.write(f"Sum of squared errors (all): {sum_sq_all:.8f}\n")
        f.write(f"Sum of squared errors (target collection): {sum_sq_target_all:.8f}\n")
        f.write(f"Sum of errors (all): {sum_all:.8f}\n")
        f.write(f"Sum of errors (target collection): {sum_target_all:.8f}\n")
        f.write(f"Mean error (all): {mean_all:.8f}\n")
        f.write(f"Mean error (target collection): {mean_target_all:.8f}\n")
        f.write(f"--- Input Point Pair Distances (Unique) ---\n")
        f.write(f"Min: {min_d_input:.15f}, Max: {max_d_input:.15f}, Mean: {mean_d_input:.15f}\n")
        f.write("-" * 50 + "\n")
        f.write("=" * 50 + "\n")

if CREATE_TETRA_CLOUD:
    print("[error_analysis] Creating tetrahedron cloud...")
    create_colored_tetrahedron_cloud(target_points, target_errors, COLOR_MIN, COLOR_MAX, OBJECT_NAME)

if WRITE_COLORED_PLY:
    print("[error_analysis] Exporting forward colored PLY...")
    export_colored_ply(input_points, errors, COLOR_MIN, COLOR_MAX, FWD_ERROR_PLY_PATH, faces=input_faces)

backward_distances = None
backward_vertices = None
backward_triangles = None

if COMPUTE_BACKWARD_METRIC:
    print("[error_analysis] Computing backward distances (target -> input)...")
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    backward_vertices, backward_triangles = collect_collection_mesh_as_tris(
        scene, depsgraph, TARGET_COLLECTION
    )
    
    if len(backward_vertices) == 0:
        print(f"No mesh vertices found in target collection: {TARGET_COLLECTION}")
    else:
        if input_kind == "mesh":
            backward_distances = compute_distances_to_mesh(backward_vertices, input_geom)
        else:
            input_pts = np.asarray(input_geom.points)
            backward_distances = compute_distances_to_points(backward_vertices, input_pts)

        if WRITE_ERRORS_TXT:
            print("[error_analysis] Writing backward stats...")
            min_b = float(np.min(backward_distances))
            max_b = float(np.max(backward_distances))
            mean_b = float(np.mean(backward_distances))
            with open(errors_txt_path, "a") as f:
                f.write(f"--- Backward (Target Collection -> Input) ---\n")
                f.write(f"Min: {min_b:.8f}, Max: {max_b:.8f}, Mean: {mean_b:.8f}\n")
                f.write("=" * 50 + "\n")

        if WRITE_BACKWARD_PLY:
            print("[error_analysis] Exporting backward colored PLY...")
            export_colored_ply(
                backward_vertices,
                backward_distances,
                COLOR_MIN,
                COLOR_MAX,
                BACKWARD_ERROR_PLY_PATH,
                faces=backward_triangles,
            )
    
    print("[error_analysis] Backward stage complete.")
    
    if input_kind == "pcd":
        del input_pts

del input_geom

if WRITE_HISTOGRAMS:
    print("[error_analysis] Saving histograms...")
    save_histogram(
        errors,
        title='Error Distribution (All Points)',
        out_path=os.path.join(BASE_OUT_PATH, "hist_all_errors.png"),
        bins=100,
        color='blue'
    )

    save_histogram(
        target_errors,
        title=f'Error Distribution (Target: {TARGET_COLLECTION})',
        out_path=os.path.join(BASE_OUT_PATH, f"hist_{TARGET_COLLECTION}_errors.png"),
        bins=100,
        color='red'
    )

    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=100, color='blue', edgecolor='black')
    plt.yscale('log')
    plt.title('Error Distribution (All Points)')
    plt.xlabel('Error')
    plt.ylabel('Count (log scale)')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_OUT_PATH, "hist_all_errors_log.png"))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(target_errors, bins=100, color='red', edgecolor='black')
    plt.yscale('log')
    plt.title(f'Error Distribution (Target: {TARGET_COLLECTION})')
    plt.xlabel('Error')
    plt.ylabel('Count (log scale)')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_OUT_PATH, f"hist_{TARGET_COLLECTION}_errors_log.png"))
    plt.close()

    if COMPUTE_BACKWARD_METRIC and backward_distances is not None:
        save_histogram(
            backward_distances,
            title=f'Backward Error Distribution (Target: {TARGET_COLLECTION})',
            out_path=os.path.join(BASE_OUT_PATH, f"hist_{TARGET_COLLECTION}_backward_errors.png"),
            bins=100,
            color='green'
        )

        plt.figure(figsize=(10, 6))
        plt.hist(backward_distances, bins=100, color='green', edgecolor='black')
        plt.yscale('log')
        plt.title(f'Backward Error Distribution (Target: {TARGET_COLLECTION})')
        plt.xlabel('Error')
        plt.ylabel('Count (log scale)')
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(BASE_OUT_PATH, f"hist_{TARGET_COLLECTION}_backward_errors_log.png"))
        plt.close()

if WRITE_ERRORS_NPZ or WRITE_ERRORS_CSV:
    print("[error_analysis] Exporting error data files...")
    
    run_meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input_ply": INPUT_PLY_PATH,
        "target_collection": TARGET_COLLECTION,
        "vis_color_error_cutoff": VIS_COLOR_ERROR_CUTOFF,
        "num_total_points": num_total_points,
        "num_target_total": num_target_total,
        "mean_all": mean_all,
        "mean_target_all": mean_target_all,
    }
    
    if WRITE_ERRORS_NPZ:
        npz_path = os.path.join(BASE_OUT_PATH, "error_data.npz")
        save_errors_npz(
            npz_path,
            input_points=input_points,
            errors=errors,
            labels=labels,
            target_mask=target_mask,
            target_errors=target_errors,
            backward_vertices=backward_vertices,
            backward_distances=backward_distances,
            meta=run_meta,
        )
    
    if WRITE_ERRORS_CSV:
        csv_path = os.path.join(BASE_OUT_PATH, "error_values.csv")
        save_errors_csv(csv_path, input_points, errors, labels, target_mask)

print("[error_analysis] Done.")

del errors, labels, target_points, target_errors
del input_points, input_faces, unique_points

if COMPUTE_BACKWARD_METRIC:
    del backward_vertices, backward_triangles, backward_distances
