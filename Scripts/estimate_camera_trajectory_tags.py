import argparse
import os
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import shutil

import csv

import cv2
import numpy as np

import gen_io
import transform


# accepted apriltag observation with the camera intrinsics needed for reprojection
@dataclass
class Detection:
    frame_idx: int
    tag_id: int
    corners: np.ndarray
    t_cam_tag: np.ndarray
    rvec_cam_tag: np.ndarray
    decision_margin: float
    fx: float
    fy: float
    cx: float
    cy: float
    tag_size: float


def create_apriltag_detector(family: str, nthreads: int, decimate: float):
    """Creates an apriltag detector from pupil_apriltags"""
    try:
        from pupil_apriltags import Detector
    except Exception as exc:
        raise RuntimeError("pupil_apriltags is required for this script: pip install pupil-apriltags") from exc

    return Detector(
        families=family,
        nthreads=nthreads,
        quad_decimate=decimate,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0,
    )


def get_intrinsics_for_rgb(image_path: Path, w: int, h: int) -> Optional[tuple[float, float, float, float]]:
    """Finds a respective .cam file for a given RGB image and returns the intrinsics from it"""
    cam_path = image_path.with_suffix(".cam")
    
    if not cam_path.exists():
        return None
    try:
        _, _, fx, fy, cx, cy, _ = gen_io.read_cam_file(str(cam_path))
        fx, fy, cx, cy, _ = gen_io.denormalize_intrinsics(fx, fy, cx, cy, w, h)
        
        return fx, fy, cx, cy
    except Exception:
        return None


def build_tag_corners_local(tag_size: float) -> np.ndarray:
    """Builds the tag corner coordinates in local coordinates"""
    half = float(tag_size) * 0.5
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )


def tag_pose_from_corners(
    corners: np.ndarray,
    camera_params: tuple[float, float, float, float],
    tag_size: float,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Estimates tag pose from the corners detected in the image using the OpenCV PnP"""
    fx, fy, cx, cy = camera_params

    # Intrinsics
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)
    
    # Build tag coordinates in local space
    tag_abs = build_tag_corners_local(tag_size)
    
    # Coordinates in the image
    img = np.asarray(corners, dtype=np.float64).reshape(4, 2)

    # Select a solver
    flag = cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE
    
    # Opencv solves the tag pose in camera coordinates from its four corners
    ok, rvec, tvec = cv2.solvePnP(tag_abs, img, k, dist, flags=flag)
    
    if not ok:
        return None
    
    return np.asarray(rvec, dtype=np.float64).reshape(3), np.asarray(tvec, dtype=np.float64).reshape(3)


def project_tag_corners(
    T_c_tag: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    tag_size: float,
) -> Optional[np.ndarray]:
    """Projects the tag corners into the image space given a relative transform"""
    obj = build_tag_corners_local(tag_size)
    
    # transform tag corners from local frame into the camera frame before perspective projection
    R = T_c_tag[:3, :3]
    t = T_c_tag[:3, 3]
    
    cam = (R @ obj.T).T + t[None, :]
    z = cam[:, 2]
    
    if np.any(z <= 1e-6):
        return None
    
    u = fx * (cam[:, 0] / z) + cx
    v = fy * (cam[:, 1] / z) + cy
    
    return np.column_stack((u, v))


def compute_view_angle_deg(rvec_cam_tag: np.ndarray) -> float:
    """Computes a viewing angle based on the rotation of the tag"""
    rmat, _ = cv2.Rodrigues(np.asarray(rvec_cam_tag, dtype=np.float64).reshape(3, 1))
    
    tag_normal_cam = rmat @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    
    cosang = float(np.dot(tag_normal_cam, np.array([0.0, 0.0, 1.0], dtype=np.float64)))
    cosang = float(np.clip(cosang, -1.0, 1.0))
    
    return float(np.degrees(np.arccos(cosang)))


def make_frame_stat(
    frame_idx: int,
    image_name: str,
    detected_count: int,
    rejected_margin_count: int,
    rejected_angle_count: int,
    pose_count: int,
) -> dict:
    return {
        "frame_idx": frame_idx,
        "image_name": image_name,
        "detected_count": detected_count,
        "rejected_dm_count": rejected_margin_count,
        "rejected_ang_count": rejected_angle_count,
        "accepted_count": pose_count,
    }


def draw_tag_overlay(
    frame: np.ndarray,
    corners: np.ndarray,
    text: str,
    color: tuple[int, int, int],
) -> None:
    """Draws a tag visualization on a given frame"""
    for i in range(4):
        cv2.line(frame, tuple(corners[i]), tuple(corners[(i + 1) % 4]), color, 2)
    
    cv2.putText(
        frame, text, (corners[0][0], corners[0][1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA
    )


def read_cam_intrinsics_distortion(cam_path: Path):
    _, _, fx, fy, cx, cy, distortion = gen_io.read_cam_file(str(cam_path))
    return fx, fy, cx, cy, distortion


def write_cam_pose(cam_path: Path, R: np.ndarray, t: np.ndarray) -> None:
    fx, fy, cx, cy, distortion = read_cam_intrinsics_distortion(cam_path)
    gen_io.write_cam_file(str(cam_path), R, t, fx, fy, cx, cy, distortion=distortion)


def pose_from_params(x: np.ndarray, base: int) -> np.ndarray:
    return transform.se3_to_transform(x[base : base + 3], x[base + 3 : base + 6])


def set_pose_params(x: np.ndarray, base: int, T: np.ndarray) -> None:
    rvec, t = transform.transform_to_se3(T)
    x[base : base + 3] = rvec
    x[base + 3 : base + 6] = t


def collect_detections(
    scene_dir: Path, args: argparse.Namespace
) -> tuple[list[Detection], int, set[int], list[Path], list[dict]]:
    """Function for tag detection: goes over all images, detects tags in the images, returns all detection info"""
    
    # Get color images from the folder
    images = gen_io.get_scene_color_images(scene_dir)
    
    if not images:
        raise RuntimeError(f"No *_color images found in {scene_dir}")

    # Create the tag detector
    detector = create_apriltag_detector(args.family, args.nthreads, args.decimate)
    print(f"[INFO] Decision margin threshold: {args.min_decision_margin:.2f}")

    # Prep variables
    detections: list[Detection] = []
    seen_tags: set[int] = set()
    total_detected = 0
    total_rejected_margin = 0
    total_rejected_angle = 0
    frame_stats: list[dict] = []

    # GUI window name
    window_name = "Tag Detection Overlay"
    
    # Go over all images
    for frame_idx, image_path in enumerate(images):
        detected_count = 0
        rejected_margin_count = 0
        rejected_angle_count = 0
        pose_count = 0
        
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        
        # Can't read frame: add empty data
        if frame is None:
            print(f"[WARN] [{frame_idx + 1}/{len(images)}] {image_path.name} | unreadable image, skipping")
            frame_stats.append(
                make_frame_stat(frame_idx, image_path.name, detected_count, rejected_margin_count, rejected_angle_count, pose_count)
            )
            continue
        
        h, w = frame.shape[:2]
        # Get intrinsics from .cam file
        intr = get_intrinsics_for_rgb(image_path, w, h)
        
        # Can't read intrinsics: add empty data
        if intr is None:
            print(f"[WARN] [{frame_idx + 1}/{len(images)}] {image_path.name} | missing/invalid .cam, skipping")
            frame_stats.append(
                make_frame_stat(frame_idx, image_path.name, detected_count, rejected_margin_count, rejected_angle_count, pose_count)
            )
            continue

        # Convert to greyscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Detections
        detections = detector.detect(gray, estimate_tag_pose=False)
        
        if not detections:
            # Contrast normalization to recover low contrast tags
            detections = detector.detect(cv2.equalizeHist(gray), estimate_tag_pose=False)

        # Go over all detections
        for det in detections:
            detected_count += 1
            total_detected += 1
            
            tag_id = int(det.tag_id)
            decision_margin = float(getattr(det, "decision_margin", 0.0))

            corners = np.asarray(det.corners, dtype=np.int32)

            # Low decision margin: bad detection, reject the detection
            if decision_margin < args.min_decision_margin:
                rejected_margin_count += 1
                total_rejected_margin += 1
                
                if not args.no_show:
                    draw_tag_overlay(
                        frame,
                        corners,
                        f"ID {tag_id} dm={decision_margin:.1f} [LOW_DM]",
                        (0, 0, 255),
                    )
                    
                continue
                

            tag_size = float(args.tag_size)

            # solvePnP estimates the pose of the tag in the camera space (tag -> cam)
            pose = tag_pose_from_corners(np.asarray(det.corners), intr, tag_size)
            
            if pose is None:
                continue
            
            rvec, tvec = pose
            view_angle_deg = compute_view_angle_deg(rvec)
            
            # Reject detections at sharp angles
            if view_angle_deg > args.max_view_angle_deg:
                rejected_angle_count += 1
                total_rejected_angle += 1
                
                if not args.no_show:
                    draw_tag_overlay(
                        frame,
                        corners,
                        f"ID {tag_id} dm={decision_margin:.1f} ang={view_angle_deg:.1f} [SHARP]",
                        (0, 165, 255),
                    )
                continue

            # Add the detection
            detections.append(
                Detection(
                    frame_idx=frame_idx,
                    tag_id=tag_id,
                    corners=np.asarray(det.corners, dtype=np.float32),
                    rvec_cam_tag=rvec,
                    t_cam_tag=tvec,
                    decision_margin=decision_margin,
                    fx=float(intr[0]),
                    fy=float(intr[1]),
                    cx=float(intr[2]),
                    cy=float(intr[3]),
                    tag_size=float(tag_size),
                )
            )
            
            seen_tags.add(tag_id)
            pose_count += 1
            
            if not args.no_show:
                draw_tag_overlay(
                    frame,
                    corners,
                    f"ID {tag_id} dm={decision_margin:.1f} ang={view_angle_deg:.1f}",
                    (0, 255, 0),
                )
        
        print(
            f"[INFO] [{frame_idx + 1}/{len(images)}] {image_path.name} | "
            f"detected={detected_count} rejected_dm={rejected_margin_count} "
            f"rejected_ang={rejected_angle_count} poses={pose_count}"
        )
        
        frame_stats.append(
            make_frame_stat(frame_idx, image_path.name, detected_count, rejected_margin_count, rejected_angle_count, pose_count)
        )

        if not args.no_show:
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(max(1, args.delay_ms)) & 0xFF
            if key in (ord("q"), 27):
                break

    cv2.destroyAllWindows()
    
    print(
        f"[INFO] Decision-margin filtering summary: dropped={total_rejected_margin} / "
        f"detected={total_detected} ({(100.0 * total_rejected_margin / max(1, total_detected)):.2f}%)"
    )
    
    print(
        f"[INFO] View-angle filtering summary: dropped={total_rejected_angle} / "
        f"detected={total_detected} ({(100.0 * total_rejected_angle / max(1, total_detected)):.2f}%), "
        f"threshold={args.max_view_angle_deg:.1f} deg"
    )
    
    return detections, len(images), seen_tags, images, frame_stats


def initial_pose_estimation(
    detections: list[Detection],
    frames: list[int],
    tag_ids: list[int],
    anchor_frame: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], set[int], set[int]]:
    """Performs initial PnP pose estimation"""
    
    # Dictionaries: store detections given a frame/tag index
    obs_by_frame: dict[int, list[Detection]] = {}
    obs_by_tag: dict[int, list[Detection]] = {}
    
    # Fill the dictionaries using the detections
    for d in detections:
        obs_by_frame.setdefault(d.frame_idx, []).append(d)
        obs_by_tag.setdefault(d.tag_id, []).append(d)


    frame_set = set(frames)
    
    # Camera poses
    # Initialize the pose of the anchor as identity
    T_w_c: dict[int, np.ndarray] = {anchor_frame: np.eye(4, dtype=np.float64)}
    # Tag poses
    T_w_tag: dict[int, np.ndarray] = {}

    # Start with the anchor frame
    frame_queue = deque([anchor_frame])
    
    # While there are frames in the frame queue
    while frame_queue:
        # Grab frame from the queue
        f = frame_queue.popleft()
        # Frame pose
        Twc = T_w_c[f]
        
        # For all observations in the frame
        for d in obs_by_frame.get(f, []):
            # Get the tag pose in the camera space
            T_c_tag = transform.se3_to_transform(d.rvec_cam_tag, d.t_cam_tag)
            
            # If the tag pose was not yet set
            if d.tag_id not in T_w_tag:
                # Set the pose of the tag in the world space to be T_w_tag = T_w_c * T_c_tag
                T_w_tag[d.tag_id] = transform.compose_transforms(Twc, T_c_tag)

            # Grab the tag pose
            Twtag = T_w_tag[d.tag_id]
            
            # For all observations of this tag
            for dd in obs_by_tag.get(d.tag_id, []):
                # If frame pose for the frame of the observation already set: skip
                if dd.frame_idx in T_w_c:
                    continue
                
                # Otherwise grab the transform from the tag to the frame
                T_c_tag2 = transform.se3_to_transform(dd.rvec_cam_tag, dd.t_cam_tag)

                # Set the camera pose as T_w_c = T_w_tag * inv(T_c_tag) = T_w_tag * T_tag_c
                T_w_c[dd.frame_idx] = transform.compose_transforms(Twtag, transform.invert_transform(T_c_tag2))
                frame_queue.append(dd.frame_idx)

    # Determine the connected component for tags/views that contains the anchor frame
    # For our controlled environment should not play any role 
    connected_frames = set(T_w_c.keys()) & frame_set
    connected_tags = set(T_w_tag.keys())

    # Set the pose to identity for the disconnected poses
    for f in frames:
        if f not in T_w_c:
            T_w_c[f] = np.eye(4, dtype=np.float64)
    
    for tid in tag_ids:
        if tid not in T_w_tag:
            T_w_tag[tid] = np.eye(4, dtype=np.float64)

    return T_w_c, T_w_tag, connected_frames, connected_tags


def optimize_global_trajectory(
    detections: list[Detection],
    frames: list[int],
    anchor_frame: int,
    tag_ids: list[int],
    T_w_c_init: dict[int, np.ndarray],
    T_w_tag_init: dict[int, np.ndarray],
    max_nfev: int = 1000,
    verbose_level: int = 2,
) -> dict[int, np.ndarray]:
    """BA pose estimation"""
    try:
        from scipy.optimize import least_squares
        from scipy.sparse import lil_matrix
    except Exception as exc:
        raise RuntimeError("scipy is required. Install with: pip install scipy") from exc

    # Define local indexing
    # for tags
    tag_ids_sorted = sorted(tag_ids)
    tag_to_idx = {tid: i for i, tid in enumerate(tag_ids_sorted)}

    # for views
    cam_var_frames = [f for f in sorted(frames) if f != anchor_frame]
    cam_to_idx = {f: i for i, f in enumerate(cam_var_frames)}

    n_cam = len(cam_var_frames)
    n_tag = len(tag_ids_sorted)

    # Stacked poses
    x0 = np.zeros((6 * n_cam + 6 * n_tag,), dtype=np.float64)

    # Fill x0 with view poses
    for f in cam_var_frames:
        i = cam_to_idx[f]
        set_pose_params(x0, 6 * i, T_w_c_init[f])

    # Fill x0 with tag poses
    tag_offset = 6 * n_cam
    for tid in tag_ids_sorted:
        i = tag_to_idx[tid]
        set_pose_params(x0, tag_offset + 6 * i, T_w_tag_init[tid])

    # Define getters for poses
    def get_Twc(x: np.ndarray, frame_idx: int) -> np.ndarray:
        if frame_idx == anchor_frame:
            # fixing the anchor pose removes the global gauge freedom
            return np.eye(4, dtype=np.float64)
        i = cam_to_idx[frame_idx]
        return pose_from_params(x, 6 * i)

    def get_Twtag(x: np.ndarray, tag_id: int) -> np.ndarray:
        i = tag_to_idx[tag_id]
        return pose_from_params(x, tag_offset + 6 * i)

    # Create a list of observations
    obs = [
        (
            d.frame_idx,
            d.tag_id,
            np.asarray(d.corners, dtype=np.float64),
            float(d.fx),
            float(d.fy),
            float(d.cx),
            float(d.cy),
            float(d.tag_size),
        )
        for d in detections
    ]
    
    # Constraints: 4 corners x (u,v)
    m = 8 * len(obs)  
    # Unknowns: pose params
    n = x0.size

    # Residual equation r = project(inv(T_w_c) * T_w_tag) - corners
    # Sparcity: each observed corner depends only on its camera pose and its tag pose
    jac = lil_matrix((m, n), dtype=np.int8)
    
    # Fill the matrix
    for k, (frame_idx, tag_id, *_) in enumerate(obs):
        row0 = 8 * k
        tag_col0 = tag_offset + 6 * tag_to_idx[tag_id]
        jac[row0 : row0 + 8, tag_col0 : tag_col0 + 6] = 1
        if frame_idx != anchor_frame:
            cam_col0 = 6 * cam_to_idx[frame_idx]
            jac[row0 : row0 + 8, cam_col0 : cam_col0 + 6] = 1

    jac = jac.tocsr()

    def residuals(x: np.ndarray) -> np.ndarray:
        out = np.empty((m,), dtype=np.float64)

        # cache transforms per variable block for this x
        Twc_cache: dict[int, np.ndarray] = {anchor_frame: np.eye(4, dtype=np.float64)}
        inv_Twc_cache: dict[int, np.ndarray] = {anchor_frame: np.eye(4, dtype=np.float64)}
        for f in cam_var_frames:
            Twc = get_Twc(x, f)
            Twc_cache[f] = Twc
            inv_Twc_cache[f] = transform.invert_transform(Twc)

        Twtag_cache: dict[int, np.ndarray] = {}
        for tid in tag_ids_sorted:
            Twtag_cache[tid] = get_Twtag(x, tid)

        for k, (frame_idx, tag_id, corners_obs, fx, fy, cx, cy, tag_size) in enumerate(obs):
            # Convert the optimized world poses into the relative tag -> camera transform
            Tpred_c_tag = transform.compose_transforms(inv_Twc_cache[frame_idx], Twtag_cache[tag_id])

            # Predicted 2d corners are compared directly against measured detector corners
            proj = project_tag_corners(Tpred_c_tag, fx, fy, cx, cy, tag_size)
            row0 = 8 * k
            
            # Invalid projections -> large finite residual
            if proj is None:
                out[row0 : row0 + 8] = 1e3
                continue

            # Residual in pixels
            err = (proj - corners_obs).reshape(-1)
            out[row0 : row0 + 8] = err

        return out

    print(f"[INFO] Optimization problem: vars={n}, residuals={m}, observations={len(obs)}, mode=reprojection_px")
    
    # Huber loss to reduce the effect of outlying detections
    lsq_kwargs = dict(
        method="trf",
        jac_sparsity=jac,
        x_scale="jac",
        loss="huber",
        f_scale=2.0,
        ftol=1e-5,
        max_nfev=int(max_nfev),
        verbose=verbose_level,
    )

    # Parallel finite-difference jacobian evaluations using a thread pool
    cpu_n = max(1, (os.cpu_count() or 1))
    
    try:
        from multiprocessing.pool import ThreadPool

        with ThreadPool(processes=cpu_n) as pool:
            res = least_squares(
                residuals,
                x0,
                workers=pool.map,
                **lsq_kwargs,
            )
    except TypeError:
        # Older SciPy versions do not support wrokers
        print("[WARN] SciPy version does not support `workers`; falling back to single-core optimization.")
        res = least_squares(
            residuals,
            x0,
            **lsq_kwargs,
        )
    except Exception as exc:
        print(f"[WARN] Parallel workers failed ({exc}); falling back to single-core optimization.")
        res = least_squares(
            residuals,
            x0,
            **lsq_kwargs,
        )

    x = res.x
    T_w_c_opt: dict[int, np.ndarray] = {anchor_frame: np.eye(4, dtype=np.float64)}
    
    for f in cam_var_frames:
        i = cam_to_idx[f]
        T_w_c_opt[f] = pose_from_params(x, 6 * i)

    print(f"[INFO] Optimization success: {res.success} | cost={res.cost:.6f} | iters={res.nfev}")
    
    return T_w_c_opt


def export_optimized_scene(
    input_scene_dir: Path,
    output_scene_dir: Path,
    images: list[Path],
    T_w_c_opt: dict[int, np.ndarray],
) -> None:
    """Writes an MVS style scene with estimated poses"""
    input_abs = input_scene_dir.resolve()
    output_abs = output_scene_dir.resolve()

    if input_abs != output_abs:
        # Copy source scene into destination
        shutil.copytree(input_scene_dir, output_scene_dir, dirs_exist_ok=True)

    n_written = 0
    n_missing_cam = 0
    n_missing_pose = 0
    n_invalid_pose_written = 0
    invalid_pose_frames: list[int] = []

    for frame_idx, image_path in enumerate(images):
        rel_image = image_path.relative_to(input_scene_dir)
        out_image = output_scene_dir / rel_image
        out_cam = out_image.with_suffix(".cam")
        
        if not out_cam.exists():
            n_missing_cam += 1
            continue

        T_w_c = T_w_c_opt.get(frame_idx)
        
        # If the pose was not optimized write a cam file that explicitly states missing pose
        if T_w_c is None:
            n_missing_pose += 1
            write_cam_pose(
                out_cam,
                np.full((3, 3), np.nan, dtype=np.float64),
                np.full((3,), np.nan, dtype=np.float64),
            )
            n_invalid_pose_written += 1
            invalid_pose_frames.append(frame_idx)
        # Else write the optimized extrinsics
        else:
            T_w2c = transform.invert_transform(T_w_c)
            R = T_w2c[:3, :3]
            t = T_w2c[:3, 3]

            write_cam_pose(out_cam, R, t)
            n_written += 1

    print(f"[INFO] Exported optimized scene to: {output_scene_dir}")
    print(
        f"[INFO] .cam rewrite summary: written={n_written}, invalid_pose_written={n_invalid_pose_written}, "
        f"missing_cam={n_missing_cam}, missing_pose={n_missing_pose}"
    )
    
    # Additionally write a txt that lists missing poses
    if invalid_pose_frames:
        invalid_txt = output_scene_dir / "invalid_pose_frames.txt"
        with open(invalid_txt, "w", encoding="utf-8") as f:
            for fi in invalid_pose_frames:
                f.write(f"{fi}\n")
        print(f"[INFO] Wrote invalid pose frame list: {invalid_txt}")


def export_frame_visibility_stats_csv(
    output_scene_dir: Path,
    detections: list[Detection],
    frame_stats: list[dict],
) -> Path:
    """Exports a csv with the statistics of visibility"""
    

    per_frame_tags: dict[int, set[int]] = {}
    
    for d in detections:
        per_frame_tags.setdefault(d.frame_idx, set()).add(d.tag_id)

    out_csv = output_scene_dir / "tag_visibility_counts.csv"
    
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame_idx",
                "image_name",
                "detected_count",
                "rejected_dm_count",
                "rejected_ang_count",
                "accepted_count",
                "visible_tag_count",
                "visible_tag_ids",
            ]
        )
        for row in frame_stats:
            frame_idx = int(row["frame_idx"])
            tag_ids = sorted(per_frame_tags.get(frame_idx, set()))
            w.writerow(
                [
                    frame_idx,
                    row.get("image_name", ""),
                    int(row.get("detected_count", 0)),
                    int(row.get("rejected_dm_count", 0)),
                    int(row.get("rejected_ang_count", 0)),
                    int(row.get("accepted_count", 0)),
                    len(tag_ids),
                    ",".join(str(x) for x in tag_ids),
                ]
            )
    
    return out_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Estimate camera trajectory from AprilTags in an MVS scene folder")
    p.add_argument("scene", help="Scene folder containing *_color images and .cam files")
    p.add_argument("--tag-size", type=float, required=True, help="Marker size in meters (single size for all tags)")
    p.add_argument("--family", default="tag36h11", help="AprilTag family")
    p.add_argument("--decimate", type=float, default=1.0)
    p.add_argument("--nthreads", type=int, default=2)
    p.add_argument(
        "--min-decision-margin",
        type=float,
        default=25.0,
        help="Reject detections below this AprilTag decision_margin (default: 25.0)",
    )
    p.add_argument(
        "--max-view-angle-deg",
        type=float,
        default=60.0,
        help="Reject detections whose estimated tag view angle exceeds this value (default: 60 deg)",
    )
    p.add_argument("--no-show", action="store_true", help="Disable detection overlay window")
    p.add_argument("--delay-ms", type=int, default=1)
    p.add_argument(
        "--opt-verbose",
        type=int,
        default=2,
        choices=(0, 1, 2),
        help="scipy least_squares verbosity (0 silent, 2 per-iteration progress)",
    )
    p.add_argument(
        "--max-nfev",
        type=int,
        default=200,
        help="Maximum number of least_squares function evaluations (default: 200)",
    )
    p.add_argument(
        "--min-visible-tags",
        type=int,
        default=4,
        help="Minimum accepted tags per frame required for optimization (default: 4)",
    )
    p.add_argument(
        "--export-scene-dir",
        default=None,
        help="Optional output scene folder path. If set, copies input scene and overwrites .cam extrinsics with optimized poses.",
    )
    
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> Optional[str]:
    checks = (
        (args.tag_size > 0, "--tag-size must be > 0"),
        (args.min_decision_margin >= 0.0, "--min-decision-margin must be >= 0"),
        (0.0 < args.max_view_angle_deg < 90.0, "--max-view-angle-deg must be in (0, 90)"),
        (args.max_nfev > 0, "--max-nfev must be > 0"),
        (args.min_visible_tags >= 1, "--min-visible-tags must be >= 1"),
    )
    
    for ok, msg in checks:
        if not ok:
            return msg

    scene_dir = Path(args.scene)
    
    if not scene_dir.exists() or not scene_dir.is_dir():
        return f"Scene folder not found: {scene_dir}"
    
    return None


def main() -> int:
    args = parse_args()

    scene_dir = Path(args.scene)
    
    # Check the arguments
    validation_error = validate_args(args)
    
    
    if validation_error is not None:
        print(f"[ERROR] {validation_error}")
        return 1

    # Detect tags in the images of the input folder
    try:
        detections, n_frames, seen_tags, images, frame_stats = collect_detections(scene_dir, args)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    if not detections:
        print("[ERROR] No valid tag pose detections found.")
        return 1

    print(f"[INFO] Detections: {len(detections)} | frames: {n_frames} | tags: {len(seen_tags)}")

    # Grab only the frames with more than min_visible_tags tag detections
    accepted_by_frame = {int(r["frame_idx"]): int(r.get("accepted_count", 0)) for r in frame_stats}
    frames = sorted(f for f in range(n_frames) if accepted_by_frame.get(f, 0) >= args.min_visible_tags)
    
    if not frames:
        print(f"[ERROR] No frames satisfy --min-visible-tags={args.min_visible_tags}")
        return 1
    
    # Anchor frame is the zeroth frame of the non-regected frames
    # NOT THE ZEROTH FRAME OF THE CAPTURE
    anchor = frames[0]
    print(
        f"[INFO] Optimization frame filter: using {len(frames)}/{n_frames} frames with "
        f"accepted_tags >= {args.min_visible_tags}; anchor_frame={anchor}"
    )
    
    frame_set = set(frames)
    detections_for_opt = [d for d in detections if d.frame_idx in frame_set]
    opt_tag_ids = sorted({d.tag_id for d in detections_for_opt})

    # Inintial poses by propagating relative tag observations from the anchor frame
    T_w_c_init, T_w_tag_init, connected_frames, connected_tags = initial_pose_estimation(
        detections_for_opt,
        frames,
        opt_tag_ids,
        anchor_frame=anchor,
    )
    
    print(
        f"[INFO] Connected to anchor frame {anchor}: {len(connected_frames)}/{len(frames)} frames, "
        f"{len(connected_tags)}/{len(opt_tag_ids)} tags"
    )

    # Keep only detections in the anchor frame-connected component
    detections_conn = [d for d in detections_for_opt if d.frame_idx in connected_frames and d.tag_id in connected_tags]
    
    if not detections_conn:
        print("[ERROR] No detections in anchor-connected component.")
        return 1
    
    # Do global BA pose optimization
    try:
        T_w_c_opt = optimize_global_trajectory(
            detections_conn,
            sorted(connected_frames),
            anchor,
            sorted(connected_tags),
            T_w_c_init,
            T_w_tag_init,
            max_nfev=args.max_nfev,
            verbose_level=args.opt_verbose,
        )
    
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    # Export the optimized trajectory as an MVS scene
    if args.export_scene_dir:
        try:
            export_optimized_scene(
                input_scene_dir=scene_dir,
                output_scene_dir=Path(args.export_scene_dir),
                images=images,
                T_w_c_opt=T_w_c_opt,
            )
            out_csv = export_frame_visibility_stats_csv(
                output_scene_dir=Path(args.export_scene_dir),
                detections=detections,
                frame_stats=frame_stats,
            )
            print(f"[INFO] Exported per-frame tag visibility stats to: {out_csv}")
        except Exception as exc:
            print(f"[ERROR] Failed to export optimized scene cams: {exc}")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
