import csv
import json
import os
import glob
import re
from typing import List, Dict, Optional, Tuple
import shutil

from r3d_io import *
from gen_io import *
import transform

import numpy as np

#region General export


def extract_r3d(filename: str, outpath: str, splitSensors: bool = False):
    """
    Exports the r3d file to a folder, that contains:
    - json with intrinsics;
    - json with rig calibration;
    - one or multiple folders with images from sensors;
    - csv with frame data.
    """
    os.makedirs(outpath, exist_ok=True)
    
    with open(filename, "rb") as r3d:
    
        # Read the scan description
        dsc = read_scan_description(r3d)
        
        # Create per sensor folders if needed
        if splitSensors:
            for i in range(dsc.numSensors):
                os.makedirs(os.path.join(outpath, str(i), "color"), exist_ok=True)
                os.makedirs(os.path.join(outpath, str(i), "depth"), exist_ok=True)
        else:
            os.makedirs(os.path.join(outpath, "color"), exist_ok=True)
            os.makedirs(os.path.join(outpath, "depth"), exist_ok=True)
        
        # Intrinsics
        if dsc.intrinsics:
            intrData = []
            for sId, (K, size) in enumerate(zip(dsc.intrinsics, dsc.frameSizes)):
                # Build a dictionary for every sensor
                intrData.append({
                    "Sensor ID": sId,
                    "Image size": {"Width": int(size[0]), "Height": int(size[1])},
                    "K": [[float(x) for x in row] for row in K.tolist()]
                })
            
            # Write intrinsics to a json
            with open(os.path.join(outpath, "intrinsics.json"), "w") as intrJson:
                json.dump(intrData, intrJson, indent=2)
        
        # Calibration
        if dsc.calibrations:
            calData = []
            for idx, T in enumerate(dsc.calibrations):
                calData.append({
                    "Pair index": idx,
                    "T": [[float(x) for x in row] for row in T.tolist()],
                })
            with open(os.path.join(outpath, "calibrations.json"), "w") as calJson:
                json.dump(calData, calJson, indent=2)
        
        # Frame images and frames csv
        with open(os.path.join(outpath, "frames.csv"), "w", newline="") as frCsv:
            writer = csv.writer(frCsv)
            
            writer.writerow([
                "Frame index", "Sensor ID", "Color file", "Depth file",
                "Color time stamp", "Depth time stamp",
                "Pose (row major)"
            ])
            
            writtenPerSensor = [0] * dsc.numSensors

            for frameNum in range(dsc.numFrames):
                frame = read_frame(r3d)
                sId = frame.sensorId
                
                frameId = 0
                
                if splitSensors:
                    frameId = writtenPerSensor[sId]
                else:
                    frameId = frameNum
                
                frame.frameId = frameId
                
                # Create the image filenames
                colorFilename = ""
                depthFilename = ""
                
                if splitSensors:
                    colorFilename = os.path.join(outpath, str(sId), "color", build_color_image_filename(frame))
                    depthFilename = os.path.join(outpath, str(sId), "depth", build_depth_image_filename(frame))
                else:
                    colorFilename = os.path.join(outpath, "color", build_color_image_filename(frame))
                    depthFilename = os.path.join(outpath, "depth", build_depth_image_filename(frame))
                
                # Write images
                write_color_to_file(colorFilename, frame)
                write_depth_to_file(depthFilename, frame)
                
                # Add a line to a csv
                writer.writerow([
                    frameNum, sId, colorFilename, depthFilename,
                    f"{frame.colorT:.6f}", f"{frame.depthT:.6f}",
                    " ".join(f"{v:.6g}" for v in frame.poseM.flatten())
                ])
                
                writtenPerSensor[sId] += 1

#endregion


#region MVS Texturing export


def export_r3d_to_scene(filename: str, outpath: str, splitSensors: bool = False, writeDepth: bool = False, normalizeInrinsics: bool = False, every: int = 1, uniqueId: bool = False):
    """
    Exports the r3d file to a MVS texturing compatible scene folder (+ SeamlessTex, as it is built on top of MVS)
    """
    os.makedirs(outpath, exist_ok=True)
    
    with open(filename, "rb") as r3d:
    
        # Read the scan description
        dsc = read_scan_description(r3d)
        
        if splitSensors:
            for i in range(dsc.numSensors):
                os.makedirs(os.path.join(outpath, str(i)), exist_ok=True)
        
        writtenPerSensor = [0] * dsc.numSensors
        seenPerSensor = [0] * dsc.numSensors
        
        # Frame images and cam files
        for frameNum in range(dsc.numFrames):
            frame = read_frame(r3d)
            sId = frame.sensorId

            if seenPerSensor[sId] % every != 0:
                seenPerSensor[sId] += 1
                continue
            
            frameId = 0
            
            if not uniqueId:
                frameId = writtenPerSensor[sId]
            else:
                frameId = frameNum
            
            frame.frameId = frameId
            
            # Create the image filenames
            colorFilename = ""
            depthFilename = ""
            
            if splitSensors:
                colorFilename = os.path.join(outpath, str(sId), build_color_image_filename(frame))
                depthFilename = os.path.join(outpath, str(sId), build_depth_image_filename(frame))
            else:
                colorFilename = os.path.join(outpath, build_color_image_filename(frame))
                depthFilename = os.path.join(outpath, build_depth_image_filename(frame))
            
            # Write image
            write_color_to_file(colorFilename, frame)
            
            if writeDepth:
                write_depth_to_file(depthFilename, frame)
            
            # Write a cam file
            R, t = transform.invert_transform_rt(frame.poseM)

            fx = dsc.intrinsics[sId][0][0]
            fy = dsc.intrinsics[sId][1][1]
            cx = dsc.intrinsics[sId][0][2]
            cy = dsc.intrinsics[sId][1][2]
            
            if normalizeInrinsics:
                shape = image_tools.decode_color(frame.colorBytes).shape
                h, w = shape[0], shape[1]
                fx, fy, cx, cy = normalize_intrinsics(fx, fy, cx, cy, w, h)
            
            # Create a cam filename
            camFilename = ""
            
            if splitSensors:
                camFilename = os.path.join(outpath, str(sId), build_cam_file_name(frame))
            else:
                camFilename = os.path.join(outpath, build_cam_file_name(frame))
            
            write_cam_file(camFilename, R, t,
                           fx, fy, cx, cy)
            
            writtenPerSensor[sId] += 1
            seenPerSensor[sId] += 1


def export_r3d_to_nvm(filename: str, outpath: str):
    """
    Exports the r3d file to a MVS texturing compatible NVM scene
    """
    os.makedirs(os.path.join(outpath, "images"), exist_ok=True)
    
    with open(filename, "rb") as r3d:
        
        nvmFilename = os.path.join(outpath, "model.nvm")
        
        with open(nvmFilename, "w", encoding="utf-8") as nvm:
            
            # Read the scan description
            dsc = read_scan_description(r3d)
            
            nvm.write("NVM_V3\n\n")
            nvm.write(f"{dsc.numFrames}\n")
            
            # Frame images and cam files
            for frameNum in range(dsc.numFrames):
                frame = read_frame(r3d)
                sId = frame.sensorId
                
                frame.frameId = frameNum
                
                # Create the image filename
                rgbFilenameSh = os.path.join("images", build_color_image_filename(frame))
                rgbFilename = os.path.join(outpath, rgbFilenameSh)
                rgbFilenameSh = rgbFilenameSh.replace("\\", "/")
                
                # Write image
                write_color_to_file(rgbFilename, frame)
                
                # Write a line to the model.nvm
                R, _ = transform.invert_transform_rt(frame.poseM)
                
                qw, qx, qy, qz = transform.rotation_to_quaternion_wxyz(R)
                
                fx = dsc.intrinsics[sId][0][0]
                
                
                
                nvm.write(
                    f"{rgbFilenameSh} {fx:.10f} "
                    f"{qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} "
                    f"{frame.poseM[0][3]:.12g} {frame.poseM[1][3]:.12g} {frame.poseM[2][3]:.12g} "
                    f"0 0\n"
                )


#endregion


#region Open3D export
def intrinsics_block_flat(K: np.ndarray, w: int, h: int) -> Dict:
    Kf = [float(K[0,0]), float(K[1,0]), float(K[2,0]),
          float(K[0,1]), float(K[1,1]), float(K[2,1]),
          float(K[0,2]), float(K[1,2]), float(K[2,2])]
    
    return {
        "class_name": "PinholeCameraIntrinsic",
        "width": w,
        "height": h,
        "intrinsic_matrix": Kf,   # FLAT 9-list
    }


def extrinsic_flat(E: np.ndarray) -> List[float]:
    return [float(x) for x in E.reshape(-1, order="F").tolist()]


def trajectory_json_flat(extrinsics: List[np.ndarray], intrinsicsIds: List[int], intrinsics: List[np.ndarray], w: int, h: int) -> Dict:
    params = []
    
    for intrId, E in zip(intrinsicsIds, extrinsics):
        K = intrinsics[intrId]
        intrBlock = intrinsics_block_flat(K, w, h)
        params.append({
            "class_name": "PinholeCameraParameters",
            "intrinsic": intrBlock,
            "extrinsic": extrinsic_flat(E),
        })
    
    return {
        "class_name": "PinholeCameraTrajectory",
        "parameters": params,
        "version_major": 1,
        "version_minor": 0,
    }


def export_r3d_to_o3d(filename: str, outpath: str, every: int):
    """
    Exports the r3d file to an Open3D color map optimization input folder
    """
    os.makedirs(os.path.join(outpath, "color"), exist_ok=True)
    os.makedirs(os.path.join(outpath, "depth"), exist_ok=True)
    
    with open(filename, "rb") as r3d:
        
        trajectoryFilename = os.path.join(outpath, "trajectory.json")
        # Read the scan description
        dsc = read_scan_description(r3d)
        
        # Initialize the intrinsics ids list
        intrinsicsIds: List[int] = []
        
        # Initialize the extrinsics list
        extrinsics: List[np.ndarray] = []
        
        # Frame images and cam files
        for frameNum in range(dsc.numFrames):
            frame = read_frame(r3d)
            sId = frame.sensorId
            
            # Only keep every every-th
            if frameNum % every != 0:
                continue
            
            frame.frameId = frameNum
            
            # Create the image filename
            colorFilename = os.path.join(outpath, "color", f"frame_{frame.frameId:06d}.jpg")
            depthFilename = os.path.join(outpath, "depth", f"frame_{frame.frameId:06d}.png")
            
            # Write image
            write_color_to_file(colorFilename, frame)
            write_depth_to_file(depthFilename, frame)
            
            # Get extrinsics
            E = transform.invert_transform(frame.poseM)
            
            intrinsicsIds.append(sId)
            extrinsics.append(E)
        
        # Write the trajectory json
        # Assume same image sizes: grab first
        w, h = dsc.frameSizes[0]
        trajectory = trajectory_json_flat(extrinsics, intrinsicsIds, dsc.intrinsics, w, h)
        
        with open(trajectoryFilename, "w") as trajJson:
            json.dump(trajectory, trajJson, indent=2)
            

#endregion

#region Parsers

def frame_index_from_path(path: str) -> int:
    name = os.path.basename(path)
    stem, _ = os.path.splitext(name)
    idx_str = stem.split("_")[1]
    
    return int(idx_str)


def _parse_frame_index(path: str) -> int:
    name = os.path.basename(path)
    match = re.search(r"frame_(\d+)", name)
    
    if not match:
        raise ValueError(f"Unable to parse frame index from {path}")
    
    return int(match.group(1))


def _parse_sensor_id_from_name(name: str) -> int:
    match = re.search(r"_sensor(\d+)", name)
    
    if not match:
        raise ValueError(f"Unable to parse sensor id from {name}")
    
    return int(match.group(1))


def _resolve_color_depth_paths(camPath: str) -> Tuple[str, str]:
    base = os.path.basename(camPath)
    root, _ = os.path.splitext(camPath)
    colorPath = root + ".jpg"

    if base.endswith("_color.cam"):
        depthPath = camPath[:-len("_color.cam")] + "_depth.png"
    else:
        depthPath = root + "_depth.png"

    return colorPath, depthPath


def _infer_split_sensors(scenePath: str) -> bool:
    cams_root = glob.glob(os.path.join(scenePath, "*.cam"))
    cams_sub = glob.glob(os.path.join(scenePath, "*", "*.cam"))

    if cams_root and not cams_sub:
        return False
    
    if cams_sub and not cams_root:
        return True
    
    if cams_root and cams_sub:
        raise ValueError("Ambiguous scene layout: .cam files in root and subfolders. Pass splitSensors explicitly.")

    raise RuntimeError(f"No .cam files found in {scenePath}")


def _collect_cam_paths(scenePath: str, splitSensors: bool) -> List[str]:
    if splitSensors:
        return glob.glob(os.path.join(scenePath, "*", "*.cam"))
    
    return glob.glob(os.path.join(scenePath, "*.cam"))


def _sensor_id_from_cam_path(camPath: str, splitSensors: bool) -> int:
    if splitSensors:
        folder_name = os.path.basename(os.path.dirname(camPath))
        
        if folder_name.isdigit():
            return int(folder_name)
    
    base = os.path.basename(camPath)
    
    try:
        return _parse_sensor_id_from_name(base)
    except ValueError:
        return 0

def _cam_key(camPath: str, splitSensors: bool) -> tuple[int, int]:
    """Forms an id (unique for a scan sequence) for a cam file (sensor id, frame id)"""
    frameId = _parse_frame_index(camPath)
    sensorId = _sensor_id_from_cam_path(camPath, splitSensors)
    
    return (sensorId, frameId)


def _o3d_output_names_from_cam_path(camPath: str, splitSensors: bool) -> Tuple[str, str]:
    sensorId = _sensor_id_from_cam_path(camPath, splitSensors)
    root = os.path.splitext(os.path.basename(camPath))[0]

    if root.endswith("_color"):
        base_no_color = root[:-len("_color")]
    else:
        base_no_color = root

    if "_sensor" not in base_no_color:
        base_no_color = f"{base_no_color}_sensor{sensorId}"

    return f"{base_no_color}_color.jpg", f"{base_no_color}_depth.png"


def _camera_center_from_cam(camPath: str) -> np.ndarray:
    R, t, _, _, _, _, _ = read_cam_file(camPath)
    return -R.T @ t


def _camera_centers_from_r3d(r3dPath: str) -> Dict[tuple[int, int], np.ndarray]:
    centers: Dict[tuple[int, int], np.ndarray] = {}
    
    with open(r3dPath, "rb") as r3d:
        dsc = read_scan_description(r3d)
        
        for frameNum in range(dsc.numFrames):
            frame = read_frame(r3d, frameNum)
            c = frame.poseM[:3, 3].astype(np.float64)
            centers[(frame.sensorId, frame.frameId)] = c
    
    return centers


def _camera_centers_from_pose_json(jsonPath: str) -> Dict[tuple[int, int], np.ndarray]:
    """
    Loads camera centers from pose-export JSON produced by app autorun.
    Expected per-frame fields:
      - sensorId (int)
      - index (int)
      - hasPose (bool)
      - poseCamToWorld (flat 16 row-major)
    """
    with open(jsonPath, "r", encoding="utf-8") as f:
        payload = json.load(f)

    frames = payload.get("frames")
    
    if not isinstance(frames, list):
        raise ValueError(f"Invalid pose JSON: missing 'frames' list in {jsonPath}")

    centers: Dict[tuple[int, int], np.ndarray] = {}
    
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue

        has_pose = bool(frame.get("hasPose", True))
        
        if not has_pose:
            continue

        sensor_id = frame.get("sensorId")
        frame_idx = frame.get("index")
        pose_flat = frame.get("poseCamToWorld")
        
        if sensor_id is None or frame_idx is None or not isinstance(pose_flat, list) or len(pose_flat) != 16:
            continue

        try:
            sid = int(sensor_id)
            fid = int(frame_idx)
            pose = np.asarray(pose_flat, dtype=np.float64).reshape((4, 4))
        except Exception:
            continue

        c = pose[:3, 3].astype(np.float64)
        centers[(sid, fid)] = c

    if not centers:
        raise RuntimeError(f"No valid poses found in pose JSON: {jsonPath}")
    
    return centers


#region Conversion
def convert_scene_to_o3d(scenePath: str, outPath: str, every: int, splitSensors: Optional[bool] = None):
    """
    Convert a texrecon-compatible scene folder (unsplit, with .cam/.jpg/.png files)
    into an Open3D color map optimization input folder.

    Args:
        scenePath (str): path to the existing MVS scene folder
        outPath (str): path to the folder in which the O3D data is created
        every (int): export every 'every'-th frame (0, every, 2*every, ...)
        splitSensors (Optional[bool]): whether to look for per-sensor subfolders.
            If None, infer the scene layout automatically.
    """
    if every <= 0:
        raise ValueError("Parameter 'every' must be >= 1")

    if splitSensors is None:
        splitSensors = _infer_split_sensors(scenePath)

    # Create output folders
    color_out_dir = os.path.join(outPath, "color")
    depth_out_dir = os.path.join(outPath, "depth")
    os.makedirs(color_out_dir, exist_ok=True)
    os.makedirs(depth_out_dir, exist_ok=True)

    trajectoryFilename = os.path.join(outPath, "trajectory.json")

    # Get a list of cam files
    camPaths = _collect_cam_paths(scenePath, splitSensors)
    
    if not camPaths:
        raise RuntimeError(f"No .cam files found in {scenePath}")
    
    camPaths = sorted(camPaths, key=lambda p: (_cam_key(p, splitSensors)[1], _cam_key(p, splitSensors)[0]))

    # For Open3D trajectory
    intrinsicsList: List[np.ndarray] = []
    intrinsicsIds: List[int] = []
    extrinsicsList: List[np.ndarray] = []

    w = h = None  # will be determined from first used color image
    
    for idx, camPath in enumerate(camPaths):
        # Match "every" semantics of export_r3d_to_o3d
        if idx % every != 0:
            continue

        color_src, depth_src = _resolve_color_depth_paths(camPath)

        if not os.path.isfile(color_src):
            raise FileNotFoundError(f"Missing color image: {color_src}")
        
        if not os.path.isfile(depth_src):
            raise FileNotFoundError(f"Missing depth image: {depth_src}")

        # Determine image size once (assume constant over sequence)
        if w is None or h is None:
            color_img = read_color_from_file(color_src)
            h, w = color_img.shape[0], color_img.shape[1]

        # Read .cam file (texrecon SCENE_FOLDER format)
        R, t, fx, fy, cx, cy, distortion = read_denormalized_cam_file(camPath, w, h)

        # Build intrinsic matrix K for this frame
        K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=float)

        # Add to intrinsics list, record its index
        intr_idx = len(intrinsicsList)
        intrinsicsList.append(K)
        intrinsicsIds.append(intr_idx)

        # Build 4x4 extrinsic matrix (world -> camera)
        E = transform.build_transform(R, t)
        extrinsicsList.append(E)

        color_name, depth_name = _o3d_output_names_from_cam_path(camPath, splitSensors)
        color_dst = os.path.join(color_out_dir, color_name)
        
        depth_dst = os.path.join(depth_out_dir, depth_name)

        # Use simple file copy (no re-encoding)
        shutil.copy2(color_src, color_dst)
        shutil.copy2(depth_src, depth_dst)

    if not extrinsicsList:
        raise RuntimeError("No frames selected for export (check 'every' parameter).")

    # Build and write the trajectory.json
    trajectory = trajectory_json_flat(extrinsicsList, intrinsicsIds, intrinsicsList, w, h)

    with open(trajectoryFilename, "w", encoding="utf-8") as trajJson:
        json.dump(trajectory, trajJson, indent=2)


#endregion

#region Scene to r3d
def export_scene_to_r3d(
    scenePath: str,
    outR3dPath: str,
    splitSensors: Optional[bool] = None,
    calibrationsFromR3d: Optional[str] = None,
):
    """
    Packs a texrecon-compatible scene folder (split or unsplit) into an .r3d file.
    """
    if splitSensors is None:
        splitSensors = _infer_split_sensors(scenePath)

    if splitSensors:
        camPaths = glob.glob(os.path.join(scenePath, "*", "*.cam"))
    else:
        camPaths = glob.glob(os.path.join(scenePath, "*.cam"))

    if not camPaths:
        raise RuntimeError(f"No .cam files found in {scenePath}")

    entries = []
    first_pose_per_sensor = {}
    sensor_intrinsics = {}
    sensor_sizes = {}

    for camPath in camPaths:
        frameId = _parse_frame_index(camPath)
        base = os.path.basename(camPath)

        if splitSensors:
            folder_name = os.path.basename(os.path.dirname(camPath))
            if folder_name.isdigit():
                sensorId = int(folder_name)
            else:
                sensorId = _parse_sensor_id_from_name(base)
        else:
            sensorId = _parse_sensor_id_from_name(base)

        colorPath, depthPath = _resolve_color_depth_paths(camPath)

        if not os.path.isfile(colorPath):
            raise FileNotFoundError(f"Missing color image: {colorPath}")
        
        if not os.path.isfile(depthPath):
            raise FileNotFoundError(f"Missing depth image: {depthPath}")

        color_img = read_color_from_file(colorPath)
        h, w = color_img.shape[0], color_img.shape[1]

        if sensorId in sensor_sizes:
            if sensor_sizes[sensorId] != (w, h):
                raise ValueError(f"Inconsistent image size for sensor {sensorId}: {sensor_sizes[sensorId]} vs {(w, h)}")
        else:
            sensor_sizes[sensorId] = (w, h)

        R, t, fx, fy, cx, cy, _ = read_denormalized_cam_file(camPath, w, h)

        K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=float)

        if sensorId in sensor_intrinsics:
            if not np.allclose(sensor_intrinsics[sensorId], K, rtol=0.0, atol=1e-4):
                raise ValueError(f"Inconsistent intrinsics for sensor {sensorId}")
        else:
            sensor_intrinsics[sensorId] = K

        w2c = transform.build_transform(R, t)
        c2w = transform.invert_transform(w2c)

        if sensorId not in first_pose_per_sensor:
            first_pose_per_sensor[sensorId] = c2w

        entries.append((frameId, sensorId, colorPath, depthPath, c2w))

    entries.sort(key=lambda x: (x[0], x[1]))

    max_sensor = max(sid for _, sid, _, _, _ in entries)
    numSensors = max_sensor + 1

    missing = [i for i in range(numSensors) if i not in sensor_intrinsics]
    if missing:
        raise ValueError(f"Missing intrinsics for sensors: {missing}")

    intrinsics = [sensor_intrinsics[i] for i in range(numSensors)]
    frameSizes = [sensor_sizes[i] for i in range(numSensors)]

    calibrations = []
    if numSensors >= 2:
        if calibrationsFromR3d:
            with open(calibrationsFromR3d, "rb") as src:
                src_dsc = read_scan_description(src)
            if src_dsc.numSensors != numSensors:
                raise ValueError(
                    f"Calibration r3d has {src_dsc.numSensors} sensors, expected {numSensors}"
                )
            
            if len(src_dsc.calibrations) != choose(numSensors, 2):
                raise ValueError("Calibration r3d is missing calibration matrices")
            
            calibrations = [np.array(M, dtype=np.float64) for M in src_dsc.calibrations]
        else:
            for i in range(numSensors):
                if i not in first_pose_per_sensor:
                    raise ValueError(f"Missing pose for sensor {i} to compute calibrations")
            
            for i in range(numSensors):
                for j in range(i + 1, numSensors):
                    Ti = first_pose_per_sensor[i]
                    Tj = first_pose_per_sensor[j]
                    Tij = transform.invert_transform(Tj) @ Ti
                    calibrations.append(Tij.astype(np.float64))

    with open(outR3dPath, "wb") as r3d:
        write_scan_description(
            r3d,
            numFrames=len(entries),
            numSensors=numSensors,
            calibrations=calibrations,
            intrinsics=intrinsics,
            frameSizes=frameSizes,
            version=3,
        )

        for frameId, sensorId, colorPath, depthPath, poseM in entries:
            colorBytes = read_img_bytes_from_file(colorPath)
            depthBytes = read_img_bytes_from_file(depthPath)
            frame = Frame(
                frameId=frameId,
                sensorId=sensorId,
                colorBytes=colorBytes,
                depthBytes=depthBytes,
                colorT=0.0,
                depthT=0.0,
                poseM=poseM,
            )
            write_frame(r3d, frame)


#endregion

#region Scene alignment
def umeyama_alignment(
    P: np.ndarray,
    Q: np.ndarray,
    withScale: bool = True,
    weights: Optional[np.ndarray] = None,
):
    """
    Umeyama alignment of two point sets P -> Q.
    Returns (scale, R, t) so that Q ≈ scale * R @ P + t
    """
    if P.shape != Q.shape or P.shape[1] != 3:
        raise ValueError("P and Q must have shape (N, 3)")
    n = P.shape[0]
    
    if n < 3:
        raise ValueError("Need at least 3 points for alignment")

    if weights is None:
        weights = np.ones(n, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if weights.size != n:
            raise ValueError("weights must have length N")
        
        if np.any(weights <= 0):
            raise ValueError("weights must be positive")

    w_sum = float(np.sum(weights))
    
    if w_sum <= 0:
        raise ValueError("weights sum must be positive")
    
    w = weights / w_sum

    mu_P = np.sum(P * w[:, None], axis=0)
    mu_Q = np.sum(Q * w[:, None], axis=0)

    X = P - mu_P
    Y = Q - mu_Q

    cov = Y.T @ (X * w[:, None])
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3)
    
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt

    if withScale:
        var_P = float(np.sum(w[:, None] * (X * X)))
        scale = float(np.sum(D * np.diag(S)) / var_P)
    else:
        scale = 1.0

    t = mu_Q - scale * (R @ mu_P)
    
    return scale, R, t


def align_scene_camera_centers(
    scenePathA: str,
    scenePathB: str,
    splitSensors: Optional[bool] = None,
    withScale: bool = True,
    outTransformPath: Optional[str] = None,
    showPlot: bool = False,
    firstPointWeight: Optional[float] = None,
    plotEqualScale: bool = False,
):
    """
    Align camera centers from two scene folders using Umeyama.
    Returns dict with scale, R, t and distance stats.
    """
    if splitSensors is None:
        splitSensors = _infer_split_sensors(scenePathA)
        otherSplit = _infer_split_sensors(scenePathB)
        
        if otherSplit != splitSensors:
            raise ValueError("Scene layouts differ; pass splitSensors explicitly.")

    camsA = _collect_cam_paths(scenePathA, splitSensors)
    camsB = _collect_cam_paths(scenePathB, splitSensors)
    
    if not camsA or not camsB:
        raise RuntimeError("No .cam files found in one or both scene folders.")

    mapA = { _cam_key(p, splitSensors): p for p in camsA }
    mapB = { _cam_key(p, splitSensors): p for p in camsB }

    keysA = set(mapA.keys())
    keysB = set(mapB.keys())
    
    if keysA != keysB:
        missingA = sorted(keysB - keysA)
        missingB = sorted(keysA - keysB)
        raise ValueError(
            f"Mismatched cam sets. Missing in A: {missingA[:5]} Missing in B: {missingB[:5]}"
        )

    keys = sorted(keysA, key=lambda k: (k[1], k[0]))
    
    P = []
    Q = []
    
    for k in keys:
        P.append(_camera_center_from_cam(mapA[k]))
        Q.append(_camera_center_from_cam(mapB[k]))

    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    weights = None
    
    if firstPointWeight is not None:
        if firstPointWeight <= 0:
            raise ValueError("firstPointWeight must be > 0")
        weights = np.ones(P.shape[0], dtype=np.float64)
        weights[0] = float(firstPointWeight)

    scale, R, t = umeyama_alignment(P, Q, withScale=withScale, weights=weights)
    P_aligned = (scale * (R @ P.T)).T + t

    dists = np.linalg.norm(P_aligned - Q, axis=1)
    
    stats = {
        "count": int(dists.size),
        "min": float(np.min(dists)),
        "max": float(np.max(dists)),
        "mean": float(np.mean(dists)),
        "median": float(np.median(dists)),
    }

    result = {
        "scale": float(scale),
        "R": R.astype(float).tolist(),
        "t": t.astype(float).tolist(),
        "stats": stats,
        "counts": {
            "matched": int(len(keysA)),
            "scene_a_total": int(len(keysA)),
            "scene_b_total": int(len(keysB)),
            "missing_in_a": 0,
            "missing_in_b": 0,
        },
    }

    if outTransformPath:
        with open(outTransformPath, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    if showPlot:
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        except Exception as e:
            raise RuntimeError("matplotlib is required for plotting") from e

        fig = plt.figure()
        
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=6, c="tab:green", label="B (target)")
        ax.scatter(P_aligned[:, 0], P_aligned[:, 1], P_aligned[:, 2], s=6, c="tab:red", label="A aligned")
        ax.scatter(Q[0, 0], Q[0, 1], Q[0, 2], s=60, c="yellow", marker="o", label="B[0]")
        ax.scatter(P_aligned[0, 0], P_aligned[0, 1], P_aligned[0, 2], s=60, c="black", marker="^", label="A[0] aligned")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        if plotEqualScale:
            all_pts = np.vstack([Q, P_aligned])
            mins = all_pts.min(axis=0)
            maxs = all_pts.max(axis=0)
            centers = 0.5 * (mins + maxs)
            half_ranges = 0.5 * (maxs - mins)
            max_half = float(np.max(half_ranges))
            ax.set_xlim(centers[0] - max_half, centers[0] + max_half)
            ax.set_ylim(centers[1] - max_half, centers[1] + max_half)
            ax.set_zlim(centers[2] - max_half, centers[2] + max_half)
            if hasattr(ax, "set_box_aspect"):
                ax.set_box_aspect((1, 1, 1))
        
        ax.legend()
        plt.show()

    return result


def align_r3d_camera_centers(
    r3dPathA: str,
    r3dPathB: str,
    withScale: bool = True,
    outTransformPath: Optional[str] = None,
    showPlot: bool = False,
    firstPointWeight: Optional[float] = None,
    plotEqualScale: bool = False,
):
    centersA = _camera_centers_from_r3d(r3dPathA)
    centersB = _camera_centers_from_r3d(r3dPathB)

    keysA = set(centersA.keys())
    keysB = set(centersB.keys())
    
    if keysA != keysB:
        missingA = sorted(keysB - keysA)
        missingB = sorted(keysA - keysB)
        raise ValueError(
            f"Mismatched r3d frames. Missing in A: {missingA[:5]} Missing in B: {missingB[:5]}"
        )

    keys = sorted(keysA, key=lambda k: (k[1], k[0]))
    
    P = np.asarray([centersA[k] for k in keys], dtype=np.float64)
    Q = np.asarray([centersB[k] for k in keys], dtype=np.float64)

    weights = None
    
    if firstPointWeight is not None:
        if firstPointWeight <= 0:
            raise ValueError("firstPointWeight must be > 0")
        weights = np.ones(P.shape[0], dtype=np.float64)
        weights[0] = float(firstPointWeight)

    scale, R, t = umeyama_alignment(P, Q, withScale=withScale, weights=weights)
    P_aligned = (scale * (R @ P.T)).T + t

    dists = np.linalg.norm(P_aligned - Q, axis=1)
    stats = {
        "count": int(dists.size),
        "min": float(np.min(dists)),
        "max": float(np.max(dists)),
        "mean": float(np.mean(dists)),
        "median": float(np.median(dists)),
    }

    result = {
        "scale": float(scale),
        "R": R.astype(float).tolist(),
        "t": t.astype(float).tolist(),
        "stats": stats,
        "counts": {
            "matched": int(len(keysA)),
            "a_total": int(len(keysA)),
            "b_total": int(len(keysB)),
            "missing_in_a": 0,
            "missing_in_b": 0,
        },
    }

    if outTransformPath:
        with open(outTransformPath, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    if showPlot:
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        except Exception as e:
            raise RuntimeError("matplotlib is required for plotting") from e

        fig = plt.figure()
        
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(Q[:, 0], Q[:, 1], Q[:, 2], s=6, c="tab:green", label="B (target)")
        ax.scatter(P_aligned[:, 0], P_aligned[:, 1], P_aligned[:, 2], s=6, c="tab:red", label="A aligned")
        ax.scatter(Q[0, 0], Q[0, 1], Q[0, 2], s=60, c="yellow", marker="o", label="B[0]")
        ax.scatter(P_aligned[0, 0], P_aligned[0, 1], P_aligned[0, 2], s=60, c="black", marker="^", label="A[0] aligned")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        if plotEqualScale:
            all_pts = np.vstack([Q, P_aligned])
            mins = all_pts.min(axis=0)
            maxs = all_pts.max(axis=0)
            centers = 0.5 * (mins + maxs)
            half_ranges = 0.5 * (maxs - mins)
            max_half = float(np.max(half_ranges))
            ax.set_xlim(centers[0] - max_half, centers[0] + max_half)
            ax.set_ylim(centers[1] - max_half, centers[1] + max_half)
            ax.set_zlim(centers[2] - max_half, centers[2] + max_half)
            if hasattr(ax, "set_box_aspect"):
                ax.set_box_aspect((1, 1, 1))

        ax.legend()
        plt.show()

    return result

# export_r3d_to_scene("E:\Study\Thesis\FBST\data\paca_vel_cor\paca_vel_cor.r3d", "E:\Study\Thesis\FBST\data\paca_vel_cor\SCENE_MVS_DEPTH", False, True, True)
# export_r3d_to_nvm("E:\Study\Thesis\FBST\data\hmscn_vel_cor\hmscn_vel_cor.r3d", "E:\Study\Thesis\FBST\data\hmscn_vel_cor\NVM")
# export_r3d_to_o3d("E:\Study\Thesis\FBST\data\paca_vel_cor\paca_vel_cor.r3d", "E:\Study\Thesis\FBST\data\paca_vel_cor\O3D", 15)
# convert_scene_to_o3d("E:\Study\Thesis\FBST\data\paca_vel_cor/fsnfused_avg_nst_wnorm_34_50_MVS", "E:\Study\Thesis\FBST\data\paca_vel_cor/fsnfused_avg_nst_wnorm_34_50_O3D", 1)
