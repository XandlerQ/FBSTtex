from scan_structs import Frame
from pathlib import Path
from typing import Optional, Sequence
import numpy as np

import image_tools

#region Image IO

def write_img_bytes_to_file(filename: str, bytes: bytes):
    """
    Writes all bytes to the given file
    """
    with open(filename, "wb") as img:
        img.write(bytes)

def write_color_to_file(filename: str, frame: Frame):
    """
    Writes all bytes of the color image of the given frame to the given file
    """
    write_img_bytes_to_file(filename, frame.colorBytes)

def write_depth_to_file(filename: str, frame: Frame):
    """
    Writes all bytes of the depth image of the given frame to the given file
    """
    write_img_bytes_to_file(filename, frame.depthBytes)

def read_img_bytes_from_file(filename: str) -> bytes:
    """
    Reads all bytes from the given file
    """
    with open(filename, "rb") as img:
        return img.read()

def read_color_from_file_into_frame(filename: str, frame: Frame):
    """
    Writes all bytes from the given file to the the color image of the frame
    """
    frame.colorBytes = read_img_bytes_from_file(filename)

def read_depth_from_file_into_frame(filename: str, frame: Frame):
    """
    Writes all bytes from the given file to the the depth image of the frame
    """
    frame.depthBytes = read_img_bytes_from_file(filename)

def read_color_from_file(filename: str) -> np.ndarray:
    bts = read_img_bytes_from_file(filename)
    
    return image_tools.decode_color(bts)
   
def read_depth_from_file(filename: str) -> np.ndarray:
    bts = read_img_bytes_from_file(filename)
    
    return image_tools.decode_depth(bts) 

def build_color_image_filename(frame: Frame) -> str:
    return f"frame_{frame.frameId:06d}_sensor{frame.sensorId}_color.jpg"

def build_color_image_filename_no_sensor(frame: Frame) -> str:
    return f"frame_{frame.frameId:06d}_color.jpg"

def build_depth_image_filename(frame: Frame) -> str:
    return f"frame_{frame.frameId:06d}_sensor{frame.sensorId}_depth.png"

def build_depth_image_filename_no_sensor(frame: Frame) -> str:
    return f"frame_{frame.frameId:06d}_depth.png"

#endregion

#region Scene files IO


def write_cam_file(filename: str, R: np.ndarray, t: np.ndarray,
              fx: float, fy: float, cx: float, cy: float,
              distortion=(0., 0.)):
    """
    Write a .cam file in texrecon SCENE_FOLDER format
    """
    aspect = float(fy) / float(fx) if (fx != 0.) else 1.

    d0, d1 = distortion

    with open(filename, "w", encoding="utf-8") as cam:
        cam.write(
            "{:.12g} {:.12g} {:.12g} "
            "{:.12g} {:.12g} {:.12g} "
            "{:.12g} {:.12g} {:.12g} "
            "{:.12g} {:.12g} {:.12g}\n".format(
                t[0], t[1], t[2],
                R[0,0], R[0,1], R[0,2],
                R[1,0], R[1,1], R[1,2],
                R[2,0], R[2,1], R[2,2]
            )
        )
        cam.write(
            "{:.12g} {:.12g} {:.12g} {:.12g} {:.12g} {:.12g}\n".format(
                fx, d0, d1, aspect, cx, cy
            )
        )


def read_cam_file(filename: str):
    """
    Read a .cam file in texrecon SCENE_FOLDER format
    """
    with open(filename, "r", encoding="utf-8") as cam:
        # First line: tx ty tz R00 R01 R02 R10 R11 R12 R20 R21 R22
        line1 = cam.readline()
        
        if not line1:
            raise ValueError("Empty .cam file or missing first line")
        
        vals1 = [float(x) for x in line1.split()]
        
        if len(vals1) != 12:
            raise ValueError(f"Expected 12 values on first line, got {len(vals1)}")

        t = np.array(vals1[:3], dtype=float)
        R = np.array(vals1[3:], dtype=float).reshape(3, 3)

        # Second line: f d0 d1 paspect ppx ppy
        line2 = cam.readline()
        
        if not line2:
            raise ValueError("Missing second line in .cam file")
        
        vals2 = [float(x) for x in line2.split()]
        
        if len(vals2) != 6:
            raise ValueError(f"Expected 6 values on second line, got {len(vals2)}")

        f, d0, d1, paspect, cx, cy = vals2

        fx = f
        fy = f * paspect  # since paspect = fy / fx
        distortion = (d0, d1)

    return R, t, fx, fy, cx, cy, distortion


def normalize_intrinsics(fx: float, fy: float, cx: float, cy: float, w: int, h: int):
    max_dim = max(w, h)
    
    return float(fx) / max_dim, float(fy) / max_dim, float(cx) / w, float(cy) / h


def denormalize_intrinsics(fx: float, fy: float, cx: float, cy: float, w: int, h: int):
    normalized = cx < 1.0
    
    if normalized:
        max_dim = max(w, h)
        fx = fx * max_dim
        fy = fy * max_dim
        cx = cx * w
        cy = cy * h
    
    return float(fx), float(fy), float(cx), float(cy), normalized


def read_denormalized_cam_file(filename: str | Path, w: int, h: int):
    R, t, fx, fy, cx, cy, distortion = read_cam_file(str(filename))
    fx, fy, cx, cy, _ = denormalize_intrinsics(fx, fy, cx, cy, w, h)
    
    return R, t, fx, fy, cx, cy, distortion
    

def build_cam_file_name(frame: Frame) -> str:
    return f"frame_{frame.frameId:06d}_sensor{frame.sensorId}_color.cam"


def build_cam_file_name_no_sensor(frame: Frame) -> str:
    return f"frame_{frame.frameId:06d}_color.cam"


def _normalize_extensions(extensions: Sequence[str]) -> list[str]:
    normalized = []
    
    for ext in extensions:
        cleaned = ext.strip()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        normalized.append(cleaned.lower())
    
    return normalized


def find_matching_file_by_suffix(base_path: str | Path, extensions: Sequence[str]) -> Optional[Path]:
    base = Path(base_path)
    normalized_extensions = _normalize_extensions(extensions)

    for ext in normalized_extensions:
        for candidate_ext in (ext, ext.upper()):
            candidate = base.with_suffix(candidate_ext)
            
            if candidate.exists():
                return candidate
    
    return None


def find_image_for_cam_file(
    cam_filename: str | Path,
    image_extensions: Sequence[str] = ("jpg", "jpeg", "png"),
) -> Optional[Path]:
    return find_matching_file_by_suffix(cam_filename, image_extensions)


def read_image_size(filename: str | Path) -> tuple[int, int]:
    color = read_color_from_file(str(filename))
    
    if color.ndim < 2:
        raise ValueError(f"Unsupported image shape: {color.shape}")
    
    height, width = color.shape[:2]
    
    return int(width), int(height)


def get_scene_color_images(scene_dir: str | Path) -> list[Path]:
    patterns = (
        "*_color.jpg",
        "*_color.jpeg",
        "*_color.png",
        "*_color.JPG",
        "*_color.JPEG",
        "*_color.PNG",
    )
    out: list[Path] = []
    
    scene_path = Path(scene_dir)
    
    for pattern in patterns:
        out.extend(scene_path.glob(pattern))
    
    return sorted(set(out))


def frame_id_from_path(path: str | Path) -> Optional[int]:
    parts = Path(path).stem.split("_")
    
    if len(parts) < 2 or parts[0] != "frame":
        return None
    try:
        return int(parts[1])
    except Exception:
        return None
