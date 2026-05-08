import numpy as np
import cv2
from enum import Enum
from typing import Optional


def decode_color(raw: bytes) -> np.ndarray:
    """
    Decode raw into an RGB image
    """
    if raw is None:
        raise ValueError("Frame has no colorBytes set.")

    # Wrap bytes into uint8 array
    nparr = np.frombuffer(raw, dtype=np.uint8)

    # Decode as color (BGR)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode colorBytes with cv2.imdecode.")

    # Convert BGR -> RGB
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = rgb.astype(np.float32) / 255.0
    return rgb


def encode_color(rgb: np.ndarray) -> np.ndarray:
    coluint8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    coluint8 = cv2.cvtColor(coluint8, cv2.COLOR_RGB2BGR)
    return coluint8


def decode_depth(raw: bytes, depthScale: float = 1.) -> np.ndarray:
    """
    Decode raw into a depth array
    """
    if raw is None:
        raise ValueError("Frame has no depthBytes set.")

    # Wrap bytes into uint8 array
    nparr = np.frombuffer(raw, dtype=np.uint8)

    # Decode with IMREAD_UNCHANGED to preserve depth type
    depth_raw = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise ValueError("Failed to decode depthBytes with cv2.imdecode.")

    # If it has channels take the first one
    if depth_raw.ndim == 3:
        depth_raw = depth_raw[..., 0]

    # Convert to float32 and apply scale
    depth = depth_raw.astype(np.float32) * depthScale
    return depth


def encode_depth(depth: np.ndarray, depthScale: float = 1.) -> np.ndarray:
    dout = (depth / depthScale).astype(np.uint16)
    return dout


class ScaleMethod(str, Enum):
    NEAREST = "nearest"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    LANCZOS = "lanczos"

_SCALE_IDENTITY_EPS = 1e-12


def scale_image(
    rgb: np.ndarray,
    scale: float,
    method: ScaleMethod = ScaleMethod.NEAREST,
) -> np.ndarray:
    """
    Upscale an RGB image by a given factor using different methods
    """
    if scale <= 0:
        raise ValueError("scale must be > 0")

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected rgb image with shape (H, W, 3), got {rgb.shape}")

    h, w = rgb.shape[:2]

    # If scale is 1 just return a copy
    if abs(scale - 1.0) <= _SCALE_IDENTITY_EPS:
        return rgb.copy()

    # (width, height) for cv2
    new_size = (int(round(w * scale)), int(round(h * scale)))

    if method == ScaleMethod.NEAREST:
        inter = cv2.INTER_NEAREST
    elif method == ScaleMethod.BILINEAR:
        inter = cv2.INTER_LINEAR
    elif method == ScaleMethod.BICUBIC:
        inter = cv2.INTER_CUBIC
    elif method == ScaleMethod.LANCZOS:
        inter = cv2.INTER_LANCZOS4
    else:
        raise ValueError(f"Unknown method: {method}")

    return cv2.resize(rgb, new_size, interpolation=inter)



def _cast_like_depth(resized_f32: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Cast float32 resized depth back to depth.dtype with rounding/clipping for integers"""
    if np.issubdtype(depth.dtype, np.integer):
        info = np.iinfo(depth.dtype)
        resized_f32 = np.rint(resized_f32)
        resized_f32 = np.clip(resized_f32, info.min, info.max)
        
        return resized_f32.astype(depth.dtype)
    
    return resized_f32.astype(depth.dtype)


def scale_depth(
    depth: np.ndarray,
    scale: float,
    method: ScaleMethod = ScaleMethod.NEAREST,
    *,
    clamp_to_input_valid_range: bool = False,
) -> np.ndarray:
    """
    Scale a single-channel depth image by a given factor using different methods
    """
    if scale <= 0:
        raise ValueError("scale must be > 0")
    
    if depth.ndim != 2:
        raise ValueError(f"Expected depth with shape (H, W), got {depth.shape}")

    h, w = depth.shape
    
    if abs(scale - 1.0) <= _SCALE_IDENTITY_EPS:
        return depth.copy()

    new_size = (int(round(w * scale)), int(round(h * scale)))  # (width, height)

    if method == ScaleMethod.NEAREST:
        inter = cv2.INTER_NEAREST
    elif method == ScaleMethod.BILINEAR:
        inter = cv2.INTER_LINEAR
    elif method == ScaleMethod.BICUBIC:
        inter = cv2.INTER_CUBIC
    elif method == ScaleMethod.LANCZOS:
        inter = cv2.INTER_LANCZOS4
    else:
        raise ValueError(f"Unknown method: {method}")

    # Resize in float32
    d = depth.astype(np.float32)

    # For nearest we resize directly
    if method == ScaleMethod.NEAREST:
        resized = cv2.resize(d, new_size, interpolation=inter)
        return _cast_like_depth(resized, depth)

    # Mask weighted interpolation to prevent invalid pixels bleed
    valid = (d != 0.0).astype(np.float32)  # 1 where valid, 0 where invalid
    d_weighted = d * valid

    d_up = cv2.resize(d_weighted, new_size, interpolation=inter)
    w_up = cv2.resize(valid, new_size, interpolation=inter)

    eps = 1e-6
    out = np.zeros_like(d_up, dtype=np.float32)
    
    ok = w_up > eps
    out[ok] = d_up[ok] / w_up[ok]

    if clamp_to_input_valid_range:
        valid_in = d != 0.0
        
        if np.any(valid_in):
            vmin = float(np.min(d[valid_in]))
            vmax = float(np.max(d[valid_in]))
            out[ok] = np.clip(out[ok], vmin, vmax)

    return _cast_like_depth(out, depth)


def create_depth_value_debug_image(depth: np.ndarray) -> np.ndarray:
    H, W = depth.shape
    vis = np.zeros((H, W, 3), dtype=np.float32)

    valid = np.isfinite(depth) & (depth > 0.0)
    if not np.any(valid):
        vis[:, :, 0] = 0.0
        vis[:, :, 1] = 0.0
        vis[:, :, 2] = 1.0
        return vis

    d_min = depth[valid].min()
    d_max = depth[valid].max()

    if d_max <= d_min:
        intensity = 0.5
        vis[valid, 0] = intensity
        vis[valid, 1] = intensity
        vis[valid, 2] = intensity
    else:
        norm = (depth - d_min) / (d_max - d_min)
        norm = np.clip(norm, 0.0, 1.0)
        vis[:, :, 0] = norm
        vis[:, :, 1] = norm
        vis[:, :, 2] = norm

    vis[~valid, 0] = 0.0
    vis[~valid, 1] = 0.0
    vis[~valid, 2] = 1.0

    return vis


def create_depth_value_debug_image_loop(depth: np.ndarray, depthScale: float) -> np.ndarray:
    """
    Visualize depth as looping grayscale:
      - invalid/no reading -> blue
      - valid depth -> (depth % 256) mapped to grayscale [0..1]
    """
    H, W = depth.shape
    vis = np.zeros((H, W, 3), dtype=np.float32)

    valid = np.isfinite(depth) & (depth > 0.0)

    # Default everything to blue (invalid)
    vis[:, :, 0] = 0.0
    vis[:, :, 1] = 0.0
    vis[:, :, 2] = 1.0

    if not np.any(valid):
        return vis

    # Loop depth values every 256
    # If your depth is float but represents mm, this still works.
    loop = np.mod((1 / depthScale) * depth, 256.0)

    # Map 0..255 -> 0..1 grayscale
    gray = (loop / 255.0).astype(np.float32)

    vis[valid, 0] = gray[valid]
    vis[valid, 1] = gray[valid]
    vis[valid, 2] = gray[valid]

    return vis
