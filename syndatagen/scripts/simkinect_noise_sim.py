"""
SimKinect-style depth emulation

Original implementation: https://github.com/ankurhanda/simkinect
"""

from __future__ import annotations

import os
import cv2
import numpy as np


# CONFIG

# Dot pattern image path, must exist when you call add_simkinect_depth_emulation
SIMKINECT_PATTERN_PATH: str = r"E:\Study\Thesis\FBST\syndatagen\scripts\data\kinect-pattern_3x3.png"

# Gaussian pixel shift std dev in pixels (SimKinect default: 0.5 px)
SIMKINECT_GAUSSIAN_SHIFT_STD_PX: float = 0.5

# Disparity quantization toggle (Kinect-like 1/8 stepping)
SIMKINECT_DISCRETIZE_DISPARITY: bool = True
SIMKINECT_DISPARITY_QUANT_STEPS: float = 8.0  # 8 => 1/8 steps

# Stereo baseline in meters (SimKinect uses 0.075 m)
SIMKINECT_BASELINE_M: float = 0.075

# Dot pattern filter window size (SimKinect default: 9). Must be odd and >= 3
SIMKINECT_FILTER_SIZE: int = 9

# Invalid disparity sentinel.
SIMKINECT_INVALID_DISP: float = 99999999.9

# Inlier threshold for dot consistency filter
SIMKINECT_WINDOW_INLIER_DISTANCE: float = 0.1

# Barron/Bohg noise model constants
SIMKINECT_BARRON_CONST: float = 35130.0
SIMKINECT_BARRON_NOISE_STD: float = 1.0 / 6.0

# Depth scaling in Barron model (in [100, 200] in SimKinect code)
SIMKINECT_SCALE_FACTOR: float = 100.0

# Numerical stability epsilon used for divisions
SIMKINECT_EPS: float = 1e-10

# If True, preserve input invalid pixels (depth==0) through the pipeline
# If False, invalid pixels may get mixed by interpolation (closer to naive behavior)
SIMKINECT_PRESERVE_INVALID_INPUT: bool = True


# Internal cache

# Raw pattern loaded from disk (uint8 0..255)
_PATTERN_RAW: np.ndarray | None = None
_PATTERN_RAW_PATH: str | None = None

# Cached tiled pattern for a specific (H,W,size)
_PATTERN_TILED: np.ndarray | None = None
_PATTERN_TILED_KEY: tuple[int, int, int] | None = None


def _require_pattern() -> np.ndarray:
    global _PATTERN_RAW, _PATTERN_RAW_PATH
    
    if not SIMKINECT_PATTERN_PATH:
        raise RuntimeError(
            "SIMKINECT_PATTERN_PATH is empty. Set it to the path of kinect-pattern_3x3.png"
        )
    
    if not os.path.exists(SIMKINECT_PATTERN_PATH):
        raise RuntimeError(f"SIMKINECT_PATTERN_PATH does not exist: {SIMKINECT_PATTERN_PATH}")

    if _PATTERN_RAW is not None and _PATTERN_RAW_PATH == SIMKINECT_PATTERN_PATH:
        return _PATTERN_RAW

    pat = cv2.imread(SIMKINECT_PATTERN_PATH, 0)
    if pat is None:
        raise RuntimeError(f"Failed to load dot pattern with cv2: {SIMKINECT_PATTERN_PATH}")
    _PATTERN_RAW = pat.astype(np.uint8, copy=False)
    _PATTERN_RAW_PATH = SIMKINECT_PATTERN_PATH
    return _PATTERN_RAW


def _get_tiled_pattern(h: int, w: int, size_filt: int) -> np.ndarray:
    """
    Ensure the dot pattern is large enough to support window slicing and modulo tiling
    """
    global _PATTERN_TILED, _PATTERN_TILED_KEY

    key = (h, w, size_filt)
    
    if _PATTERN_TILED is not None and _PATTERN_TILED_KEY == key:
        return _PATTERN_TILED

    pat = _require_pattern()
    ph, pw = pat.shape

    need_h = h + size_filt
    need_w = w + size_filt

    rep_y = int(np.ceil(need_h / max(ph, 1)))
    rep_x = int(np.ceil(need_w / max(pw, 1)))

    tiled = np.tile(pat, (max(rep_y, 1), max(rep_x, 1))).astype(np.uint8, copy=False)
    _PATTERN_TILED = tiled
    _PATTERN_TILED_KEY = key
    return tiled


def add_gaussian_shifts(depth_m: np.ndarray, std_px: float = None, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    depth_m: float32/float64 (H,W) depth in meters
    Returns depth_m shifted by per-pixel Gaussian offsets in x/y (std in pixels)
    """
    if std_px is None:
        std_px = SIMKINECT_GAUSSIAN_SHIFT_STD_PX
    if rng is None:
        rng = np.random.default_rng()

    rows, cols = depth_m.shape
    shifts = rng.normal(0.0, std_px, size=(rows, cols, 2)).astype(np.float32)

    xx = np.linspace(0, cols - 1, cols, dtype=np.float32)
    yy = np.linspace(0, rows - 1, rows, dtype=np.float32)
    xp, yp = np.meshgrid(xx, yy)

    map_x = np.minimum(np.maximum(xp + shifts[:, :, 0], 0.0), cols).astype(np.float32)
    map_y = np.minimum(np.maximum(yp + shifts[:, :, 1], 0.0), rows).astype(np.float32)

    d = depth_m.astype(np.float32, copy=False)

    return cv2.remap(d, map_x, map_y, cv2.INTER_LINEAR)


def filterDisp_tiled(
    disp: np.ndarray,
    dot_pattern_tiled: np.ndarray,
    invalid_disp: float,
    size_filt: int,
    discretize_out: bool,
) -> np.ndarray:
    """
    Per-image SimKinect disparity filter using dot-pattern gating, with tiling behavior.

    disp: float32 (H,W)
    dot_pattern_tiled: uint8 (>= H+size, >= W+size)
    """
    # Precompute weights.
    xx = np.linspace(0, size_filt - 1, size_filt, dtype=np.float32)
    yy = np.linspace(0, size_filt - 1, size_filt, dtype=np.float32)
    xf, yf = np.meshgrid(xx, yy)

    center = int(size_filt / 2.0)
    xf = xf - center
    yf = yf - center

    sqr_radius = (xf ** 2 + yf ** 2)
    vals = sqr_radius * (1.2 ** 2)
    vals[vals == 0] = 1.0
    weights_ = 1.0 / vals

    fill_weights = 1.0 / (1.0 + sqr_radius)
    fill_weights[sqr_radius > size_filt] = -1.0

    h, w = disp.shape

    lim_rows = h - size_filt
    lim_cols = w - size_filt

    out_disp = np.ones_like(disp, dtype=np.float32) * np.float32(invalid_disp)
    interpolation_map = np.zeros_like(disp, dtype=np.float32)

    win_inlier = float(SIMKINECT_WINDOW_INLIER_DISTANCE)

    dot_h, dot_w = dot_pattern_tiled.shape

    base_r = max(dot_h - size_filt, 1)
    base_c = max(dot_w - size_filt, 1)

    for r in range(lim_rows):
        r_dot = r % base_r
        for c in range(lim_cols):
            c_dot = c % base_c

            # Center dot must be "on".
            if dot_pattern_tiled[r_dot + center, c_dot + center] <= 0:
                continue

            window = disp[r:r + size_filt, c:c + size_filt]
            dot_win = dot_pattern_tiled[r_dot:r_dot + size_filt, c_dot:c_dot + size_filt]

            # Treat values < invalid_disp as valid.
            valid_mask = window < invalid_disp
            valid_dots = dot_win[valid_mask]

            n_valids = float(np.sum(valid_dots)) / 255.0
            n_thresh = float(np.sum(dot_win)) / 255.0

            if not (n_valids > n_thresh / 1.2):
                continue

            mean = float(np.mean(window[valid_mask]))
            diffs = np.abs(window - mean) * weights_

            cur_valid_dots = (np.where(valid_mask, dot_win, 0) * np.where(diffs < win_inlier, 1, 0))
            n_valids2 = float(np.sum(cur_valid_dots)) / 255.0

            if not (n_valids2 > n_thresh / 1.2):
                continue

            accu = float(window[center, center])
            
            if not (accu < invalid_disp):
                continue

            if discretize_out:
                out_disp[r + center, c + center] = (
                    np.round(accu * SIMKINECT_DISPARITY_QUANT_STEPS) / SIMKINECT_DISPARITY_QUANT_STEPS
                )
            else:
                out_disp[r + center, c + center] = accu

            interpolation_window = interpolation_map[r:r + size_filt, c:c + size_filt]
            disp_data_window = out_disp[r:r + size_filt, c:c + size_filt]

            substitutes = interpolation_window < fill_weights
            interpolation_window[substitutes] = fill_weights[substitutes]
            disp_data_window[substitutes] = out_disp[r + center, c + center]

    return out_disp


def add_simkinect_depth_emulation(
    depth_mm_u16: np.ndarray,
    *,
    fx: float,
    rng_seed: int | None = None,
) -> np.ndarray:
    """
    SimKinect depth emulation for your Blender pipeline

    Input: depth_mm_u16 is uint16 (H,W) depth in millimeters, 0 = invalid
    Output: uint16 (H,W) depth in millimeters, 0 = invalid
    Needs: SIMKINECT_PATTERN_PATH set to kinect-pattern_3x3.png
    """
    if depth_mm_u16.dtype != np.uint16:
        raise TypeError(f"Expected uint16 depth in mm, got {depth_mm_u16.dtype}")

    rng = np.random.default_rng(rng_seed)

    h, w = depth_mm_u16.shape
    size_filt = int(SIMKINECT_FILTER_SIZE)
    
    if size_filt < 3 or (size_filt % 2) == 0:
        raise ValueError("SIMKINECT_FILTER_SIZE must be an odd integer >= 3 (e.g., 9).")

    depth_m = depth_mm_u16.astype(np.float32) / 1000.0

    valid_in = depth_mm_u16 > 0

    depth_interp = add_gaussian_shifts(depth_m, std_px=SIMKINECT_GAUSSIAN_SHIFT_STD_PX, rng=rng)

    if SIMKINECT_PRESERVE_INVALID_INPUT:
        depth_interp = np.where(valid_in, depth_interp, 0.0).astype(np.float32, copy=False)

    baseline_m = float(SIMKINECT_BASELINE_M)
    disp = (float(fx) * baseline_m) / (depth_interp + float(SIMKINECT_EPS))

    if SIMKINECT_PRESERVE_INVALID_INPUT:
        disp = np.where(depth_interp > 0.0, disp, float(SIMKINECT_INVALID_DISP)).astype(np.float32, copy=False)
    else:
        disp = disp.astype(np.float32, copy=False)

    if SIMKINECT_DISCRETIZE_DISPARITY:
        q = float(SIMKINECT_DISPARITY_QUANT_STEPS)
        disp = np.round(disp * q) / q

    dot_pat = _get_tiled_pattern(h, w, size_filt)
    out_disp = filterDisp_tiled(
        disp=disp,
        dot_pattern_tiled=dot_pat,
        invalid_disp=float(SIMKINECT_INVALID_DISP),
        size_filt=size_filt,
        discretize_out=bool(SIMKINECT_DISCRETIZE_DISPARITY),
    )

    depth_filt = (float(fx) * baseline_m) / (out_disp + float(SIMKINECT_EPS))
    depth_filt = depth_filt.astype(np.float32, copy=False)
    depth_filt[out_disp == float(SIMKINECT_INVALID_DISP)] = 0.0

    sf = float(SIMKINECT_SCALE_FACTOR)
    c = float(SIMKINECT_BARRON_CONST)
    nstd = float(SIMKINECT_BARRON_NOISE_STD)

    noisy_depth = (c / np.round((c / np.round(depth_filt * sf)) + rng.normal(size=(h, w)).astype(np.float32) * nstd + 0.5)) / sf
    noisy_depth = noisy_depth.astype(np.float32, copy=False)

    noisy_depth[depth_filt == 0.0] = 0.0
    
    if SIMKINECT_PRESERVE_INVALID_INPUT:
        noisy_depth[~valid_in] = 0.0

    out_mm = np.clip(noisy_depth * 1000.0, 0.0, 65535.0).astype(np.uint16)
    return out_mm
