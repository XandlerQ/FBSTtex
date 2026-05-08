#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from gen_io import read_img_bytes_from_file
from image_tools import decode_depth


def read_depth_image(path: Path, *, depth_scale: float = 1.0) -> np.ndarray:
    raw = read_img_bytes_from_file(str(path))
    depth = decode_depth(raw, depthScale=depth_scale)
    
    if depth.ndim != 2:
        raise ValueError(f"Expected single-channel depth image at '{path}', got shape {depth.shape}")
    return depth


def match_image_shape(ref: np.ndarray, test: np.ndarray) -> None:
    # metrics are pixelwise
    if ref.shape[:2] != test.shape[:2]:
        raise RuntimeError(
            f"Ref and test have different dimensions: ref={ref.shape[:2]} test={test.shape[:2]}"
        )


def se_error_map(ref_float: np.ndarray, test_float: np.ndarray) -> np.ndarray:
    diff = ref_float - test_float
    
    if diff.ndim == 2:
        return diff * diff
    return np.mean(diff * diff, axis=2)


def create_se_debug_image(
    ref_float: np.ndarray,
    test_float: np.ndarray,
    valid_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Creates a debug image according to the psnr metric"""
    # Red -> high error, green -> low error, blue -> missing
    err = se_error_map(ref_float, test_float)
    h, w = err.shape[:2]

    if valid_mask is None:
        mask = np.ones((h, w), dtype=bool)
    else:
        mask = valid_mask.astype(bool)

    err_valid = err[mask]
    
    if err_valid.size == 0:
        raise ValueError("Valid mask excludes all pixels; cannot create debug image.")

    scale = float(np.percentile(err_valid, 99.0))
    
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.max(err_valid))
    
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    n = np.clip(err / scale, 0.0, 1.0).astype(np.float32)

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = (255.0 * n).astype(np.uint8)
    rgb[..., 1] = (255.0 * (1.0 - n)).astype(np.uint8)

    blue = np.array([0, 0, 255], dtype=np.uint8)
    rgb[~mask] = blue
    
    return rgb

def create_absdiff_debug_image(
    ref_depth: np.ndarray,
    test_depth: np.ndarray,
    valid_mask: Optional[np.ndarray],
    *,
    scale: float,
) -> np.ndarray:
    """Creates a debug image according to the abs depth difference"""
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("--debug-depth-scale must be a finite value > 0")

    ref_float = ref_depth.astype(np.float32, copy=False)
    test_float = test_depth.astype(np.float32, copy=False)

    h, w = ref_float.shape[:2]
    
    if valid_mask is None:
        mask = np.ones((h, w), dtype=bool)
    else:
        mask = valid_mask.astype(bool)

    # absolute metric depth error is normalized by an input scale
    absdiff = np.abs(ref_float - test_float)
    n = np.clip(absdiff / float(scale), 0.0, 1.0).astype(np.float32)

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = (255.0 * n).astype(np.uint8)
    rgb[..., 1] = (255.0 * (1.0 - n)).astype(np.uint8)

    blue = np.array([0, 0, 255], dtype=np.uint8)
    rgb[~mask] = blue
    
    return rgb


def compute_psnr(
    ref: np.ndarray,
    test: np.ndarray,
    *,
    max_val: float,
    valid_mask: Optional[np.ndarray] = None,
    return_debug: bool = False,
) -> Tuple[float, Optional[np.ndarray]]:
    """Computes PSNR metric between 2 images: ref and test"""
    
    ref_float = ref.astype(np.float32, copy=False)
    test_float = test.astype(np.float32, copy=False)
    
    # Compute the difference for all pixels
    diff = ref_float - test_float

    if valid_mask is not None:
        # Apply a given mask
        mask = valid_mask.astype(bool)
        masked_diff = diff[mask] if ref_float.ndim == 2 else diff[mask, :]
        
        
        if masked_diff.size == 0:
            debug_image = np.zeros((ref_float.shape[0], ref_float.shape[1], 3), dtype=np.uint8)
            debug_image[..., 2] = 255
            return float("nan"), debug_image
        
        # Compute MSE
        mse = float(np.mean(masked_diff * masked_diff))
    else:
        mse = float(np.mean(diff * diff))

    # Handle 0 MSE case
    if mse == 0.0:
        debug_image = create_se_debug_image(ref_float, test_float, valid_mask) if return_debug else None
        return float("inf"), debug_image

    # PSNR = 10 log10(peak^2 / mse) in depth units
    psnr = float(10.0 * np.log10((max_val * max_val) / mse))
    debug_image = create_se_debug_image(ref_float, test_float, valid_mask) if return_debug else None
    
    return psnr, debug_image


def list_depth_png_files(folder: str) -> List[Path]:
    """Creates a list of png imges in a folder"""
    p = Path(folder)
    
    if not p.is_dir():
        raise FileNotFoundError(f"Folder does not exist or is not a directory: {folder}")
    
    files = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".png"]
    files.sort(key=lambda x: x.name)
    
    return files


def build_max_valid_mask(
    depth: np.ndarray,
    *,
    max_valid: Optional[float],
) -> np.ndarray:
    """Creates a mask from a depth image: valid and < then max value pixels"""
    ref = depth.astype(np.float32, copy=False)
    mask = np.isfinite(ref) & (ref != 0.0)
    
    if max_valid is not None:
        mask &= ref <= float(max_valid)

    return mask


def apply_depth_mask(
    mask: np.ndarray,
    depth: np.ndarray,
) -> np.ndarray:
    """Applies a mask generated from a given depth image to the base mask"""
    mask_depth_float = depth.astype(np.float32, copy=False)
    mask = mask.astype(bool, copy=True)
    
    # explicit mask depth further restricts the evaluation domain
    mask &= np.isfinite(mask_depth_float) & (mask_depth_float != 0.0)
    
    return mask


def save_jpg(dir: Path, name: str, rgb_uint8: np.ndarray) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    out_path = dir / Path(name).with_suffix(".jpg").name

    # convert to bgrww
    bgr = rgb_uint8[..., ::-1]
    cv2.imwrite(str(out_path), bgr)
    
    return out_path


def count_missing_depth_pixels(depth: np.ndarray) -> int:
    depth_float = depth.astype(np.float32, copy=False)
    
    return int(np.count_nonzero(~np.isfinite(depth_float) | (depth_float == 0.0)))


def count_valid_depth_pixels(depth: np.ndarray) -> int:
    depth_float = depth.astype(np.float32, copy=False)
    
    return int(np.count_nonzero(np.isfinite(depth_float) & (depth_float != 0.0)))


def summarize_numeric(values: Sequence[float | int]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    
    arr = arr[np.isfinite(arr)]
    
    if arr.size == 0:
        return None
    
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute depth PSNR between matching filenames in two folders."
    )
    parser.add_argument("--ref", required=True, help="Reference depth images folder.")
    parser.add_argument("--test", required=True, help="Test depth images folder.")
    parser.add_argument("--out", required=True, help="Output directory for CSVs and stats text files.")
    parser.add_argument(
        "--depth-mask-folder",
        default=None,
        help="Optional folder containing 16-bit PNG mask depth images with the same filenames as ref/test.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write debug visualization JPGs to debug/psnr and debug/depth.",
    )
    parser.add_argument(
        "--debug-depth-scale",
        type=float,
        default=20,
        help="Scale for depth abs-diff debug visualization.",
    )
    parser.add_argument(
        "--depth-max-valid",
        type=float,
        default=None,
        help="Evaluate only pixels where the reference depth is finite, non-zero, and <= this value.",
    )
    parser.add_argument(
        "--depth-max",
        type=float,
        default=65535.0,
        help="Peak value for depth PSNR computation.",
    )
    
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    # Get a list of reference and test images
    ref_files = list_depth_png_files(args.ref)
    test_files = list_depth_png_files(args.test)

    if not ref_files:
        raise RuntimeError(f"No images found in reference folder: {args.ref}")
    
    if not test_files:
        raise RuntimeError(f"No images found in test folder: {args.test}")

    
    ref_map: Dict[str, Path] = {p.name: p for p in ref_files}

    # Get a list of mask depth files if a path is given
    mask_map: Optional[Dict[str, Path]] = None
    
    if args.depth_mask_folder is not None:
        mask_files = list_depth_png_files(args.depth_mask_folder)
        if not mask_files:
            raise RuntimeError(f"No images found in mask folder: {args.depth_mask_folder}")
        mask_map = {p.name: p for p in mask_files}

    # Paths
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    debug_root = out_dir / "debug"
    debug_psnr_dir = debug_root / "psnr"
    debug_depth_dir = debug_root / "depth"

    # Eval result lists
    psnr_values: List[float] = []
    eval_mask_sizes: List[int] = []
    eval_valid_counts: List[int] = []
    eval_invalid_counts: List[int] = []
    eval_invalid_ratios: List[float] = []
    test_total_counts: List[int] = []
    test_valid_counts: List[int] = []
    test_invalid_counts: List[int] = []
    test_invalid_ratios: List[float] = []

    per_image_rows: List[Dict[str, float | int | str]] = []
    matched = 0
    
    
    # Go over all test imagaes
    for test_path in test_files:
        # Grab the filename
        name = test_path.name
        
        # Fins a reference image by filename
        ref_path = ref_map.get(name)
        if ref_path is None:
            print(f"[WARN] No matching reference image for '{name}', skipping.")
            continue

        matched += 1


        ref = read_depth_image(ref_path)
        test = read_depth_image(test_path)
        
        # Make sure that the images have the same size
        match_image_shape(ref, test)

        # Count pixels
        total_pixels = int(test.shape[0] * test.shape[1])
        test_invalid_pixels = count_missing_depth_pixels(test)
        test_valid_pixels = total_pixels - test_invalid_pixels
        test_invalid_ratio = float(test_invalid_pixels / total_pixels) if total_pixels > 0 else float("nan")

        test_total_counts.append(total_pixels)
        test_valid_counts.append(test_valid_pixels)
        test_invalid_counts.append(test_invalid_pixels)
        test_invalid_ratios.append(test_invalid_ratio)

        # Build a mask from the reference (ground truth) depth iamge
        eval_mask = build_max_valid_mask(ref, max_valid=args.depth_max_valid)

        # If explicit masks are given
        if mask_map is not None:
            mask_path = mask_map.get(name)
            
            if mask_path is None:
                raise RuntimeError(
                    f"Mask folder provided but no matching mask image for '{name}' in: {args.depth_mask_folder}"
                )
            
            mask_depth = read_depth_image(mask_path)
            match_image_shape(ref, mask_depth)
            # We apply the explicit mask generated from the given mask depth
            eval_mask = apply_depth_mask(eval_mask, mask_depth)

        # We then make sure that only valid pixels of the test image are considered
        test_valid_mask = np.isfinite(test) & (test != 0.0)
        psnr_mask = eval_mask & test_valid_mask

        # Count pixels in the mask
        eval_mask_size = int(np.count_nonzero(eval_mask))
        eval_valid_pixels = int(np.count_nonzero(psnr_mask))
        eval_invalid_pixels = eval_mask_size - eval_valid_pixels
        eval_invalid_ratio = (
            float(eval_invalid_pixels / eval_mask_size) if eval_mask_size > 0 else float("nan")
        )

        eval_mask_sizes.append(eval_mask_size)
        eval_valid_counts.append(eval_valid_pixels)
        eval_invalid_counts.append(eval_invalid_pixels)
        eval_invalid_ratios.append(eval_invalid_ratio)

        # Compute PSNR and generate debug image
        psnr_val, dbg_psnr = compute_psnr(
            ref,
            test,
            max_val=float(args.depth_max),
            valid_mask=psnr_mask,
            return_debug=bool(args.debug),
        )
        
        psnr_values.append(psnr_val)
        
        per_image_rows.append(
            {
                "image_name": name,
                "depth_psnr_db": psnr_val,
                "eval_mask_pixels": eval_mask_size,
                "eval_valid_test_pixels": eval_valid_pixels,
                "eval_invalid_test_pixels": eval_invalid_pixels,
                "eval_invalid_ratio": eval_invalid_ratio,
                "test_total_pixels": total_pixels,
                "test_valid_pixels": test_valid_pixels,
                "test_invalid_pixels": test_invalid_pixels,
                "test_invalid_ratio": test_invalid_ratio,
            }
        )
        
        # Save PSNR debug image if cli flag is present
        if args.debug and dbg_psnr is not None:
            save_jpg(debug_psnr_dir, name, dbg_psnr)

        # Save abs diff debug image if debug depth scale is given
        if args.debug and args.debug_depth_scale is not None:
            dbg_depth = create_absdiff_debug_image(
                ref, test, psnr_mask, scale=float(args.debug_depth_scale)
            )
            save_jpg(debug_depth_dir, name, dbg_depth)

        psnr_str = f"{psnr_val:.4f}" if np.isfinite(psnr_val) else "nan"
        msg = (
            f"{name} -> DEPTH_PSNR: {psnr_str} dB"
            f" | EVAL_MASK: {eval_mask_size}"
            f" | EVAL_VALID: {eval_valid_pixels}"
            f" | EVAL_INVALID: {eval_invalid_pixels}"
            f" | TEST_INVALID: {test_invalid_pixels}/{total_pixels}"
        )
        print(msg)

    print(f"\nMatched {matched} image pairs.\n")

    if not per_image_rows:
        return

    # Create the per-image csv file
    csv_path = out_dir / "metrics_depth_psnr.csv"
    
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        
        headers = [
            "image_name",
            "depth_psnr_db",
            "eval_mask_pixels",
            "eval_valid_test_pixels",
            "eval_invalid_test_pixels",
            "eval_invalid_ratio",
            "test_total_pixels",
            "test_valid_pixels",
            "test_invalid_pixels",
            "test_invalid_ratio",
        ]
        
        w.writerow(headers)
        
        for row in per_image_rows:
            psnr_val = row["depth_psnr_db"]
            psnr_cell = "nan" if not np.isfinite(float(psnr_val)) else f"{float(psnr_val):.6f}"
            w.writerow(
                [
                    row["image_name"],
                    psnr_cell,
                    row["eval_mask_pixels"],
                    row["eval_valid_test_pixels"],
                    row["eval_invalid_test_pixels"],
                    f"{float(row['eval_invalid_ratio']):.6f}",
                    row["test_total_pixels"],
                    row["test_valid_pixels"],
                    row["test_invalid_pixels"],
                    f"{float(row['test_invalid_ratio']):.6f}",
                ]
            )
    
    print(f"Saved DEPTH_PSNR metrics to: {csv_path}")

    # Compute stats
    psnr_stats = summarize_numeric(psnr_values)
    eval_mask_stats = summarize_numeric(eval_mask_sizes)
    eval_valid_stats = summarize_numeric(eval_valid_counts)
    eval_invalid_stats = summarize_numeric(eval_invalid_counts)
    eval_invalid_ratio_stats = summarize_numeric(eval_invalid_ratios)
    test_total_stats = summarize_numeric(test_total_counts)
    test_valid_stats = summarize_numeric(test_valid_counts)
    test_invalid_stats = summarize_numeric(test_invalid_counts)
    test_invalid_ratio_stats = summarize_numeric(test_invalid_ratios)
    undefined_psnr_count = int(np.count_nonzero(~np.isfinite(np.asarray(psnr_values, dtype=np.float64))))

    # Generate the txt summary
    txt_path = out_dir / "metrics_depth_psnr_stats.txt"
    
    
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("Depth Evaluation Summary\n")
        f.write(f"ref_folder        : {Path(args.ref).resolve()}\n")
        f.write(f"test_folder       : {Path(args.test).resolve()}\n")
        f.write(f"out_folder        : {out_dir.resolve()}\n")
        f.write(f"depth_max         : {float(args.depth_max):g}\n")
        f.write(f"depth_max_valid   : {args.depth_max_valid}\n")
        if args.depth_mask_folder is not None:
            f.write(f"depth_mask_folder : {Path(args.depth_mask_folder).resolve()}\n")
        else:
            f.write("depth_mask_folder : None\n")
        f.write(f"debug_depth_scale : {args.debug_depth_scale}\n\n")

        f.write("PSNR is computed only on pixels that are:\n")
        f.write("1. valid in ref (finite, non-zero)\n")
        f.write("2. within depth_max_valid, if provided\n")
        f.write("3. valid in depth_mask_folder, if provided\n")
        f.write("4. valid in test (finite, non-zero)\n\n")

        if psnr_stats is not None:
            f.write("Depth PSNR stats over defined-image results\n")
            f.write(f"Min   : {psnr_stats['min']:.6f}\n")
            f.write(f"Max   : {psnr_stats['max']:.6f}\n")
            f.write(f"Mean  : {psnr_stats['mean']:.6f}\n")
            f.write(f"Median: {psnr_stats['median']:.6f}\n")
        else:
            f.write("Depth PSNR stats over defined-image results\n")
            f.write("No defined PSNR values were produced.\n")
        f.write(f"Undefined PSNR images: {undefined_psnr_count}\n\n")

        def write_stats_block(title: str, stats: Dict[str, float]) -> None:
            f.write(f"{title}\n")
            f.write(f"Min   : {stats['min']:.6f}\n")
            f.write(f"Max   : {stats['max']:.6f}\n")
            f.write(f"Mean  : {stats['mean']:.6f}\n")
            f.write(f"Median: {stats['median']:.6f}\n\n")

        write_stats_block("Evaluation mask pixel counts", eval_mask_stats)
        write_stats_block("Valid test pixels within evaluation mask", eval_valid_stats)
        write_stats_block("Invalid test pixels within evaluation mask", eval_invalid_stats)
        write_stats_block("Invalid-test ratio within evaluation mask", eval_invalid_ratio_stats)
        write_stats_block("Total test pixel counts", test_total_stats)
        write_stats_block("Valid test pixels over full images", test_valid_stats)
        write_stats_block("Invalid test pixels over full images", test_invalid_stats)
        write_stats_block("Invalid-test ratio over full images", test_invalid_ratio_stats)
    print(f"Saved DEPTH_PSNR summary stats to: {txt_path}")


if __name__ == "__main__":
    main()
