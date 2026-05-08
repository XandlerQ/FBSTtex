#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import glob
import os
import shutil
from typing import Optional, Sequence

import cv2
import numpy as np
from numba import njit

import gen_io
import image_tools


@dataclass(frozen=True)
class _MaskConfig:
    depth_scale: float
    max_depth: Optional[float]
    neighbor_window: int
    neighbor_threshold: Optional[float]
    neighbor_iterations: int
    erosion_window: int
    erosion_iterations: int
    neighbor_kernel: Optional[np.ndarray] = field(init=False)
    neighbor_window_area: int = field(init=False)
    erosion_kernel: Optional[np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        if self.depth_scale <= 0.0:
            raise ValueError(f"depth_scale must be > 0, got {self.depth_scale}")
        
        if self.max_depth is not None and self.max_depth <= 0.0:
            raise ValueError(f"max_depth must be > 0, got {self.max_depth}")

        self._validate_radius("neighbor_window", self.neighbor_window)
        self._validate_radius("erosion_window", self.erosion_window)
        
        if self.neighbor_iterations < 0:
            raise ValueError(f"neighbor_iterations must be >= 0, got {self.neighbor_iterations}")
        
        if self.erosion_iterations < 0:
            raise ValueError(f"erosion_iterations must be >= 0, got {self.erosion_iterations}")

        if self.neighbor_window > 0:
            if self.neighbor_threshold is None:
                raise ValueError("neighbor_threshold must be set when neighbor_window > 0")
            
            if self.neighbor_threshold <= 0.0:
                raise ValueError(f"neighbor_threshold must be > 0, got {self.neighbor_threshold}")

        neighbor_kernel = self._build_square_kernel(self.neighbor_window)
        neighbor_window_area = 0
        
        if neighbor_kernel is not None:
            neighbor_window_area = int(neighbor_kernel.shape[0] * neighbor_kernel.shape[1])

        effective_erosion_radius = int(self.erosion_window) * int(self.erosion_iterations)

        object.__setattr__(self, "neighbor_kernel", neighbor_kernel)
        object.__setattr__(self, "neighbor_window_area", neighbor_window_area)
        object.__setattr__(self, "erosion_kernel", self._build_square_kernel(effective_erosion_radius))

    @staticmethod
    def _validate_radius(name: str, value: int) -> None:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")

    @staticmethod
    def _build_square_kernel(radius: int) -> Optional[np.ndarray]:
        if radius <= 0:
            return None
        
        ksize = 2 * int(radius) + 1
        
        return np.ones((ksize, ksize), dtype=np.uint8)


def _build_depth_lookup(
    depth_folder: str,
) -> dict[str, str]:
    """
    Build a basename lookup for exact color/depth frame pairs.
    """
    depth_paths = glob.glob(os.path.join(depth_folder, "frame_*_depth.png"))
    depth_by_name: dict[str, str] = {}

    for p in depth_paths:
        depth_by_name[os.path.basename(p)] = p

    return depth_by_name


def _candidates_from_mask(mask: np.ndarray) -> np.ndarray:
    """Converts a boolean mask into (y,x) candidate coordinates for numba loops"""
    ys, xs = np.nonzero(mask)
    
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    
    return np.column_stack((ys, xs)).astype(np.int32, copy=False)


@njit(cache=True)
def _numba_neighbor_iteration(
    depth_float: np.ndarray,
    valid_u8: np.ndarray,
    candidates: np.ndarray,
    radius: int,
    threshold: float,
    window_area: int,
) -> np.ndarray:
    """Performs the depth consistency check and invalidates pixels with high depth variation in nbhd"""
    h, w = valid_u8.shape
    out = np.zeros((h, w), dtype=np.uint8)

    # Go over all candidate points
    for idx in range(candidates.shape[0]):
        y = candidates[idx, 0]
        x = candidates[idx, 1]
        
        if valid_u8[y, x] == 0:
            continue

        d = depth_float[y, x]
        dmin = 0.0
        dmax = 0.0
        valid_count = 0
        first_valid = True

        # Perform min/max search in the nbhd
        for dy in range(-radius, radius + 1):
            yy = y + dy
            
            if yy < 0:
                yy = 0
            elif yy >= h:
                yy = h - 1

            for dx in range(-radius, radius + 1):
                xx = x + dx
                
                if xx < 0:
                    xx = 0
                elif xx >= w:
                    xx = w - 1

                if valid_u8[yy, xx] == 0:
                    continue

                value = depth_float[yy, xx]
                
                if first_valid:
                    dmin = value
                    dmax = value
                    first_valid = False
                else:
                    if value < dmin:
                        dmin = value
                    if value > dmax:
                        dmax = value
                valid_count += 1

        # Make sure has any neighbors
        if valid_count <= 1 or valid_count >= window_area:
            continue

        # Invalidate in case both relatively small and big depths are in the nbhd 
        if (dmax - d) > threshold and (d - dmin) > threshold:
            out[y, x] = 1

    return out


def create_validity_mask_from_depth(
    depth: np.ndarray,
    *,
    depth_scale: float = 1.0,
    max_depth: Optional[float] = None,
    neighbor_window: int = 0,
    neighbor_threshold: Optional[float] = None,
    neighbor_iterations: int = 1,
    erosion_window: int = 0,
    erosion_iterations: int = 1,
    mask_config: Optional[_MaskConfig] = None,
) -> np.ndarray:
    """Creates a segmentation mask from depth"""
    
    if depth.ndim != 2:
        raise ValueError(f"Expected depth shape (H, W), got {depth.shape}")

    if mask_config is None:
        mask_config = _MaskConfig(
            depth_scale=float(depth_scale),
            max_depth=max_depth,
            neighbor_window=int(neighbor_window),
            neighbor_threshold=neighbor_threshold,
            neighbor_iterations=int(neighbor_iterations),
            erosion_window=int(erosion_window),
            erosion_iterations=int(erosion_iterations),
        )

    # Convert to float
    depth_float = depth.astype(np.float32, copy=False)
    
    # Scale the depth if necessary
    if mask_config.depth_scale != 1.0:
        depth_float = depth_float * np.float32(mask_config.depth_scale)
    
    # Start the mask as valid pixels
    valid = np.isfinite(depth_float) & (depth_float > 0.0)

    # Remove background
    if mask_config.max_depth is not None:
        valid &= depth_float <= float(mask_config.max_depth)

    # Neighbor consistency check
    if (
        mask_config.neighbor_window > 0
        and mask_config.neighbor_threshold is not None
        and mask_config.neighbor_iterations > 0
    ):
        neighbor_kernel = mask_config.neighbor_kernel
        
        if neighbor_kernel is None:
            raise ValueError("neighbor kernel missing")

        window_area = mask_config.neighbor_window_area
        threshold = float(mask_config.neighbor_threshold)
        valid_u8 = valid.astype(np.uint8)
        
        # Apply a filter to get a number of valid pixels in the nbhd for a given nbhd kernel
        local_valid_count = cv2.filter2D(
            valid_u8, ddepth=cv2.CV_16U, kernel=neighbor_kernel, borderType=cv2.BORDER_REPLICATE
        )
        
        # Create a mask for all valid pixels that have an invalid pixel in the nbhd
        frontier_mask = valid & (local_valid_count < window_area)

        # Perform the depth consistency erosion for a given amount of iterations
        for _ in range(int(mask_config.neighbor_iterations)):
            # Create a list of pixel candidates from the frontier mask
            candidates = _candidates_from_mask(frontier_mask)
            
            if candidates.shape[0] == 0:
                break
            
            # Accelerated script that performs the nbhd erosion
            nbhd_invalid = _numba_neighbor_iteration(
                depth_float,
                valid_u8,
                candidates,
                int(mask_config.neighbor_window),
                threshold,
                int(window_area),
            )
            
            nbhd_removed = int(np.count_nonzero(nbhd_invalid))
            
            if nbhd_removed == 0:
                break

            nbhd_invalid_bool = nbhd_invalid.astype(bool)
            
            valid[nbhd_invalid_bool] = False
            valid_u8[nbhd_invalid_bool] = 0

            # Only pixels with newly invalidated pixels need to be checked
            frontier_mask = cv2.dilate(nbhd_invalid, neighbor_kernel, borderType=cv2.BORDER_CONSTANT) > 0
            frontier_mask &= valid

    # Perform standard erosion
    if mask_config.erosion_window > 0 and mask_config.erosion_iterations > 0:
        erosion_kernel = mask_config.erosion_kernel
        
        if erosion_kernel is not None and np.any(~valid):
            bg_invalid = (~valid).astype(np.uint8)
            dilated_bg = cv2.dilate(bg_invalid, erosion_kernel, borderType=cv2.BORDER_CONSTANT) > 0
            valid &= ~dilated_bg

    return (valid.astype(np.uint8) * 255)


def _depth_for_color(
    color_name: str,
    depth_by_name: dict[str, str],
) -> Optional[str]:
    """
    Select the exact matching depth image for a color image name.
    """
    if color_name.endswith("_color.jpg"):
        depth_name = color_name[: -len("_color.jpg")] + "_depth.png"
        return depth_by_name.get(depth_name)

    return None


def _apply_mask_to_color(
    color_path: str,
    mask_u8: np.ndarray,
    out_color_path: str,
    *,
    invalid_fill_mode: str,
    inpaint_radius: float,
) -> None:
    """Applies the mask to the color, inpainting the unmasked regions"""
    color = gen_io.read_color_from_file(color_path)
    
    if mask_u8.shape != color.shape[:2]:
        mask_u8 = cv2.resize(mask_u8, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    # Pixels to inpaint
    invalid = (mask_u8 == 0)
    
    color_out = color.copy()

    # Inapint the pixels depending on the given method
    if invalid_fill_mode == "inpaint_telea":
        if np.any(invalid):
            # opencv inpaint expects uint8/float32 image and 8-bit mask with non-zero = inpaint region
            color_u8 = np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)
            mask_inpaint = invalid.astype(np.uint8) * 255
            inpainted_u8 = cv2.inpaint(color_u8, mask_inpaint, float(inpaint_radius), cv2.INPAINT_TELEA)
            color_out = inpainted_u8.astype(np.float32) / 255.0
    elif invalid_fill_mode == "inpaint_ns":
        if np.any(invalid):
            color_u8 = np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)
            mask_inpaint = invalid.astype(np.uint8) * 255
            inpainted_u8 = cv2.inpaint(color_u8, mask_inpaint, float(inpaint_radius), cv2.INPAINT_NS)
            color_out = inpainted_u8.astype(np.float32) / 255.0
    elif invalid_fill_mode == "voronoi":
        # Voronoi propagation: each invalid pixel gets the color of its nearest valid pixel
        valid = ~invalid
        
        if np.any(valid):
            # distanceTransformWithLabels computes nearest zero-pixel labels
            # Use 0 for valid seeds and 1 for invalid pixels
            src = np.where(valid, 0, 1).astype(np.uint8)
            _, labels = cv2.distanceTransformWithLabels(
                src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )

            ys, xs = np.nonzero(valid)
            seed_labels = labels[valid]
            unique_labels, first_indices = np.unique(seed_labels, return_index=True)

            max_label = int(labels.max())
            seed_y_by_label = np.full(max_label + 1, -1, dtype=np.int32)
            seed_x_by_label = np.full(max_label + 1, -1, dtype=np.int32)
            seed_y_by_label[unique_labels] = ys[first_indices]
            seed_x_by_label[unique_labels] = xs[first_indices]

            invalid_labels = labels[invalid]
            source_y = seed_y_by_label[invalid_labels]
            source_x = seed_x_by_label[invalid_labels]
            has_source = source_y >= 0
            
            if np.any(has_source):
                invalid_flat = np.flatnonzero(invalid)
                target_indices = invalid_flat[has_source]
                target_y, target_x = np.unravel_index(target_indices, invalid.shape)
                color_out[target_y, target_x] = color[source_y[has_source], source_x[has_source]]
            
            if np.any(~has_source):
                invalid_flat = np.flatnonzero(invalid)
                target_indices = invalid_flat[~has_source]
                target_y, target_x = np.unravel_index(target_indices, invalid.shape)
                color_out[target_y, target_x] = 0.0
        else:
            # no valid seed pixels at all: fallback to black
            color_out[invalid] = 0.0
    else:
        raise ValueError(f"Unknown invalid_fill_mode: {invalid_fill_mode}")

    # Write the result to target
    out_dir = os.path.dirname(os.path.abspath(out_color_path))
    
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    write_ok = cv2.imwrite(out_color_path, image_tools.encode_color(color_out))
    
    if not write_ok:
        raise RuntimeError(f"Failed to write masked color image: {out_color_path}")


def _apply_mask_to_depth_and_save(depth_raw: np.ndarray, mask_u8: np.ndarray, out_depth_path: str) -> None:
    """Applies the validity mask to a raw depth image and writes invalid pixels as zero"""
    if depth_raw.ndim != 2:
        raise ValueError(f"Expected depth shape (H, W), got {depth_raw.shape}")
    
    if mask_u8.shape != depth_raw.shape:
        mask_u8 = cv2.resize(mask_u8, (depth_raw.shape[1], depth_raw.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    depth_out = depth_raw.copy()
    depth_out[mask_u8 == 0] = 0
    out_dir = os.path.dirname(os.path.abspath(out_depth_path))
    
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    write_ok = cv2.imwrite(out_depth_path, depth_out)
    
    if not write_ok:
        raise RuntimeError(f"Failed to write masked depth image: {out_depth_path}")


def process_sequence_folders(
    *,
    depth_folder: str,
    color_folder: str,
    out_folder: str,
    depth_scale: float,
    max_depth: Optional[float],
    neighbor_window: int,
    neighbor_threshold: Optional[float],
    neighbor_iterations: int,
    erosion_window: int,
    erosion_iterations: int,
    invalid_fill_mode: str,
    inpaint_radius: float,
    worker_count: int,
) -> None:
    """Performs sequence preprocessing: depth-based segmentation + inpainting"""
    os.makedirs(out_folder, exist_ok=True)

    # Grab color images
    col_images = sorted(glob.glob(os.path.join(color_folder, "frame_*_color.jpg")))
    
    if not col_images:
        raise RuntimeError(f"No color images found in {color_folder}")

    # Build a depth image lookup
    depth_by_name = _build_depth_lookup(depth_folder)
    col_depth_path: dict[str, str] = {}
    
    # Pair color and depth images
    for color_path in col_images:
        depth_path = _depth_for_color(
            os.path.basename(color_path),
            depth_by_name,
        )
        if depth_path is not None:
            col_depth_path[color_path] = depth_path


    mask_config = _MaskConfig(
        depth_scale=depth_scale,
        max_depth=max_depth,
        neighbor_window=neighbor_window,
        neighbor_threshold=neighbor_threshold,
        neighbor_iterations=neighbor_iterations,
        erosion_window=erosion_window,
        erosion_iterations=erosion_iterations,
    )

    def _process_one(color_path: str) -> tuple[bool, str]:
        """Preprocesses one color image"""
        color_name = os.path.basename(color_path)
        depth_path = col_depth_path.get(color_path)
        
        if depth_path is None:
            return False, f"Skipping {color_name}: no matching depth found in {depth_folder}"

        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        
        if depth_raw is None:
            return False, f"Skipping {color_name}: failed to read depth image {depth_path}"
        if depth_raw.ndim == 3:
            depth_raw = depth_raw[..., 0]

        # Create the mask from the depth image
        mask = create_validity_mask_from_depth(depth_raw, mask_config=mask_config)

        # Apply the created mask to the image
        out_color_path = os.path.join(out_folder, color_name)
        _apply_mask_to_color(
            color_path,
            mask,
            out_color_path,
            invalid_fill_mode=invalid_fill_mode,
            inpaint_radius=inpaint_radius,
        )

        # Copy .cam files along with the processed color
        color_stem, _ = os.path.splitext(color_name)  # e.g. frame_000001_sensor1_color
        cam_name = color_stem + ".cam"
        cam_src = os.path.join(color_folder, cam_name)
        
        if os.path.isfile(cam_src):
            shutil.copy2(cam_src, os.path.join(out_folder, cam_name))

        if color_name.endswith("_color.jpg"):
            local_depth_name = color_name[: -len("_color.jpg")] + "_depth.png"
        else:
            local_depth_name = color_stem + "_depth.png"
        
        # Copy over the depth that is also foreground masked
        out_depth_path = os.path.join(out_folder, local_depth_name)
        _apply_mask_to_depth_and_save(depth_raw, mask, out_depth_path)
        return True, color_name

    # Process color images in parallel
    if worker_count > 1 and len(col_images) > 1:
        with ThreadPoolExecutor(max_workers=min(worker_count, len(col_images))) as executor:
            results = list(executor.map(_process_one, col_images))
    else:
        results = [_process_one(color_path) for color_path in col_images]

    processed = 0
    skipped = 0
    for processed_ok, msg in results:
        if processed_ok:
            processed += 1
        else:
            skipped += 1
            print(msg)

    print(
        f"Done. Processed {processed} color images, skipped {skipped}. "
        f"Output: {out_folder}"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    Parse CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Preprocess MVS sequence: build mask from depth folder and apply it to color folder."
    )
    parser.add_argument("--depth-folder", required=True, help="Folder containing depth PNGs used to build masks.")
    parser.add_argument("--color-folder", required=True, help="Folder containing input RGB JPGs.")
    parser.add_argument("--out-folder", required=True, help="Output folder for masked RGB + copied sidecars.")
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker threads for frame analysis and output processing. 1 disables threading.",
    )
    parser.add_argument("--depth-scale", type=float, default=1.0, help="Depth scale multiplier.")
    parser.add_argument(
        "--max-depth",
        type=float,
        default=None,
        help="Pixels deeper than this (after depth-scale) are invalid.",
    )
    parser.add_argument(
        "--neighbor-window",
        type=int,
        default=0,
        help="Neighbor radius for neighbor-threshold filtering (window is 2*r+1). 0 disables.",
    )
    parser.add_argument(
        "--neighbor-threshold",
        type=float,
        default=None,
        help="Depth difference threshold for neighbor filtering (scaled units).",
    )
    parser.add_argument(
        "--neighbor-iterations",
        type=int,
        default=1,
        help="Number of neighbor-threshold iterations. 0 disables this step.",
    )
    parser.add_argument(
        "--erosion-window",
        type=int,
        default=0,
        help="Background-seeded erosion radius (window is 2*r+1). 0 disables.",
    )
    parser.add_argument(
        "--erosion-iterations",
        type=int,
        default=1,
        help="Number of background-seeded erosion iterations. 0 disables this step.",
    )
    parser.add_argument(
        "--invalid-fill-mode",
        type=str,
        choices=["voronoi", "inpaint_telea", "inpaint_ns"],
        default="inpaint_telea",
        help="How to fill invalid pixels in output color images.",
    )
    parser.add_argument(
        "--inpaint-radius",
        type=float,
        default=3.0,
        help="Inpainting radius (used when --invalid-fill-mode=inpaint_telea).",
    )
    return parser.parse_args(argv)


def main() -> None:
    # Parse CLI args
    args = parse_args()

    if float(args.inpaint_radius) <= 0.0:
        raise ValueError(f"--inpaint-radius must be > 0, got {args.inpaint_radius}")
    if int(args.workers) <= 0:
        raise ValueError(f"--workers must be >= 1, got {args.workers}")

    process_sequence_folders(
        depth_folder=str(args.depth_folder),
        color_folder=str(args.color_folder),
        out_folder=str(args.out_folder),
        depth_scale=float(args.depth_scale),
        max_depth=args.max_depth,
        neighbor_window=int(args.neighbor_window),
        neighbor_threshold=args.neighbor_threshold,
        neighbor_iterations=int(args.neighbor_iterations),
        erosion_window=int(args.erosion_window),
        erosion_iterations=int(args.erosion_iterations),
        invalid_fill_mode=str(args.invalid_fill_mode),
        inpaint_radius=float(args.inpaint_radius),
        worker_count=int(args.workers),
    )


if __name__ == "__main__":
    main()
