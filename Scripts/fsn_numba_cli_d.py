import os
import glob
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import List, Literal

import cv2
import numpy as np
from numba import njit

import gen_io
import image_tools
import transform


VERBOSE = False


def vprint(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


@njit(fastmath=True)
def _backproject(u, v, depth, fx, fy, cx, cy):
    x = (u - cx) / fx * depth
    y = (v - cy) / fy * depth
    z = depth
    return x, y, z


@njit(fastmath=True)
def _apply_transform(T, x, y, z):
    px = T[0, 0] * x + T[0, 1] * y + T[0, 2] * z + T[0, 3]
    py = T[1, 0] * x + T[1, 1] * y + T[1, 2] * z + T[1, 3]
    pz = T[2, 0] * x + T[2, 1] * y + T[2, 2] * z + T[2, 3]
    return px, py, pz


@njit(fastmath=True)
def _project(x, y, z, fx, fy, cx, cy):
    if z <= 0.0:
        return 0.0, 0.0, False
    u = fx * x / z + cx
    v = fy * y / z + cy
    return u, v, True


@njit(fastmath=True)
def _compute_weight(depth, fx, baseline, sigmaD):
    # farther points get down-weighted quadratically
    return fx * baseline / (sigmaD * depth * depth)


SPLAT_BILINEAR = 0
SPLAT_GAUSSIAN_KERNEL = 1
SPLAT_GAUSSIAN_SUBPIXEL = 2


@njit(fastmath=True)
def _bilinear_splat(dstD, dstW, u, v, depth, weight, occlusionThreshold):
    H, W = dstD.shape
    u0 = int(np.floor(u))
    v0 = int(np.floor(v))
    deltaU = u - u0
    deltaV = v - v0

    if u0 < 0 or v0 < 0 or u0 >= W or v0 >= H:
        return

    for dv in (0, 1):
        targetV = v0 + dv
        
        if targetV < 0 or targetV >= H:
            continue
        
        weightV = 1.0 - deltaV if dv == 0 else deltaV

        for du in (0, 1):
            
            targetU = u0 + du
            if targetU < 0 or targetU >= W:
                continue
            
            weightU = 1.0 - deltaU if du == 0 else deltaU
            currentWeight = weightV * weightU * weight
            
            if currentWeight <= 0.0:
                continue

            DOld = dstD[targetV, targetU]
            WOld = dstW[targetV, targetU]
            
            # Simple occlusion handling
            if DOld > 0.0 and depth - DOld > occlusionThreshold:
                continue

            WNew = WOld + currentWeight
            
            # weighted average
            dstD[targetV, targetU] = (WOld * DOld + currentWeight * depth) / WNew
            dstW[targetV, targetU] = WNew


@njit(fastmath=True)
def _gaussian_splat_kernel(dstD, dstW, u, v, depth, weight, occlusionThreshold, kernel, half):
    H, W = dstD.shape
    u0 = int(np.round(u))
    v0 = int(np.round(v))

    if u0 < 0 or v0 < 0 or u0 >= W or v0 >= H:
        return

    # pecomputed gaussian at rounded location
    for dv in range(-half, half + 1):
        targetV = v0 + dv
        
        if targetV < 0 or targetV >= H:
            continue
        
        for du in range(-half, half + 1):
            targetU = u0 + du
            
            if targetU < 0 or targetU >= W:
                continue
            
            currentWeight = weight * kernel[dv + half, du + half]
            
            if currentWeight <= 0.0:
                continue

            DOld = dstD[targetV, targetU]
            WOld = dstW[targetV, targetU]
            
            if DOld > 0.0 and depth - DOld > occlusionThreshold:
                continue

            WNew = WOld + currentWeight
            
            dstD[targetV, targetU] = (WOld * DOld + currentWeight * depth) / WNew
            dstW[targetV, targetU] = WNew


@njit(fastmath=True)
def _gaussian_splat_subpixel(dstD, dstW, u, v, depth, weight, occlusionThreshold, inv2sigma2, half):
    H, W = dstD.shape
    u0 = int(np.round(u))
    v0 = int(np.round(v))
    K = 2 * half + 1

    gx = np.empty(K, dtype=np.float64)
    gy = np.empty(K, dtype=np.float64)

    sumX = 0.0
    sumY = 0.0
    
    # gaussian at true subpixel coordinate
    for i in range(K):
        x = (u0 + (i - half)) - u
        val = np.exp(-(x * x) * inv2sigma2)
        gx[i] = val
        sumX += val
    
    for j in range(K):
        y = (v0 + (j - half)) - v
        val = np.exp(-(y * y) * inv2sigma2)
        gy[j] = val
        sumY += val

    denom = sumX * sumY
    
    if denom <= 1e-5:
        return

    # sumX * sumY separable normalization term
    for j in range(K):
        targetV = v0 + (j - half)
        
        if targetV < 0 or targetV >= H:
            continue
        
        wy = gy[j]

        for i in range(K):
            targetU = u0 + (i - half)
            
            if targetU < 0 or targetU >= W:
                continue

            currentWeight = weight * ((gx[i] * wy) / denom)
            DOld = dstD[targetV, targetU]
            WOld = dstW[targetV, targetU]
            
            if DOld > 0.0 and depth - DOld > occlusionThreshold:
                continue

            WNew = WOld + currentWeight
            dstD[targetV, targetU] = (WOld * DOld + currentWeight * depth) / WNew
            dstW[targetV, targetU] = WNew


@njit(fastmath=True)
def _fuse_depth_core(
    depthImages,
    relTDepth,
    fx, fy, cx, cy,
    fxSR, fySR, cxSR, cySR,
    occlusionThreshold,
    baseline,
    sigmaD,
    HSR, WSR,
    splatMode,
    gaussKernel,
    inv2sigma2,
    gaussHalf,
):
    M, HLR, WLR = depthImages.shape
    DepthSR = np.zeros((HSR, WSR), dtype=np.float32)
    WeightSR = np.zeros((HSR, WSR), dtype=np.float32)

    for frameId in range(M):
        DepthLR = depthImages[frameId]
        T = relTDepth[frameId]

        for v in range(HLR):
            for u in range(WLR):
                depth = DepthLR[v, u]
                
                if depth <= 0.0 or not np.isfinite(depth):
                    continue

                # LR pixel -> LR camera point -> keyframe camera coordinates
                x, y, z = _backproject(u, v, depth, fx, fy, cx, cy)
                px, py, pz = _apply_transform(T, x, y, z)
                
                if pz <= 0.0:
                    continue

                uSR, vSR, ok = _project(px, py, pz, fxSR, fySR, cxSR, cySR)
                
                if not ok:
                    continue

                c = _compute_weight(depth, fx, baseline, sigmaD)
                
                if c <= 0.0:
                    continue

                # diff splat types
                if splatMode == SPLAT_BILINEAR:
                    _bilinear_splat(DepthSR, WeightSR, uSR, vSR, pz, c, occlusionThreshold)
                elif splatMode == SPLAT_GAUSSIAN_KERNEL:
                    _gaussian_splat_kernel(DepthSR, WeightSR, uSR, vSR, pz, c, occlusionThreshold, gaussKernel, gaussHalf)
                else:
                    _gaussian_splat_subpixel(DepthSR, WeightSR, uSR, vSR, pz, c, occlusionThreshold, inv2sigma2, gaussHalf)

    return DepthSR, WeightSR


@dataclass(frozen=True)
class FusionConfig:
    in_folder: str
    out_folder: str
    depthscale: float
    fusion_scale: float
    batch_size: int
    batch_step: int
    max_batch_workers: int
    suffix: str
    export_cam: bool
    mvs_cam_style: bool
    fuse_into_mid: bool
    create_fuse_mask: bool
    splat_method: Literal["bilinear", "gaussian_kernel", "gaussian_subpixel"]
    gauss_ksize: int
    gauss_sigma: float
    occlusion_threshold: float = 0.025
    sigmaD: float = 1.0
    baseline: float = 0.075


@dataclass(frozen=True)
class DepthBatchJob:
    batch_num: int
    out_frame_id: int
    window_start: int
    window_size: int
    step: int
    kfid: int


@dataclass(frozen=True)
class SharedArraySpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass
class SharedArrayHandle:
    spec: SharedArraySpec
    shm: shared_memory.SharedMemory


class KeyframeDepthFuser:
    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        fusionScale: float = 2.0,
        sigmaD: float = 1.0,
        baseline: float = 0.075,
        occlusionThreshold: float = 0.025,
        splatMode: int = SPLAT_GAUSSIAN_SUBPIXEL,
        gaussKernel: np.ndarray | None = None,
        inv2sigma2: float = 1.0,
        gaussHalf: int = 1,
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.WLR = width
        self.HLR = height
        self.scale = fusionScale
        self.fxSR = fusionScale * fx
        self.fySR = fusionScale * fy
        self.cxSR = fusionScale * (cx + 0.5) - 0.5
        self.cySR = fusionScale * (cy + 0.5) - 0.5
        self.WSR = int(round(fusionScale * width))
        self.HSR = int(round(fusionScale * height))
        self.sigmaD = sigmaD
        self.baseline = baseline
        self.occlusionThreshold = occlusionThreshold
        self.splatMode = splatMode
        self.gaussKernel = gaussKernel
        self.inv2sigma2 = inv2sigma2
        self.gaussHalf = gaussHalf

    def fuse_preloaded(self, depthArray: np.ndarray, poseArray: np.ndarray, extrArray: np.ndarray, kfid: int):
        fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
        fxSR, fySR, cxSR, cySR = self.fxSR, self.fySR, self.cxSR, self.cySR
        HSR, WSR = self.HSR, self.WSR

        M = int(depthArray.shape[0])
        vprint("Got a batch of size " + str(M) + " to fuse.")
        vprint("Started preprocessing batch...")

        ffExtr = extrArray[kfid]
        # compute relative transforms from every frame into the chosen keyframe
        relT_depth = np.ascontiguousarray(ffExtr[None, :, :] @ poseArray)
        relT_depth[kfid] = np.eye(4, dtype=np.float32)

        camCenters = poseArray[:, :3, 3]
        keyCenter = camCenters[kfid]
        distances = np.linalg.norm(camCenters - keyCenter[None, :], axis=1).astype(np.float32)
        # Fuse near cameras first, occlusion gate more likely to get the correct foreground
        depthSortIdx = np.argsort(distances).astype(np.int64)

        depthArray_sorted = np.ascontiguousarray(depthArray[depthSortIdx])
        relT_depth_sorted = np.ascontiguousarray(relT_depth[depthSortIdx])
        vprint("Done preprocessing batch!")

        vprint("Started fusing SR depth frame...")
        DepthSR, WeightSR = _fuse_depth_core(
            depthArray_sorted,
            relT_depth_sorted,
            fx, fy, cx, cy,
            fxSR, fySR, cxSR, cySR,
            self.occlusionThreshold,
            self.baseline,
            self.sigmaD,
            HSR, WSR,
            self.splatMode,
            self.gaussKernel,
            self.inv2sigma2,
            self.gaussHalf,
        )
        vprint("Done fusing SR depth frame!")
        return DepthSR, WeightSR


def frame_index_from_path(path: str) -> int:
    name = os.path.basename(path)
    stem, _ = os.path.splitext(name)
    
    return int(stem.split("_")[1])


def make_gaussian_kernel(ksize: int, sigma: float) -> np.ndarray:
    if ksize < 1 or (ksize % 2) == 0:
        raise ValueError(f"gauss_ksize must be odd and >= 1, got {ksize}")
    
    if sigma <= 0.0:
        raise ValueError(f"gauss_sigma must be > 0, got {sigma}")
    
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)).astype(np.float32)
    s = float(kernel.sum())
    
    if s > 0.0:
        kernel /= s
    
    return np.ascontiguousarray(kernel, dtype=np.float32)


def _make_fuser_from_cfg(cfg: FusionConfig, fx: float, fy: float, cx: float, cy: float, W: int, H: int) -> KeyframeDepthFuser:
    gaussKernel = make_gaussian_kernel(cfg.gauss_ksize, cfg.gauss_sigma)
    inv2sigma2 = 1.0 / (2.0 * cfg.gauss_sigma * cfg.gauss_sigma)
    gaussHalf = cfg.gauss_ksize // 2

    if cfg.splat_method == "bilinear":
        splatMode = SPLAT_BILINEAR
    elif cfg.splat_method == "gaussian_kernel":
        splatMode = SPLAT_GAUSSIAN_KERNEL
    else:
        splatMode = SPLAT_GAUSSIAN_SUBPIXEL

    return KeyframeDepthFuser(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=W,
        height=H,
        fusionScale=cfg.fusion_scale,
        sigmaD=cfg.sigmaD,
        baseline=cfg.baseline,
        occlusionThreshold=cfg.occlusion_threshold,
        splatMode=splatMode,
        gaussKernel=gaussKernel,
        inv2sigma2=inv2sigma2,
        gaussHalf=gaussHalf,
    )


def _save_depth_outputs(cfg: FusionConfig, fuser: KeyframeDepthFuser, outFrameId: int, DSR: np.ndarray, extrKey: np.ndarray) -> str:
    depthOutPath = os.path.join(cfg.out_folder, f"frame_{int(outFrameId):06d}_{cfg.suffix}_depth.png")
    cv2.imwrite(depthOutPath, image_tools.encode_depth(DSR, cfg.depthscale))

    if cfg.create_fuse_mask:
        depthValueVis = image_tools.create_depth_value_debug_image_loop(DSR, cfg.depthscale)
        depthValueMaskOutPath = os.path.join(
            cfg.out_folder,
            "debug",
            "depth",
            "values",
            f"frame_{int(outFrameId):06d}_{cfg.suffix}_depth.jpg",
        )
        cv2.imwrite(depthValueMaskOutPath, image_tools.encode_color(depthValueVis))

    if cfg.export_cam:
        camOutPath = os.path.join(cfg.out_folder, f"frame_{int(outFrameId):06d}_{cfg.suffix}_color.cam")
        Rkey = extrKey[:3, :3]
        tkey = extrKey[:3, 3]
        
        if cfg.mvs_cam_style:
            gen_io.write_cam_file(
                camOutPath,
                Rkey,
                tkey,
                fuser.fxSR / max(fuser.WSR, fuser.HSR),
                fuser.fySR / max(fuser.WSR, fuser.HSR),
                fuser.cxSR / fuser.WSR,
                fuser.cySR / fuser.HSR,
            )
        else:
            gen_io.write_cam_file(camOutPath, Rkey, tkey, fuser.fxSR, fuser.fySR, fuser.cxSR, fuser.cySR)

    return f"Saved fused depth keyframe at LR frame {int(outFrameId):06d} -> {os.path.basename(depthOutPath)}"


def _create_shared_array(array: np.ndarray) -> SharedArrayHandle:
    sharedMem = shared_memory.SharedMemory(create=True, size=array.nbytes)
    sharedMemArray = np.ndarray(array.shape, dtype=array.dtype, buffer=sharedMem.buf)
    # copy array into the shared memory for all workers to use
    sharedMemArray[...] = array
    spec = SharedArraySpec(name=sharedMem.name, shape=array.shape, dtype=np.dtype(array.dtype).str)
    
    return SharedArrayHandle(spec=spec, shm=sharedMem)


def _open_shared_array(spec: SharedArraySpec) -> tuple[shared_memory.SharedMemory, np.ndarray]:
    sharedMem = shared_memory.SharedMemory(name=spec.name)
    array = np.ndarray(spec.shape, dtype=np.dtype(spec.dtype), buffer=sharedMem.buf)
    
    return sharedMem, array


def _cleanup_shared_handles(handles: List[SharedArrayHandle]) -> None:
    for handle in handles:
        try:
            handle.shm.close()
        finally:
            handle.shm.unlink()


def _resolve_depth_path(camPath: str) -> str:
    root, _ = os.path.splitext(camPath)
    colorPath = root + ".jpg"
    
    if colorPath.endswith("_color.jpg"):
        return colorPath[: -len("_color.jpg")] + "_depth.png"
    
    nameNoExt, _ = os.path.splitext(colorPath)
    
    return nameNoExt + "_depth.png"


def _prepare_sequence(cfg: FusionConfig):
    """Prepares the sequence by reading depth images and .cam files, returning all info in arrays"""
    camPaths = glob.glob(os.path.join(cfg.in_folder, "frame_*.cam"))
    
    if not camPaths:
        raise RuntimeError(f"No .cam files found in {cfg.in_folder}")
    
    camPaths = sorted(camPaths, key=frame_index_from_path)

    _, _, fx, fy, cx, cy, _ = gen_io.read_cam_file(camPaths[0])
    depthImage0 = cfg.depthscale * gen_io.read_depth_from_file(_resolve_depth_path(camPaths[0]))
    
    H = int(depthImage0.shape[0])
    W = int(depthImage0.shape[1])

    print(f"Fusing depth images from {cfg.in_folder} into {cfg.out_folder}")
    vprint(f"Depthscale: {cfg.depthscale}, W: {W}, H: {H}")
    vprint(f"BATCH_SIZE={cfg.batch_size}")
    vprint(f"BATCH_STEP={cfg.batch_step}")
    vprint(f"FUSION_SCALE={cfg.fusion_scale}")
    vprint(f"SUFFIX='{cfg.suffix}'")
    vprint(f"FUSE_INTO_MID={cfg.fuse_into_mid}")
    vprint(f"EXPORT_CAM={cfg.export_cam}, MVS_CAM_STYLE={cfg.mvs_cam_style}")
    vprint(f"splat_method={cfg.splat_method}, gauss_ksize={cfg.gauss_ksize}, gauss_sigma={cfg.gauss_sigma}")

    if cx < 1.0:
        # denormalize MVS-style cam files intrinsics
        max_dim = max(W, H)
        fx = fx * max_dim
        fy = fy * max_dim
        cx = cx * W
        cy = cy * H

    frameIds: List[int] = []
    depthImages: List[np.ndarray] = []
    extrinsicsList: List[np.ndarray] = []
    poseList: List[np.ndarray] = []

    # Go over .cam files and extract extrinsics + read depth images
    for camPath in camPaths:
        frameIds.append(frame_index_from_path(camPath))
        R, t, _, _, _, _, _ = gen_io.read_cam_file(camPath)
        extrinsics = transform.build_transform(R, t)
        pose = transform.invert_transform(extrinsics)
        depthImage = cfg.depthscale * gen_io.read_depth_from_file(_resolve_depth_path(camPath))

        extrinsicsList.append(extrinsics)
        poseList.append(pose)
        depthImages.append(depthImage)

    depthArray = np.ascontiguousarray(np.stack(depthImages).astype(np.float32))
    extrArray = np.ascontiguousarray(np.stack(extrinsicsList).astype(np.float32))
    poseArray = np.ascontiguousarray(np.stack(poseList).astype(np.float32))
    
    return frameIds, depthArray, poseArray, extrArray, fx, fy, cx, cy, W, H


def _plan_batch_jobs(frameIds: List[int], batch_size: int, step: int, fuse_into_mid: bool) -> List[DepthBatchJob]:
    frameCount = len(frameIds)
    
    if frameCount == 0:
        return []

    # Max window size for a given batchstep
    maxWindowFramesForStep = 1 + (frameCount - 1) // step
    
    windowSize = min(batch_size, maxWindowFramesForStep)
    
    if windowSize < batch_size:
        print(
            f"Batch_size={batch_size} and batch_step={step}, only {frameCount} frames"
            f"Using window size {windowSize} instead"
        )

    midKfid = int(np.floor(windowSize / 2))
    maxWindowStart = frameCount - 1 - (windowSize - 1) * step
    effectiveBatchWidth = 1 + (windowSize - 1) * step

    targetFrameIdxs = list(range(frameCount))

    jobs: List[DepthBatchJob] = []
    
    for batch_num, targetIdx in enumerate(targetFrameIdxs):
        if effectiveBatchWidth >= frameCount:
            windowStart = 0
            kfid = min(max(targetIdx // step, 0), windowSize - 1)
        else:
            if not fuse_into_mid:
                # use forward looking window with the first frame as target
                windowStart = targetIdx
                kfid = 0

                # near the end we run out of future frames, pin the window to the last legal
                # start and let the keyframe slide inward inside that fixed stepped window
                if windowStart > maxWindowStart:
                    windowStart = maxWindowStart
                    bestSlot = 0
                    bestDist = abs((windowStart + bestSlot * step) - targetIdx)

                    for i in range(1, windowSize):
                        dist = abs((windowStart + i * step) - targetIdx)
                        if dist < bestDist:
                            bestDist = dist
                            bestSlot = i

                    kfid = bestSlot
            else:
                # prefer a centered stepped window then clamp it against the sequence boundaries
                desiredStart = targetIdx - midKfid * step
                clampedStart = min(max(desiredStart, 0), maxWindowStart)

                # Keep the target on the stepped sampling grid after clamping by shifting the
                # start to the target's modulo class when possible.
                # This is the centered equivalent of "targetIdx == windowStart + kfid * step".
                desiredPhase = targetIdx % step
                phaseDelta = desiredPhase - (clampedStart % step)
                if phaseDelta < 0:
                    phaseDelta += step

                windowStart = clampedStart + phaseDelta
                if windowStart > maxWindowStart:
                    windowStart -= step

                bestSlot = 0
                bestDist = abs((windowStart + bestSlot * step) - targetIdx)

                for i in range(1, windowSize):
                    dist = abs((windowStart + i * step) - targetIdx)
                    if dist < bestDist:
                        bestDist = dist
                        bestSlot = i

                kfid = bestSlot

        if windowStart + kfid * step != targetIdx:
            raise RuntimeError(
                f"Planner bug: targetIdx={targetIdx}, windowStart={windowStart}, "
                f"kfid={kfid}, step={step}"
            )

        windowEnd = windowStart + (windowSize - 1) * step
        outFrameId = int(frameIds[targetIdx])
        
        print(
            f"Queued batch {batch_num} (window {windowStart}:{windowEnd}:step={step}, "
            f"target frame {outFrameId:06d})"
        )
        
        jobs.append(
            DepthBatchJob(
                batch_num=batch_num,
                out_frame_id=outFrameId,
                window_start=int(windowStart),
                window_size=int(windowSize),
                step=int(step),
                kfid=int(kfid),
            )
        )
    return jobs


def _window_indices(job: DepthBatchJob) -> np.ndarray:
    return np.asarray([job.window_start + i * job.step for i in range(job.window_size)], dtype=np.int64)


def _run_single_batch(job: DepthBatchJob, cfg: FusionConfig, fuser: KeyframeDepthFuser, depthArray: np.ndarray, poseArray: np.ndarray, extrArray: np.ndarray) -> str:
    window_idxs = _window_indices(job)
    
    win_depth_array = np.ascontiguousarray(depthArray[window_idxs])
    win_pose_array = np.ascontiguousarray(poseArray[window_idxs])
    win_extr_array = np.ascontiguousarray(extrArray[window_idxs])
    
    DSR, _ = fuser.fuse_preloaded(win_depth_array, win_pose_array, win_extr_array, job.kfid)
    
    message = _save_depth_outputs(cfg, fuser, job.out_frame_id, DSR, win_extr_array[job.kfid])
    
    return f"{message}\nFinished batch {job.batch_num} (window {job.window_start}:{window_idxs[-1]}:step={job.step}, target frame {job.out_frame_id:06d})"


def _process_depth_batch_job(
    job: DepthBatchJob,
    cfg: FusionConfig,
    depth_spec: SharedArraySpec,
    pose_spec: SharedArraySpec,
    extr_spec: SharedArraySpec,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
) -> str:
    depth_shm, depth_array = _open_shared_array(depth_spec)
    pose_shm, pose_array = _open_shared_array(pose_spec)
    extr_shm, extr_array = _open_shared_array(extr_spec)
    
    try:
        fuser = _make_fuser_from_cfg(cfg, fx, fy, cx, cy, W, H)
        return _run_single_batch(job, cfg, fuser, depth_array, pose_array, extr_array)
    finally:
        depth_shm.close()
        pose_shm.close()
        extr_shm.close()


def _run_jobs_serial(jobs: List[DepthBatchJob], cfg: FusionConfig, fuser: KeyframeDepthFuser, depthArray: np.ndarray, poseArray: np.ndarray, extrArray: np.ndarray) -> None:
    for job in jobs:
        print(_run_single_batch(job, cfg, fuser, depthArray, poseArray, extrArray))


def _run_jobs_parallel(
    jobs: List[DepthBatchJob],
    cfg: FusionConfig,
    depthArray: np.ndarray,
    poseArray: np.ndarray,
    extrArray: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
) -> None:
    # the worker pool parallelizes batches
    # each process gets job metadata and shared memory descriptors for the full sequence
    shared_handles = [
        _create_shared_array(depthArray),
        _create_shared_array(poseArray),
        _create_shared_array(extrArray),
    ]
    
    depth_spec, pose_spec, extr_spec = [handle.spec for handle in shared_handles]

    print(f"Running {len(jobs)} depth batches with {cfg.max_batch_workers} processes")
    
    try:
        with ProcessPoolExecutor(max_workers=cfg.max_batch_workers) as executor:
            futures = [
                executor.submit(
                    _process_depth_batch_job,
                    job,
                    cfg,
                    depth_spec,
                    pose_spec,
                    extr_spec,
                    fx,
                    fy,
                    cx,
                    cy,
                    W,
                    H,
                )
                for job in jobs
            ]
            for future in as_completed(futures):
                print(future.result())
    finally:
        _cleanup_shared_handles(shared_handles)


def run_depth_fusion(cfg: FusionConfig) -> None:
    """Runs depth fusion"""
    os.makedirs(cfg.out_folder, exist_ok=True)
    
    if cfg.create_fuse_mask:
        os.makedirs(os.path.join(cfg.out_folder, "debug", "depth", "values"), exist_ok=True)

    # Get info from files
    frameIds, depthArray, poseArray, extrArray, fx, fy, cx, cy, W, H = _prepare_sequence(cfg)
    
    if depthArray.shape[0] == 0:
        return

    # Plan jobs for parallel execution
    jobs = _plan_batch_jobs(frameIds, int(cfg.batch_size), int(cfg.batch_step), cfg.fuse_into_mid)
    
    if not jobs:
        return

    # Create a fuser object
    fuser = _make_fuser_from_cfg(cfg, fx, fy, cx, cy, W, H)
    
    # Run the fusion
    if cfg.max_batch_workers <= 1 or len(jobs) <= 1:
        _run_jobs_serial(jobs, cfg, fuser, depthArray, poseArray, extrArray)
    else:
        _run_jobs_parallel(jobs, cfg, depthArray, poseArray, extrArray, fx, fy, cx, cy, W, H)


DEPTHSCALE_DEFAULT = 0.001
BATCH_SIZE_DEFAULT = 10
BATCH_STEP_DEFAULT = 1
FUSION_SCALE_DEFAULT = 2.0
SUFFIX_DEFAULT = ""
EXPORT_CAM_DEFAULT = True
MVS_CAM_STYLE_DEFAULT = True
CREATE_FUSE_MASK_DEFAULT = False
FUSE_INTO_MID_DEFAULT = True
SPLAT_METHOD_DEFAULT: Literal["bilinear", "gaussian_kernel", "gaussian_subpixel"] = "gaussian_subpixel"
GAUSS_KSIZE_DEFAULT = 3
GAUSS_SIGMA_DEFAULT = 0.55


def parse_args():
    
    parser = argparse.ArgumentParser(description="Depth-only keyframe fusion with optional batch parallelism.")
    parser.add_argument("--in-folder", type=str, required=True, help="Input folder")
    parser.add_argument("--out-folder", type=str, required=True, help="Output folder")
    parser.add_argument("--depthscale", type=float, default=DEPTHSCALE_DEFAULT, help=f"Depth scale factor (default: {DEPTHSCALE_DEFAULT})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT, help=f"Batch size / window size for fusion (default: {BATCH_SIZE_DEFAULT})")
    parser.add_argument("--batch-step", type=int, default=BATCH_STEP_DEFAULT, help=f"Frame stride inside each fusion batch (default: {BATCH_STEP_DEFAULT})")
    parser.add_argument("--fusion-scale", type=float, default=FUSION_SCALE_DEFAULT, help=f"Fusion output scale factor (default: {FUSION_SCALE_DEFAULT})")
    parser.add_argument("--max-batch-workers", type=int, default=8, help="Number of depth batch worker processes")
    parser.add_argument("--suffix", type=str, default=SUFFIX_DEFAULT, help=f"Suffix to insert into output filenames (default: '{SUFFIX_DEFAULT}')")
    parser.add_argument("--splat-method", type=str, choices=["bilinear", "gaussian_kernel", "gaussian_subpixel"], default=SPLAT_METHOD_DEFAULT, help=f"Depth splat method (default: {SPLAT_METHOD_DEFAULT})")
    parser.add_argument("--gauss-ksize", type=int, default=GAUSS_KSIZE_DEFAULT, help=f"Gaussian kernel size (odd, >=1) (default: {GAUSS_KSIZE_DEFAULT})")
    parser.add_argument("--gauss-sigma", type=float, default=GAUSS_SIGMA_DEFAULT, help=f"Gaussian sigma (default: {GAUSS_SIGMA_DEFAULT})")

    def add_bool_pair(name, default, help_base):
        group = parser.add_mutually_exclusive_group(required=False)
        group.add_argument(f"--{name.replace('_', '-')}", dest=name, action="store_true", help=help_base + " (enable)")
        group.add_argument(f"--no-{name.replace('_', '-')}", dest=name, action="store_false", help=help_base + " (disable)")
        parser.set_defaults(**{name: default})

    add_bool_pair("export_cam", EXPORT_CAM_DEFAULT, "Export .cam file for each fused frame")
    add_bool_pair("mvs_cam_style", MVS_CAM_STYLE_DEFAULT, "Use MVS-style normalized intrinsics")
    add_bool_pair("fuse_into_mid", FUSE_INTO_MID_DEFAULT, "Fuse into middle frame of window instead of first")
    add_bool_pair("create_fuse_mask", CREATE_FUSE_MASK_DEFAULT, "Create depth debug images")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    if args.gauss_ksize < 1 or (args.gauss_ksize % 2) == 0:
        raise ValueError(f"--gauss-ksize must be odd and >= 1, got {args.gauss_ksize}")
    if args.gauss_sigma <= 0.0:
        raise ValueError(f"--gauss-sigma must be > 0, got {args.gauss_sigma}")
    if args.fusion_scale <= 0.0:
        raise ValueError(f"--fusion-scale must be > 0, got {args.fusion_scale}")
    if args.batch_step <= 0:
        raise ValueError(f"--batch-step must be > 0, got {args.batch_step}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}")
    if args.max_batch_workers <= 0:
        raise ValueError(f"--max-batch-workers must be > 0, got {args.max_batch_workers}")

    cfg = FusionConfig(
        in_folder=args.in_folder,
        out_folder=args.out_folder,
        depthscale=float(args.depthscale),
        fusion_scale=float(args.fusion_scale),
        batch_size=int(args.batch_size),
        batch_step=int(args.batch_step),
        max_batch_workers=int(args.max_batch_workers),
        suffix=str(args.suffix),
        export_cam=bool(args.export_cam),
        mvs_cam_style=bool(args.mvs_cam_style),
        fuse_into_mid=bool(args.fuse_into_mid),
        create_fuse_mask=bool(args.create_fuse_mask),
        splat_method=args.splat_method,
        gauss_ksize=int(args.gauss_ksize),
        gauss_sigma=float(args.gauss_sigma),
    )
    run_depth_fusion(cfg)


if __name__ == "__main__":
    main()
