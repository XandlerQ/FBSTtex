import argparse
import glob
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import open3d as o3d
import scene_tools
from script_tools import run_cmd


TEXRECON_EXE = Path(
    r"E:\Programs\Development\MSYS2\home\xandl\mvs-texturing\build\apps\texrecon\texrecon.exe"
)

TEXRECON_SKIP_GLOBAL_SEAM_LEVELING = True
TEXRECON_OUTLIER_REMOVAL = "gauss_clamping"
ENABLE_MESH_DECIMATION = True
MESH_DECIMATION_RATIO = 0.2
MESH_DECIMATION_MAX_ERROR = float("inf")
MESH_DECIMATION_BOUNDARY_WEIGHT = 1.0
RESTORE_MATCH_DECIMALS = 4

FUSION_BATCH_SIZE = 5
FUSION_BATCH_STEP = 5
FUSION_SPLAT_METHOD = "gaussian_subpixel"
FUSION_GAUSS_KSIZE = 5
FUSION_GAUSS_SIGMA = 0.8
FUSION_FUSE_INTO_MID = True
FUSION_SCALE = 1.0

PREPROCESS_MAX_DEPTH = 1350.0
PREPROCESS_NEIGHBOR_THRESHOLD = 20.0
PREPROCESS_NEIGHBOR_WINDOW = 1
PREPROCESS_NEIGHBOR_ITERATIONS = 100
PREPROCESS_EROSION_WINDOW = 1
PREPROCESS_EROSION_ITERATIONS = 10
PREPROCESS_INVALID_FILL_MODE = "inpaint_telea"
PREPROCESS_DEPTH_SCALE = 1.0
PREPROCESS_INPAINT_RADIUS = 3.0


@dataclass(frozen=True)
class PipelinePaths:
    r3d_file: Optional[Path]
    scene_folder: Optional[Path]
    source_mesh_ply: Path
    out_root: Path
    mvs_scene_dir: Path
    split_scene_dir: Path
    preprocessed_scene_dir: Path
    recon_dir: Path
    recon_base: Path
    decimated_mesh_ply: Path
    proxy_textured_obj: Path
    proxy_restored_obj: Path
    fullres_textured_obj: Path


@dataclass(frozen=True)
class SensorInput:
    sensor_id: int
    folder: Path
    fusion_suffix: str
    preprocessed_color_glob: str
    preprocessed_depth_glob: str


@dataclass(frozen=True)
class StageTiming:
    name: str
    duration_seconds: float


def build_paths(args: argparse.Namespace) -> PipelinePaths:
    out_root = Path(args.out_root)
    return PipelinePaths(
        r3d_file=Path(args.r3d_file) if args.r3d_file else None,
        scene_folder=Path(args.scene_folder) if args.scene_folder else None,
        source_mesh_ply=Path(args.mesh_ply),
        out_root=out_root,
        mvs_scene_dir=out_root / "mvs_scene",
        split_scene_dir=out_root / "mvs_scene_split",
        preprocessed_scene_dir=out_root / "preprocessed",
        recon_dir=out_root / "recon",
        recon_base=out_root / "recon" / "recon",
        decimated_mesh_ply=out_root / "recon" / "mesh_decimated_proxy.ply",
        proxy_textured_obj=out_root / "recon" / "recon.obj",
        proxy_restored_obj=out_root / "recon" / "recon_restored.obj",
        fullres_textured_obj=out_root / "recon" / "recon_fullres.obj",
    )


def time_stage(stage_name: str, timings: list[StageTiming], fn, *args, **kwargs):
    start_time = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        timings.append(
            StageTiming(
                name=stage_name,
                duration_seconds=time.perf_counter() - start_time,
            )
        )


def format_duration(duration_seconds: float) -> str:
    total_seconds = max(0.0, duration_seconds)
    hours, remainder = divmod(total_seconds, 3600.0)
    minutes, seconds = divmod(remainder, 60.0)
    if hours >= 1.0:
        return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"
    return f"{int(minutes):02d}:{seconds:06.3f}"


def print_timing_summary(timings: list[StageTiming], overall_duration_seconds: float) -> None:
    if not timings:
        return

    stage_name_width = max(len("Stage"), max(len(timing.name) for timing in timings))
    print("\n=== Timing Summary ===")
    print(f"{'Stage':<{stage_name_width}}  Duration")
    print(f"{'-' * stage_name_width}  --------")
    for timing in timings:
        print(f"{timing.name:<{stage_name_width}}  {format_duration(timing.duration_seconds)}")
    print(f"{'-' * stage_name_width}  --------")
    print(f"{'Overall':<{stage_name_width}}  {format_duration(overall_duration_seconds)}")


def validate_inputs(paths: PipelinePaths, texrecon_exe: Path) -> None:
    """Make sure inputs meet the requirements for the full pipeline to run"""
    if paths.r3d_file is not None and not paths.r3d_file.is_file():
        raise FileNotFoundError(f"Missing r3d file: {paths.r3d_file}")
    if paths.scene_folder is not None and not paths.scene_folder.is_dir():
        raise FileNotFoundError(f"Missing scene folder: {paths.scene_folder}")
    if paths.r3d_file is None and paths.scene_folder is None:
        raise ValueError("Either --r3d-file or --scene-folder must be provided.")
    if not paths.source_mesh_ply.is_file():
        raise FileNotFoundError(f"Missing mesh file: {paths.source_mesh_ply}")
    if not texrecon_exe.is_file():
        raise FileNotFoundError(f"Missing texrecon executable: {texrecon_exe}")
    if ENABLE_MESH_DECIMATION and not (0.0 < float(MESH_DECIMATION_RATIO) <= 1.0):
        raise ValueError(f"MESH_DECIMATION_RATIO must be in (0, 1], got {MESH_DECIMATION_RATIO}")


def validate_args(args: argparse.Namespace) -> None:
    if args.skip_fusion_preprocess and args.skip_depth_fusion:
        raise ValueError("--skip-depth-fusion cannot be combined with --skip-fusion-preprocess")


def get_texrecon_mesh_path(paths: PipelinePaths) -> Path:
    if ENABLE_MESH_DECIMATION:
        return paths.decimated_mesh_ply
    return paths.source_mesh_ply


def get_texrecon_scene_path(paths: PipelinePaths, skip_fusion_preprocess: bool) -> Path:
    if not skip_fusion_preprocess:
        return paths.preprocessed_scene_dir
    if paths.scene_folder is not None:
        return paths.scene_folder
    return paths.mvs_scene_dir


def extract_r3d_scene(paths: PipelinePaths, skip_fusion_preprocess: bool) -> None:
    """Extracts the scene from an r3d file"""
    if paths.r3d_file is None:
        return
    if skip_fusion_preprocess:
        # If we skip depth fusion, then we don't need the sensor split
        print("\n=== MVS Scene Extraction ===")
        
        if _is_direct_scene_folder(paths.mvs_scene_dir):
            print(f"Skipping: existing MVS scene found in {paths.mvs_scene_dir}")
            return
        
        paths.mvs_scene_dir.mkdir(parents=True, exist_ok=True)
        scene_tools.export_r3d_to_scene(
            str(paths.r3d_file),
            str(paths.mvs_scene_dir),
            False, # No sensor split
            True,
            True,
            1,
        )
        
        return

    # Otherwise we extract the scene split by sensors for depth fusion
    print("\n=== Split Scene Extraction ===")
    
    if has_split_scene_output(paths.split_scene_dir):
        print(f"Skipping: existing split scene found in {paths.split_scene_dir}")
        return
    
    paths.split_scene_dir.mkdir(parents=True, exist_ok=True)
    scene_tools.export_r3d_to_scene(
        str(paths.r3d_file),
        str(paths.split_scene_dir),
        True,
        True,
        True,
        1,
    )


def discover_sensor_dirs(split_scene_dir: Path) -> list[Path]:
    sensor_dirs = [p for p in split_scene_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    if not sensor_dirs:
        raise RuntimeError(f"No numeric sensor folders found in {split_scene_dir}")
    return sorted(sensor_dirs, key=lambda p: int(p.name))


def has_fused_output(sensor: SensorInput) -> bool:
    fused_dir = sensor.folder / "fused"
    if not fused_dir.is_dir():
        return False
    return any(fused_dir.glob("frame_*_depth.png"))


def has_preprocessed_output(sensor: SensorInput, preprocessed_scene_dir: Path) -> bool:
    color_pattern = str(preprocessed_scene_dir / sensor.preprocessed_color_glob)
    depth_pattern = str(preprocessed_scene_dir / sensor.preprocessed_depth_glob)
    return bool(glob.glob(color_pattern)) and bool(glob.glob(depth_pattern))


def has_split_scene_output(split_scene_dir: Path) -> bool:
    if not split_scene_dir.is_dir():
        return False

    sensor_dirs = [p for p in split_scene_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    if not sensor_dirs:
        return False

    for sensor_dir in sensor_dirs:
        has_color = any(sensor_dir.glob("frame_*_color.jpg"))
        has_depth = any(sensor_dir.glob("frame_*_depth.png"))
        has_cam = any(sensor_dir.glob("frame_*_color.cam"))
        if has_color and has_depth and has_cam:
            return True

    return False


def _is_direct_scene_folder(scene_dir: Path) -> bool:
    return (
        scene_dir.is_dir()
        and any(scene_dir.glob("frame_*_color.cam"))
        and any(scene_dir.glob("frame_*_color.jpg"))
    )


def _is_split_scene_folder(scene_dir: Path) -> bool:
    sensor_dirs = [p for p in scene_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    if not sensor_dirs:
        return False
    return any(_is_direct_scene_folder(sensor_dir) for sensor_dir in sensor_dirs)


def discover_sensor_inputs(paths: PipelinePaths) -> list[SensorInput]:
    if paths.scene_folder is not None:
        if _is_direct_scene_folder(paths.scene_folder):
            return [
                SensorInput(
                    sensor_id=0,
                    folder=paths.scene_folder,
                    fusion_suffix="",
                    preprocessed_color_glob="frame_*_color.jpg",
                    preprocessed_depth_glob="frame_*_depth.png",
                )
            ]
        if _is_split_scene_folder(paths.scene_folder):
            sensor_dirs = sorted(
                [p for p in paths.scene_folder.iterdir() if p.is_dir() and p.name.isdigit()],
                key=lambda p: int(p.name),
            )
            return [
                SensorInput(
                    sensor_id=int(sensor_dir.name),
                    folder=sensor_dir,
                    fusion_suffix=f"sensor{int(sensor_dir.name)}",
                    preprocessed_color_glob=f"frame_*_sensor{int(sensor_dir.name)}_color.jpg",
                    preprocessed_depth_glob=f"frame_*_sensor{int(sensor_dir.name)}_depth.png",
                )
                for sensor_dir in sensor_dirs
            ]
        raise RuntimeError(
            f"Scene folder is neither a direct texrecon scene nor a split per-sensor scene: {paths.scene_folder}"
        )

    sensor_dirs = discover_sensor_dirs(paths.split_scene_dir)
    return [
        SensorInput(
            sensor_id=int(sensor_dir.name),
            folder=sensor_dir,
            fusion_suffix=f"sensor{int(sensor_dir.name)}",
            preprocessed_color_glob=f"frame_*_sensor{int(sensor_dir.name)}_color.jpg",
            preprocessed_depth_glob=f"frame_*_sensor{int(sensor_dir.name)}_depth.png",
        )
        for sensor_dir in sensor_dirs
    ]


def decimate_mesh(paths: PipelinePaths) -> Path:
    """Decimates the mesh"""
    print("\n=== Mesh Decimation ===")
    paths.decimated_mesh_ply.parent.mkdir(parents=True, exist_ok=True)
    mesh = o3d.io.read_triangle_mesh(str(paths.source_mesh_ply))
    
    if mesh.is_empty():
        raise RuntimeError(f"Failed to read source mesh: {paths.source_mesh_ply}")

    triangle_count = len(mesh.triangles)
    
    if triangle_count == 0:
        raise RuntimeError(f"Source mesh has no triangles: {paths.source_mesh_ply}")

    # If ratio
    if float(MESH_DECIMATION_RATIO) >= 1.0:
        decimated = mesh
        target_triangles = triangle_count
    else:
        target_triangles = max(4, int(round(triangle_count * float(MESH_DECIMATION_RATIO))))
        
        decimated = mesh.simplify_quadric_decimation(
            target_number_of_triangles=target_triangles,
            maximum_error=float(MESH_DECIMATION_MAX_ERROR),
            boundary_weight=float(MESH_DECIMATION_BOUNDARY_WEIGHT),
        )
        
        decimated.remove_duplicated_vertices()
        decimated.remove_degenerate_triangles()
        decimated.remove_duplicated_triangles()
        decimated.remove_unreferenced_vertices()

    ok = o3d.io.write_triangle_mesh(
        str(paths.decimated_mesh_ply),
        decimated,
        write_vertex_normals=False,
        write_triangle_uvs=False,
    )
    
    if not ok:
        raise RuntimeError(f"Failed to write decimated mesh: {paths.decimated_mesh_ply}")

    print(
        f"Source triangles: {triangle_count}, target triangles: {target_triangles}, "
        f"written proxy mesh: {paths.decimated_mesh_ply}"
    )
    
    return paths.decimated_mesh_ply


def run_fusion(sensor: SensorInput) -> None:
    sensor_id = sensor.sensor_id
    fused_dir = sensor.folder / "fused"
    if has_fused_output(sensor):
        print(f"\n=== Depth Fusion Sensor {sensor_id} ===")
        print(f"Skipping: existing fused depth found in {fused_dir}")
        return
    fused_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(Path(__file__).with_name("fsn_numba_cli_d.py")),
        "--in-folder",
        str(sensor.folder),
        "--out-folder",
        str(fused_dir),
        "--batch-size",
        str(FUSION_BATCH_SIZE),
        "--splat-method",
        FUSION_SPLAT_METHOD,
        "--gauss-ksize",
        str(FUSION_GAUSS_KSIZE),
        "--gauss-sigma",
        str(FUSION_GAUSS_SIGMA),
        "--fusion-scale",
        str(FUSION_SCALE),
        "--batch-step",
        str(FUSION_BATCH_STEP),
    ]
    if sensor.fusion_suffix:
        cmd.extend(["--suffix", sensor.fusion_suffix])

    if FUSION_FUSE_INTO_MID:
        cmd.append("--fuse-into-mid")
    else:
        cmd.append("--no-fuse-into-mid")

    run_cmd(cmd, f"Depth Fusion Sensor {sensor_id}")


def run_preprocess(sensor: SensorInput, preprocessed_scene_dir: Path, use_raw_depth: bool) -> None:
    """Runs sequence preprocessing script"""
    sensor_id = sensor.sensor_id
    if use_raw_depth:
        depth_dir = sensor.folder
    else:
        depth_dir = sensor.folder / "fused"
        
    depth_source_name = "raw" if use_raw_depth else "fused"
    
    if not depth_dir.is_dir():
        raise RuntimeError(
            f"{depth_source_name.capitalize()} depth folder missing for sensor {sensor_id}: {depth_dir}"
        )
    
    if not any(depth_dir.glob("frame_*_depth.png")):
        raise RuntimeError(f"No {depth_source_name} depth images found for sensor {sensor_id}: {depth_dir}")
    
    if not use_raw_depth and has_preprocessed_output(sensor, preprocessed_scene_dir):
        print(f"\n=== Preprocess Sensor {sensor_id} ===")
        print(f"Skipping: existing preprocessed outputs found in {preprocessed_scene_dir}")
        return

    # Run a cmd for the sequence preprocessing
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("mvs_sequence_preprocess.py")),
        "--depth-folder",
        str(depth_dir),
        "--color-folder",
        str(sensor.folder),
        "--out-folder",
        str(preprocessed_scene_dir),
        "--depth-scale",
        str(PREPROCESS_DEPTH_SCALE),
        "--max-depth",
        str(PREPROCESS_MAX_DEPTH),
        "--neighbor-threshold",
        str(PREPROCESS_NEIGHBOR_THRESHOLD),
        "--neighbor-window",
        str(PREPROCESS_NEIGHBOR_WINDOW),
        "--neighbor-iterations",
        str(PREPROCESS_NEIGHBOR_ITERATIONS),
        "--erosion-window",
        str(PREPROCESS_EROSION_WINDOW),
        "--erosion-iterations",
        str(PREPROCESS_EROSION_ITERATIONS),
        "--invalid-fill-mode",
        PREPROCESS_INVALID_FILL_MODE,
        "--inpaint-radius",
        str(PREPROCESS_INPAINT_RADIUS),
    ]
    run_cmd(cmd, f"Preprocess Sensor {sensor_id}")


def run_texrecon(paths: PipelinePaths, skip_fusion_preprocess: bool, texrecon_exe: Path) -> None:
    """Runs MVS texturing on the given inputs"""
    paths.recon_dir.mkdir(parents=True, exist_ok=True)
    
    texrecon_mesh = get_texrecon_mesh_path(paths)
    texrecon_scene = get_texrecon_scene_path(paths, skip_fusion_preprocess)

    cmd = [
        str(texrecon_exe),
        str(texrecon_scene),
        str(texrecon_mesh),
        str(paths.recon_base),
        "-o",
        TEXRECON_OUTLIER_REMOVAL,
    ]
    if TEXRECON_SKIP_GLOBAL_SEAM_LEVELING:
        cmd.insert(4, "--skip_global_seam_leveling")

    run_cmd(cmd, "Texrecon")


def restore_proxy_unseen_faces(paths: PipelinePaths) -> None:
    """Runs unseen face recovery"""
    restore_mesh = get_texrecon_mesh_path(paths)
    
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("obj_ply_restore_unseen_faces.py")),
        "--obj",
        str(paths.proxy_textured_obj),
        "--ply",
        str(restore_mesh),
        "--out-obj",
        str(paths.proxy_restored_obj),
        "--match-decimals",
        str(RESTORE_MATCH_DECIMALS),
        "--overwrite",
    ]
    
    run_cmd(cmd, "Restore Proxy Unseen Faces")


def transfer_proxy_texture_to_fullres(paths: PipelinePaths) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("transfer_texture_to_fullres_obj.py")),
        "--proxy-obj",
        str(paths.proxy_restored_obj),
        "--target-ply",
        str(paths.source_mesh_ply),
        "--out-obj",
        str(paths.fullres_textured_obj),
        "--overwrite",
    ]
    run_cmd(cmd, "Transfer Proxy Texture To Fullres OBJ")


def cleanup_intermediate_outputs(paths: PipelinePaths, sensor_inputs: list[SensorInput]) -> None:
    """Cleans up intermediate outputs"""

    print("\n=== Cleaning Up Intermediates ===")
    seen_fused_dirs: set[Path] = set()
    
    for sensor in sensor_inputs:
        fused_dir = (sensor.folder / "fused").resolve()
        
        if fused_dir in seen_fused_dirs or not fused_dir.is_dir():
            continue
        
        seen_fused_dirs.add(fused_dir)
        shutil.rmtree(fused_dir)
        print(f"Removed fused depth directory: {fused_dir}")

    if paths.preprocessed_scene_dir.is_dir():
        shutil.rmtree(paths.preprocessed_scene_dir)
        print(f"Removed preprocessed scene directory: {paths.preprocessed_scene_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract an r3d into split MVS sensors, optionally fuse depth and preprocess color/depth, "
            "texture a decimated proxy with texrecon, and transfer the proxy texture to the full mesh."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--r3d-file", help="Input .r3d file.")
    input_group.add_argument(
        "--scene-folder",
        help=(
            "Input texrecon-style scene folder. This can be either a direct single-sensor scene "
            "with frame_* color/depth/cam files, or a split scene with per-sensor folders 0, 1, ..."
        ),
    )
    parser.add_argument("--mesh-ply", required=True, help="Input mesh used by texrecon.")
    parser.add_argument("--out-root", required=True, help="Output root folder for all generated data.")
    parser.add_argument(
        "--texrecon-exe",
        default=str(TEXRECON_EXE),
        help=f"Path to texrecon executable. Default: {TEXRECON_EXE}",
    )
    parser.add_argument(
        "--skip-fusion-preprocess",
        action="store_true",
        help=(
            "Skip depth fusion and sequence preprocessing, and run texrecon directly on the extracted "
            "or provided scene folder."
        ),
    )
    parser.add_argument(
        "--skip-depth-fusion",
        action="store_true",
        help=(
            "Skip depth fusion only. Sequence preprocessing still runs, using each sensor folder's "
            "raw frame_*_depth.png files as the depth input."
        ),
    )
    parser.add_argument(
        "--delete-temp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Delete temporary fused-depth folders and the preprocessed scene folder after the pipeline finishes. "
            "By default, intermediate outputs are kept."
        ),
    )
    return parser.parse_args()


def main() -> None:
    # Start a timer for runtime metrics.
    overall_start_time = time.perf_counter()
    timings: list[StageTiming] = []

    # Parse/validate input args
    args = parse_args()
    paths = build_paths(args)
    texrecon_exe = Path(args.texrecon_exe).expanduser()
    validate_args(args)
    validate_inputs(paths, texrecon_exe)

    paths.out_root.mkdir(parents=True, exist_ok=True)

    # Extract scene for fusion/peprocessing/directly MVS depending on input flags
    time_stage("Scene Extraction", timings, extract_r3d_scene, paths, args.skip_fusion_preprocess)
    sensor_inputs = [] if args.skip_fusion_preprocess else discover_sensor_inputs(paths)

    if args.skip_fusion_preprocess:
        print("\n=== Skip Fusion And Preprocess ===")
        print("Depth fusion and sequence preprocessing disabled; texrecon will use the original scene input.")
    else:
        paths.preprocessed_scene_dir.mkdir(parents=True, exist_ok=True)

        
        if args.skip_depth_fusion:
            print("\n=== Skip Depth Fusion ===")
            print("Depth fusion disabled; sequence preprocessing will use raw sensor depth.")
        else:
            for sensor in sensor_inputs:
                # Optionally perform depth fusion
                time_stage(f"Depth Fusion Sensor {sensor.sensor_id}", timings, run_fusion, sensor)

        # Perform sequence preprocessing
        for sensor in sensor_inputs:
            time_stage(
                f"Preprocess Sensor {sensor.sensor_id}",
                timings,
                run_preprocess,
                sensor,
                paths.preprocessed_scene_dir,
                args.skip_depth_fusion,
            )

    # Decimate the mesh before MVS texturing
    if ENABLE_MESH_DECIMATION:
        time_stage("Mesh Decimation", timings, decimate_mesh, paths)
        
    # Run MVS-texturing on the decimated mesh
    time_stage("Texrecon", timings, run_texrecon, paths, args.skip_fusion_preprocess, texrecon_exe)
    # Restore the unseen faces removed by MVS from the proxy
    time_stage("Restore Proxy Unseen Faces", timings, restore_proxy_unseen_faces, paths)
    
    # Run UV transfer from MVS textured proxy back to full mesh
    if ENABLE_MESH_DECIMATION:
        time_stage(
            "Transfer Proxy Texture To Fullres OBJ",
            timings,
            transfer_proxy_texture_to_fullres,
            paths,
        )
    
    # Clean up intermediates
    if args.delete_temp:
        time_stage(
            "Cleanup Intermediates",
            timings,
            cleanup_intermediate_outputs,
            paths,
            sensor_inputs
        )

    overall_duration_seconds = time.perf_counter() - overall_start_time

    print("\nPipeline completed successfully.")
    print_timing_summary(timings, overall_duration_seconds)
    
    if not args.delete_temp:
        if paths.scene_folder is not None:
            print(f"Input scene: {paths.scene_folder}")
        elif args.skip_fusion_preprocess:
            print(f"MVS scene: {paths.mvs_scene_dir}")
        else:
            print(f"Split scene: {paths.split_scene_dir}")
        
        if not args.skip_fusion_preprocess:
            print(f"Preprocessed scene: {paths.preprocessed_scene_dir}")
    
    if ENABLE_MESH_DECIMATION:
        print(f"Decimated proxy mesh: {paths.decimated_mesh_ply}")
    else:
        print(f"Texrecon mesh: {paths.source_mesh_ply}")
    
    print(f"Texrecon scene: {get_texrecon_scene_path(paths, args.skip_fusion_preprocess)}")
    print(f"Texrecon output prefix: {paths.recon_base}")
    print(f"Restored proxy OBJ: {paths.proxy_restored_obj}")
    
    if ENABLE_MESH_DECIMATION:
        print(f"Fullres textured OBJ: {paths.fullres_textured_obj}")


if __name__ == "__main__":
    main()
