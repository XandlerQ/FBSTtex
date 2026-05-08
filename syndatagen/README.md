# Synthetic Data Generation Scripts

These scripts were developed for **Blender 4.5.9** and are intended to run from Blender's scripting tab or through Blender's `--python` command-line option.

Use `syndatagen.blend` as the base Blender scene for synthetic data generation. It contains two important top-level collections:

- `Collection`: Infrastructure for generation. It contains the camera and a `DepthCube`/cube mesh with uniform pink material color `(255, 255, 0)` used as the background-depth volume to emulate a simple room-like surrounding.
- `Scene`: Place the object you want to generate synthetic data for in this collection. The existing `PLACE_YOUR_OBJECT_IN_THIS_COLLECTION` icosphere is only a reference placeholder and should be replaced or hidden.

## Blender Python Setup

Some scripts need third-party Python packages inside Blender's Python environment, not only in the system Python. In Blender, open the scripting tab and run:

```python
import sys
import subprocess

subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])
subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "numpy",
    "opencv-python",
    "Pillow",
    "matplotlib",
    "open3d",
])
```

Restart Blender after installation. If `open3d` is not available for Blender's Python version on your machine, install a compatible wheel manually into the same environment.

## `sdg.py`

Blender script for generating synthetic RGB/depth camera sequences from the active `.blend` scene. It can export ground-truth images, noisy SimKinect-style depth, color/depth image folders, and optionally an `.r3d` scan file.

The script is meant to be run inside Blender, not as a normal Python script. Put the support scripts in the Blender project `//scripts` folder, open the `.blend` file provided, adjust the config values at the top of `sdg.py`, then run it from Blender's scripting editor or with Blender in background mode.

Expected local support files:

- `simkinect_noise_sim.py`
- `r3d_io.py`

Outputs are written under `BASE_OUTPUT_DIR`, which defaults to `//run` relative to the `.blend` file.

Config variables:

- `BASE_OUTPUT_DIR`: Root output folder. Default: `//run` relative to the `.blend` file.
- `RENDER_WIDTH`: Render width in pixels.
- `RENDER_HEIGHT`: Render height in pixels.
- `JPEG_QUALITY`: JPEG quality for color outputs.
- `BACKGROUND_DEPTH_M`: Maximum depth in meters used to clamp background depth.
- `FX_TARGET`: Target focal length in pixels; used to configure the Blender camera lens.
- `GENERATE_R3D`: Write an `.r3d` scan file.
- `GENERATE_NOISY_IMAGES`: Write noisy/emulated color and depth image folders.
- `GENERATE_GT_IMAGES_1X`: Write ground-truth color/depth at the main render resolution.
- `GENERATE_GT_IMAGES_2X`: Write ground-truth color/depth at 2x resolution.
- `USE_RAY_TRACING`: Use Cycles when `True`; use Eevee Next when `False`.
- `EMULATE_REAL_DEPTH`: Apply SimKinect-style depth holes/noise to rendered depth.
- `SIMKINECT_DISCRETIZE_DISPARITY`: Quantize disparity to Kinect-like 1/8 steps.
- `SIMKINECT_SCALE_FACTOR`: SimKinect depth-noise scale factor.
- `ENABLE_MOTION_BLUR`: Render color with synthetic motion blur using temporary sub-renders.
- `MB_SAMPLES`: Number of sub-renders per frame when motion blur is enabled.
- `MB_FRAC_MIN`: Minimum interpolation fraction toward the previous pose for blur sampling.
- `MB_FRAC_MAX`: Maximum interpolation fraction toward the previous pose for blur sampling.
- `MB_SEED`: Random seed for motion-blur sampling.
- `CLEAN_TEMP_AFTER`: Delete temporary motion-blur PNGs after each frame.
- `SENSOR_COUNT`: Number of virtual sensors/camera tracks around the orbit.
- `FRAMES_PER_SENSOR`: Number of frames generated per sensor.
- `FPS`: Frame rate used for timestamps written to `.r3d`.
- `RADIUS`: Orbit radius in meters for spherical camera paths.
- `CAMERA_PATH_MODE`: Camera path mode: `sphere` or `cylinder`.
- `CYLINDER_RADIUS`: Orbit radius for `cylinder` mode.
- `CYLINDER_HEIGHT`: Vertical scan height for `cylinder` mode.
- `CAMERA_UP_SHIFT`: Global vertical offset applied to sampled camera positions.
- `CAMERA_LOOK_AT_TARGET`: If `True`, force all cameras to look at `LOOK_AT_TARGET`; otherwise use the path-specific automatic target.
- `LOOK_AT_TARGET`: World-space target point used when `CAMERA_LOOK_AT_TARGET` is enabled.
- `POSITION_NOISE_STD`: Standard deviation of camera position noise in meters.
- `POSITION_NOISE_SEED`: Random seed for position noise.
- `ROT_NOISE_STD_DEG`: Standard deviation of camera rotation noise in degrees.
- `ROT_NOISE_SEED`: Random seed for rotation noise.

## `transform_r3d_recon_ply.py`

Roughly aligns a CopyMe3D reconstruction produced from `sdg.py` synthetic r3d data back into the virtual Blender scene coordinate system. This is useful as an initial transform before more accurate alignment.

Inputs:

- `ply`: Mesh reconstructed by CopyMe3D.
- `volpose`: `.volpose` file exported by CopyMe3D. It contains `volume_to_viewer` and `rig_to_viewer` 4x4 matrices.
- `cam`: The 0th sensor, 0th frame `.cam` file from the sequence generated with `sdg.py`.

Example:

```powershell
python transform_r3d_recon_ply.py `
    path/to/recon.ply `
    path/to/recon.volpose `
    path/to/frame_000000_sensor0_color.cam `
    --out path/to/recon_blender_rough.ply `
    --print-matrices
```

CLI arguments:

- `ply`: Input CopyMe3D reconstruction PLY.
- `volpose`: CopyMe3D `.volpose` file.
- `cam`: 0th sensor, 0th frame `.cam` file from the synthetic sequence.
- `-o`, `--out`: Output PLY path. Default: `<input>_xformed.ply`.
- `--write-normals`: Write vertex normals to the output when the input is a mesh.
- `--print-matrices`: Print the loaded and composed transform matrices.

Required libraries:

```powershell
pip install numpy open3d
```

## `icp_align_recon_ply.py`

Refines the rough CopyMe3D to Blender alignment using ICP against the active Blender scene geometry. This is meant to be run after `transform_r3d_recon_ply.py`: first roughly transform the reconstruction PLY, then use this script inside Blender to align it more accurately to the virtual scene mesh.

The script is a Blender script, not a normal command-line Python script. Open the `.blend` scene used by `sdg.py`, adjust the config values at the top of `icp_align_recon_ply.py`, and run it from Blender's scripting editor or with Blender in background mode.

Config variables:

- `SOURCE_PLY`: Input CopyMe3D reconstruction PLY, usually the rough-aligned output from `transform_r3d_recon_ply.py`.
- `OUTPUT_PLY`: Output path for the ICP-aligned reconstruction.
- `TARGET_COLLECTION_NAME`: Blender collection used as the ICP target. Use `None` to use all visible scene mesh objects.
- `EXCLUDE_NAME_PREFIXES`: Object-name prefixes excluded from the target mesh collection.
- `VOXEL_SIZES`: Multi-scale ICP voxel sizes, processed coarse to fine.
- `MAX_CORR_MULT`: Multiplier used to derive maximum correspondence distance from the current voxel size.
- `TARGET_SAMPLE_POINTS`: Number of points sampled from the Blender target mesh.
- `NORMAL_RADIUS_MULT`: Normal-estimation radius multiplier used when point-to-plane ICP is active.
- `MAX_NN`: Maximum nearest neighbors for normal estimation.
- `ALLOW_SCALING`: Use point-to-point ICP with uniform scaling when `True`; use point-to-plane ICP without scaling when `False`.
- `INIT_TRANSFORM`: Initial 4x4 transform. Default is identity because the mesh is expected to already be roughly aligned.

Required libraries:

```powershell
pip install numpy open3d
```

`open3d` must be installed into Blender's Python environment.

## `error_analysis.py`

Computes reconstruction error between an input PLY and the active Blender scene geometry. This is typically used after `transform_r3d_recon_ply.py` and `icp_align_recon_ply.py` to evaluate how close the aligned CopyMe3D reconstruction is to the synthetic ground-truth scene.

The script is a Blender script, not a normal command-line Python script. Open the `.blend` scene used by `sdg.py`, adjust the config values at the top of `error_analysis.py`, and run it from Blender's scripting editor or with Blender in background mode.

The script computes forward distances from input reconstruction points to Blender scene surfaces. It can also compute a backward metric from target scene vertices to the input reconstruction, export colored error PLYs, write text/CSV/NPZ data files, and save error histograms.

Config variables:

- `VIS_COLOR_ERROR_CUTOFF`: Maximum error value used for color normalization in visual outputs.
- `TETRA_MAX`: Maximum number of tetrahedron markers to create when `CREATE_TETRA_CLOUD` is enabled.
- `TARGET_COLLECTION`: Blender collection treated as the target object set for target-specific stats and backward metrics.
- `WRITE_ERRORS_TXT`: Write summary statistics to `errors.txt`.
- `WRITE_COLORED_PLY`: Export forward colored error PLY.
- `WRITE_HISTOGRAMS`: Export error histogram PNGs.
- `WRITE_ERRORS_NPZ`: Export compressed NumPy error data.
- `WRITE_ERRORS_CSV`: Export per-point error values as CSV.
- `CREATE_TETRA_CLOUD`: Create a Blender tetrahedron marker cloud for visual inspection.
- `COMPUTE_BACKWARD_METRIC`: Also compute target-to-input distances.
- `WRITE_BACKWARD_PLY`: Export backward colored error PLY.
- `COMPUTE_INPUT_PAIR_STATS`: Compute pairwise distance statistics for unique input points.
- `BASE_OUT_PATH`: Output directory. Default: `//error_analysis` relative to the `.blend` file.
- `INPUT_PLY_PATH`: Input aligned reconstruction PLY.
- `FWD_ERROR_PLY_PATH`: Output path for forward colored error PLY.
- `BACKWARD_ERROR_PLY_PATH`: Output path for backward colored error PLY.
- `COLOR_MIN`: RGB color for low error values.
- `COLOR_MAX`: RGB color for high error values.
- `OBJECT_NAME`: Blender object/collection name used for created tetrahedron markers.

Required libraries:

```powershell
pip install numpy matplotlib open3d
```

`open3d` and `matplotlib` must be installed into Blender's Python environment.
