# Scripts

## `r3d_recon_pipeline.py`

Main reconstruction pipeline. It extracts or consumes an MVS scene, optionally fuses depth images, preprocesses color/depth inputs, runs MVS-texturing, restores faces removed during texturing, and transfers the proxy texture back to the full resolution mesh.

The script can start from either an `.r3d` file or an existing texrecon-style scene folder. When started from `.r3d`, it exports a split per-sensor scene, fuses depth per sensor, preprocesses the sequence into a single texrecon scene, decimates the mesh for proxy texturing, runs `texrecon`, restores missing proxy faces with `obj_ply_restore_unseen_faces.py`, and transfers the proxy texture to the original mesh when mesh decimation is enabled.

All helper scripts are resolved from the same folder as `r3d_recon_pipeline.py`. For the full pipeline, keep these files together:

- `fsn_numba_cli_d.py`
- `mvs_sequence_preprocess.py`
- `obj_ply_restore_unseen_faces.py`
- `transfer_texture_to_fullres_obj.py`
- `scene_tools.py`
- `script_tools.py`
- `gen_io.py`
- `image_tools.py`
- `r3d_io.py`
- `transform.py`
- `scan_structs.py`

Example:

```powershell
python r3d_recon_pipeline.py `
    --r3d-file path/to/capture.r3d `
    --mesh-ply path/to/full_mesh.ply `
    --out-root path/to/output `
    --texrecon-exe path/to/texrecon.exe
```

Example using an existing scene:

```powershell
python r3d_recon_pipeline.py `
    --scene-folder path/to/mvs_scene `
    --mesh-ply path/to/full_mesh.ply `
    --out-root path/to/output `
    --skip-fusion-preprocess
```

CLI arguments:

- `--r3d-file`: Input `.r3d` capture. Mutually exclusive with `--scene-folder`.
- `--scene-folder`: Existing texrecon-style scene folder. Can be a direct single-sensor scene with `frame_*` color/depth/cam files, or a split scene with numeric per-sensor folders.
- `--mesh-ply`: Input mesh used by texrecon. Required.
- `--out-root`: Output root folder for generated scenes, reconstructions, and intermediate data. Required.
- `--texrecon-exe`: Path to the `texrecon` executable. Defaults to the in-file `TEXRECON_EXE` value.
- `--skip-fusion-preprocess`: Skip depth fusion and preprocessing. Texrecon runs directly on the extracted or provided scene.
- `--skip-depth-fusion`: Skip depth fusion only. Preprocessing still runs, using raw `frame_*_depth.png` files.
- `--delete-temp` / `--no-delete-temp`: Delete or keep temporary fused-depth folders and the preprocessed scene after completion. Default: keep intermediates.

Configuration flags in the script:

- `TEXRECON_EXE`: Default texrecon executable path used when `--texrecon-exe` is not provided.
- `TEXRECON_SKIP_GLOBAL_SEAM_LEVELING`: Adds `--skip_global_seam_leveling` to texrecon when enabled.
- `TEXRECON_OUTLIER_REMOVAL`: Texrecon outlier removal mode passed with `-o`. Default: `gauss_clamping`.
- `ENABLE_MESH_DECIMATION`: If enabled, texturing runs on a decimated proxy mesh and texture is transferred back to the full mesh. If disabled, texrecon uses `--mesh-ply` directly.
- `MESH_DECIMATION_RATIO`: Fraction of source triangles kept in the proxy mesh. Default: `0.2`.
- `MESH_DECIMATION_MAX_ERROR`: Open3D quadric decimation maximum error. Default: `inf`.
- `MESH_DECIMATION_BOUNDARY_WEIGHT`: Boundary preservation weight for mesh decimation. Default: `1.0`.
- `RESTORE_MATCH_DECIMALS`: Geometry rounding precision used when restoring missing texrecon faces. Default: `4`.
- `FUSION_BATCH_SIZE`: Number of frames considered in each fusion batch. Default: `5`.
- `FUSION_BATCH_STEP`: Step between fusion batches. Default: `5`.
- `FUSION_SPLAT_METHOD`: Fusion splatting method. Default: `gaussian_subpixel`.
- `FUSION_GAUSS_KSIZE`: Gaussian splat kernel size. Default: `5`.
- `FUSION_GAUSS_SIGMA`: Gaussian splat sigma. Default: `0.8`.
- `FUSION_FUSE_INTO_MID`: Fuse each batch into its middle frame when enabled. Default: `True`.
- `FUSION_SCALE`: Scale factor passed to depth fusion. Default: `1.0`.
- `PREPROCESS_MAX_DEPTH`: Maximum valid depth for preprocessing. Default: `1350.0`.
- `PREPROCESS_NEIGHBOR_THRESHOLD`: Neighbor depth discontinuity threshold. Default: `20.0`.
- `PREPROCESS_NEIGHBOR_WINDOW`: Neighbor filtering radius. Default: `1`.
- `PREPROCESS_NEIGHBOR_ITERATIONS`: Neighbor filtering iterations. Default: `100`.
- `PREPROCESS_EROSION_WINDOW`: Mask erosion radius. Default: `1`.
- `PREPROCESS_EROSION_ITERATIONS`: Mask erosion iterations. Default: `10`.
- `PREPROCESS_INVALID_FILL_MODE`: Invalid color pixel fill mode. Default: `inpaint_telea`.
- `PREPROCESS_DEPTH_SCALE`: Depth scale multiplier for preprocessing. Default: `1.0`.
- `PREPROCESS_INPAINT_RADIUS`: OpenCV inpainting radius. Default: `3.0`.

Required libraries:

```powershell
pip install numpy opencv-python open3d numba scipy pupil-apriltags
```

External tools:

- `texrecon` from MVS-texturing must be installed and passed with `--texrecon-exe` or configured in `TEXRECON_EXE`.

## `scene_align_cams.py`

Aligns camera centers between a target trajectory/scene and a source trajectory/scene. Used to evaluate the accuracy of the trajectory estimation against a know ground truth trajectory. 

The target (ground truth) and source (trajectory estiamte to evaluate) can each be an `.r3d` file, a trajectory `.json` file, or an MVS scene folder with `.cam` files. The source can also be a folder containing multiple `.r3d` or `.json` files; in that case the script runs batch alignment against the same target. Alignment uses matched camera indices and writes summary statistics to a CSV log.

Example:

```powershell
python scene_align_cams.py `
    path/to/target_scene `
    path/to/source.r3d `
    --out-transform path/to/source_to_target.align.json `
    --csv-log path/to/align_cams_log.csv `
    --export-error-plot
```

CLI arguments:

- `target`: Target path. Can be an `.r3d` file, trajectory `.json` file, or MVS scene folder.
- `source`: Source path. Can be an `.r3d` file, trajectory `.json` file, MVS scene folder, or a folder containing multiple `.r3d`/`.json` files.
- `--split-sensors`: Scene-folder layout hint: `auto`, `true`, or `false`. Default: `auto`.
- `--no-scale`: Disable scale estimation and perform rigid alignment only.
- `--out-transform`: Optional path for the output transform JSON. In source batch mode, this is treated as an output directory.
- `--plot`: Show an interactive 3D alignment plot. Requires `matplotlib`.
- `--export-error-plot`: Export a pose-error histogram PNG next to the CSV log.
- `--equal-aspect`: Force equal axis scaling in the 3D plot.
- `--first-point-weight`: Optional extra weight for the first matched camera point.
- `--csv-log`: CSV log path. Created if missing, appended if present. Default: `align_cams_log.csv`.

Required libraries:

```powershell
pip install numpy matplotlib
```

## `estimate_camera_trajectory_tags.py`

Estimates camera poses from AprilTag detections in an MVS scene folder. Used for ground-truth pose recovery in **controlled datasets**.

The script scans all `*_color` images in the input scene, reads the matching `.cam` intrinsics, and detects AprilTags. It rejects low-confidence detections with `--min-decision-margin`, rejects detections viewed from too sharp an angle with `--max-view-angle-deg`, and keeps only frames with at least `--min-visible-tags` accepted tags for the global solve.

The first usable frame is fixed as the world-frame anchor. Initial camera and tag poses are propagated through the connected frame-tag observation graph, then refined with bundle-adjustment-style nonlinear optimization in image space. The optimized poses minimize the reprojection error between detected tag corners and projected tag corners.

Example:

```powershell
python estimate_camera_trajectory_tags.py path/to/scene `
    --tag-size 0.08 `
    --min-visible-tags 4 `
    --min-decision-margin 25 `
    --max-view-angle-deg 60 `
    --export-scene-dir path/to/output_scene `
    --no-show
```

CLI arguments:

- `scene`: Input MVS scene folder containing `*_color` images and matching `.cam` files.
- `--tag-size`: Required AprilTag marker size in meters. One size is used for all tags.
- `--family`: AprilTag family to detect. Default: `tag36h11`.
- `--decimate`: AprilTag detector image decimation factor. Higher values can be faster but less precise. Default: `1.0`.
- `--nthreads`: Number of detector threads. Default: `2`.
- `--min-decision-margin`: Reject detections below this AprilTag `decision_margin`. Default: `25.0`.
- `--max-view-angle-deg`: Reject detections whose estimated tag view angle is larger than this threshold. Default: `60.0`.
- `--no-show`: Disable the detection overlay preview window.
- `--delay-ms`: Delay between preview frames in milliseconds when the overlay window is enabled. Default: `1`.
- `--opt-verbose`: SciPy `least_squares` verbosity: `0` silent, `1` summary, `2` per-iteration progress. Default: `2`.
- `--max-nfev`: Maximum number of nonlinear optimization function evaluations. Default: `200`.
- `--min-visible-tags`: Minimum number of accepted tags required for a frame to enter optimization. Default: `4`.
- `--export-scene-dir`: Optional output scene folder. When set, copies the input scene and overwrites exported `.cam` extrinsics with optimized poses.

Required libraries:

```powershell
pip install numpy opencv-python scipy pupil-apriltags
```

## `fsn_numba_cli_d.py`

Performs depth only keyframe fusion for an MVS-texrecon style scene folder. Used by `r3d_recon_pipeline.py` to produce cleaner depth maps before color/depth preprocessing.

The script reads `frame_*_color.cam` camera files and matching depth images from the input folder, plans a sliding batch for each output frame, reprojects nearby depth maps into the target frame, and writes fused depth PNGs to the output folder. Fusion can target the first frame or the middle frame of each batch, and can run batches in parallel.

Example:

```powershell
python fsn_numba_cli_d.py `
    --in-folder path/to/sensor_scene `
    --out-folder path/to/sensor_scene/fused `
    --batch-size 5 `
    --batch-step 5 `
    --fusion-scale 1.0 `
    --splat-method gaussian_subpixel `
    --fuse-into-mid
```

CLI arguments:

- `--in-folder`: Input scene folder containing `.cam` files and matching depth images.
- `--out-folder`: Output folder for fused depth images and optional cameras/debug images.
- `--depthscale`: Depth scale factor applied when reading depth images. Default: `0.001`.
- `--batch-size`: Window size for each fusion batch. Default: `10`.
- `--batch-step`: Frame stride inside each fusion batch. Default: `1`.
- `--fusion-scale`: Output resolution scale factor. Default: `2.0`.
- `--max-batch-workers`: Number of worker processes for batch fusion. Default: `8`.
- `--suffix`: Suffix inserted into output filenames. Default: empty.
- `--splat-method`: Depth splat method: `bilinear`, `gaussian_kernel`, or `gaussian_subpixel`. Default: `gaussian_subpixel`.
- `--gauss-ksize`: Gaussian kernel size for Gaussian splatting. Must be odd and at least `1`. Default: `3`.
- `--gauss-sigma`: Gaussian sigma for Gaussian splatting. Default: `0.55`.
- `--export-cam` / `--no-export-cam`: Enable or disable writing a `.cam` file for each fused frame. Default: enabled.
- `--mvs-cam-style` / `--no-mvs-cam-style`: Enable or disable MVS-style normalized intrinsics in exported cameras. Default: enabled.
- `--fuse-into-mid` / `--no-fuse-into-mid`: Fuse each batch into its middle frame or first frame. Default: middle frame.
- `--create-fuse-mask` / `--no-create-fuse-mask`: Enable or disable debug depth image export. Default: disabled.

Required libraries:

```powershell
pip install numpy opencv-python numba
```

## `mvs_sequence_preprocess.py`

Preprocesses a color/depth sequence for MVS-texturing using depth maps to build foreground masks.

The script scans `frame_*_color.jpg` files in the color folder and matches each one to an exact depth filename in the depth folder, for example `frame_000000_sensor0_color.jpg` maps to `frame_000000_sensor0_depth.png`. It builds a validity mask from each depth image: removes pixels past `--max-depth`, performs neighbor depth consistency filtering, and finally performes standard erosion of the mask.

For each matched frame, it writes a processed color image with invalid pixels filled, writes a masked depth PNG with invalid pixels set to zero, and copies the matching `.cam`.

Example:

```powershell
python mvs_sequence_preprocess.py `
    --depth-folder path/to/depth `
    --color-folder path/to/color `
    --out-folder path/to/output_scene `
    --depth-scale 1.0 `
    --max-depth 2000 `
    --neighbor-window 2 `
    --neighbor-threshold 50 `
    --erosion-window 1 `
    --invalid-fill-mode inpaint_telea
```

CLI arguments:

- `--depth-folder`: Folder containing `frame_*_depth.png` depth images used to build masks.
- `--color-folder`: Folder containing `frame_*_color.jpg` RGB images and optional matching `.cam` files.
- `--out-folder`: Output folder for processed color images, masked depth images, and copied `.cam` sidecars.
- `--workers`: Number of worker threads for frame processing. Use `1` to disable threading. Default: `8`.
- `--depth-scale`: Depth scale multiplier applied before thresholding. Default: `1.0`.
- `--max-depth`: Optional maximum valid depth after scaling. Pixels deeper than this are invalid.
- `--neighbor-window`: Radius for neighbor-depth consistency filtering. The window size is `2*r+1`; `0` disables this step. Default: `0`.
- `--neighbor-threshold`: Depth difference threshold used by neighbor filtering, in scaled depth units. Required when `--neighbor-window > 0`.
- `--neighbor-iterations`: Number of neighbor-filtering iterations. `0` disables this step. Default: `1`.
- `--erosion-window`: Background-seeded erosion radius. The window size is `2*r+1`; `0` disables erosion. Default: `0`.
- `--erosion-iterations`: Number of erosion iterations. `0` disables this step. Default: `1`.
- `--invalid-fill-mode`: Method for filling invalid pixels in output color images. Choices: `voronoi`, `inpaint_telea`, `inpaint_ns`. Default: `inpaint_telea`.
- `--inpaint-radius`: OpenCV inpainting radius used by the inpaint fill modes. Default: `3.0`.

Required libraries:

```powershell
pip install numpy opencv-python numba
```

## `obj_ply_restore_unseen_faces.py`

Restores triangles that were removed from a textured OBJ by MVS-texturing through comparing it against the source PLY mesh.

The script detects PLY faces that are missing from the OBJ using rounded face geometry controlled by `--match-decimals`, then appends those faces to a new OBJ. Restored faces reuse existing OBJ vertices when possible; otherwise, required PLY vertices are appended.

Restored faces are assigned a new material and a generated color atlas. Each restored face gets one square atlas tile of size `--tile-size` pixels, colored from the average of respective PLY vertex colors. If no missing faces are detected, the input OBJ is copied without creating a restored atlas.

Example:

```powershell
python obj_ply_restore_unseen_faces.py `
    --obj path/to/recon.obj `
    --ply path/to/mesh_decimated_proxy.ply `
    --out-obj path/to/recon_restored.obj `
    --match-decimals 4 `
    --tile-size 8 `
    --overwrite
```

CLI arguments:

- `--obj`: Input textured OBJ, typically produced by MVS-texturing.
- `--ply`: Input source PLY mesh with vertex colors.
- `--out-obj`: Output restored OBJ path.
- `--match-decimals`: Decimal precision used when rounding vertex coordinates to compare OBJ and PLY face geometry. Higher values are stricter. Default: `4`.
- `--missing-material`: Material name assigned to restored faces in the output MTL. Default: `restored_vertexcolor`.
- `--group-name`: OBJ group name assigned to restored faces. Default: `restored_unseen_faces`.
- `--tile-size`: Square texture tile size in pixels for each restored face. Default: `8`.
- `--overwrite`: Allow overwriting existing output files.

Required libraries:

```powershell
pip install numpy opencv-python open3d
```

## `transfer_texture_to_fullres_obj.py`

Transfers texture coordinates and material assignments from a textured proxy OBJ to a full resolution target PLY mesh.

The script reads the proxy OBJ with triangle UVs, material IDs, and textures, then reads the target PLY geometry. For each target face, it finds the closest proxy triangle by target face centroid, computes barycentric coordinates on that proxy triangle, and interpolates the proxy UVs onto the target face. The output OBJ keeps the target mesh geometry while using the proxy texture atlas and material assignments.

Example:

```powershell
python transfer_texture_to_fullres_obj.py `
    --proxy-obj path/to/recon_restored.obj `
    --target-ply path/to/full_mesh.ply `
    --out-obj path/to/recon_fullres.obj `
    --overwrite
```

CLI arguments:

- `--proxy-obj`: Input textured proxy OBJ with triangle UVs and textures.
- `--target-ply`: Input full-resolution target PLY geometry.
- `--out-obj`: Output full-resolution textured OBJ path.
- `--overwrite`: Allow overwriting the output OBJ.

Required libraries:

```powershell
pip install numpy open3d
```

## `image_quality_eval_ref_d.py`

Computes depth PSNR between matching depth PNG filenames in a reference folder and a test folder. Used for **depth fusion evaluation**.

The script scans all `.png` files in the test folder, finds matching filenames in the reference folder. It evaluates only pixels that are valid in reference and test depth, optionally limited by `--depth-max-valid` (in mm on reference depth) and `--depth-mask-folder`.

For each matched image, it writes info to `metrics_depth_psnr.csv`. It also writes aggregate statistics to `metrics_depth_psnr_stats.txt`. When `--debug` is enabled, it exports JPG visualizations for squared-error PSNR and absolute depth difference under the output `debug` directory.

Example:

```powershell
python image_quality_eval_ref_d.py `
    --ref path/to/ref_depth `
    --test path/to/test_depth `
    --out path/to/metrics `
    --depth-max-valid 2000 `
    --debug
```

CLI arguments:

- `--ref`: Reference depth images folder.
- `--test`: Test depth images folder.
- `--out`: Output directory for CSV metrics, summary statistics, and optional debug images.
- `--depth-mask-folder`: Optional folder containing depth-mask PNGs with filenames matching the reference and test images. Valid non-zero mask depth pixels further restrict the evaluation domain.
- `--debug`: Write debug visualization JPGs to `debug/psnr` and `debug/depth` inside the output directory.
- `--debug-depth-scale`: Depth scale used to normalize absolute depth-difference debug images. Default: `20`.
- `--depth-max-valid`: Evaluate only pixels where the reference depth is finite, non-zero, and less than or equal to this value.
- `--depth-max`: Peak depth value used for PSNR computation. Default for 16 bit png depth: `65535.0`.

Required libraries:

```powershell
pip install numpy opencv-python
```

## Helper modules

These files contain shared utility functions used by the scripts above:

- `scene_tools.py`: Scene-folder, camera, trajectory, and alignment helpers.
- `scan_structs.py`: Lightweight data structures for scan frames and camera metadata.
- `ply_tools.py`: PLY mesh reading/writing and mesh data helpers.
- `r3d_io.py`: R3D capture parsing and extraction helpers.
- `image_tools.py`: Image encoding, decoding, scaling, and mask/visualization helpers.
- `mesh_tools.py`: Mesh processing utility functions.
- `transform.py`: Rigid transform, pose, projection, and SE(3) helper functions.
- `script_tools.py`: Small subprocess/command execution helpers.
- `gen_io.py`: Generic file I/O helpers for colors, depths, cameras, and related scene data.
