# CMC3D Reconstruction And Texturing Pipeline

This repository contains the full workflow used to create textured 3D meshes from Kinect-style RGB-D scans. The pipeline has three main parts:

- **CMC3D**: the real-time 3D scanning software based on CopyMe3D used to capture an object and export a reconstructed mesh plus an `.r3d` sequence.
- **Scripts**: post-processing tools, including `r3d_recon_pipeline.py`, which prepares the scan for texturing and runs the external texturing stage.
- **syndatagen**: Blender-based tools for generating synthetic RGB-D sequences, `.r3d` files, and reference data for testing and evaluation.

The detailed documentation for each component is kept in its own folder:

- `CMC3D/README_CMC3D.md`
- `Scripts/README_SCRIPTS.md`
- `syndatagen/README_SYNDATAGEN.md`

## Output Of The Pipeline

The expected final output is a textured mesh generated from:

- a mesh exported from CMC3D, usually `.ply`;
- an `.r3d` file exported from CMC3D, containing all scan frames and the estimated camera pose for each frame;
- the full sequence preprocessing + texturing with MVS-Texturing script `r3d_recon_pipeline.py`.

The `.r3d` camera poses are important for texture quality. For real scans, use the provided CMC3D scanner configuration and run one post-reconstruction refinement step before exporting. This produces a better image and pose sequence for the external texturing pipeline.

## 1. Build And Use CMC3D

Build CMC3D first. Follow the complete build instructions in:

```text
CMC3D/README.md
```

For a real object scan:

1. Start CMC3D with the recommended scanner settings provided with the CMC3D folder.
2. Place the reconstruction volume around the object.
3. Capture the object with an RGB-D sensor.
4. Run one post-reconstruction refinement step.
5. Export the reconstructed mesh as `.ply`.
6. Export the scan sequence as `.r3d`.

The `.ply` is the geometry for texturing. The `.r3d` contains the color/depth frames and the estimated poses used to project images onto that geometry.

## 2. Build MVS-Texturing

The texture stage uses MVS-Texturing:

```text
https://github.com/nmoehrle/mvs-texturing
```

The original project documents the standard build as cloning the repository, creating a `build` directory, running CMake, and compiling. On Windows, it is convenient to build it from the **MSYS2 MinGW x64** shell.

Install MSYS2 from (if not already):

- https://www.msys2.org/

Open the **MSYS2 MinGW x64** shell and update it:

```bash
pacman -Syu
# If MSYS2 asks you to close the shell, close it, reopen MSYS2 MinGW x64, then:
pacman -Syu
```

Use the **MinGW x64** shell for every command below.

Install MSYS2 packages:

```bash
pacman -S --needed \
  git \
  mingw-w64-x86_64-toolchain \
  mingw-w64-x86_64-cmake \
  mingw-w64-x86_64-ninja \
  mingw-w64-x86_64-pkg-config \
  mingw-w64-x86_64-libpng \
  mingw-w64-x86_64-libjpeg-turbo \
  mingw-w64-x86_64-libtiff \
  mingw-w64-x86_64-tbb
```

Clone and build:

```bash
git clone https://github.com/nmoehrle/mvs-texturing.git
cd mvs-texturing
mkdir -p build
cd build
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ..
ninja
```

After the build, the executable needed by the pipeline should be:

```text
mvs-texturing/build/apps/texrecon/texrecon.exe
```

If CMake reports a missing dependency, install the corresponding MSYS2 MinGW x64 package and rerun the CMake step. The MVS-Texturing build also downloads and builds some bundled dependencies during configuration/build, so the first build needs network access.

## 3. Run The Texturing Pipeline

Install the required dependencies:

```powershell
pip install numpy opencv-python open3d numba scipy pupil-apriltags
```

The main post-processing script is:

```text
Scripts/r3d_recon_pipeline.py
```

Run it with the `.r3d` sequence, the exported CMC3D mesh, an output folder, and the path to `texrecon.exe`:

```powershell
python Scripts/r3d_recon_pipeline.py `
    --r3d-file path/to/capture.r3d `
    --mesh-ply path/to/capture_mesh.ply `
    --out-root path/to/texturing_output `
    --texrecon-exe path/to/mvs-texturing/build/apps/texrecon/texrecon.exe
```

The script extracts the sequence, optionally fuses depth maps, preprocesses color/depth frames, runs MVS-Texturing, restores faces removed during proxy texturing, and transfers texture information back to the full-resolution mesh when mesh decimation is enabled.

See `Scripts/README.md` for all command-line options, required Python packages, intermediate outputs, and helper scripts.

## 4. Synthetic Data

The synthetic data generator is provided for controlled experiments, testing, and evaluation. It uses Blender to generate RGB-D sequences, camera poses, optional noisy Kinect-style depth, and optionally `.r3d` files that can be processed by the same reconstruction and texturing scripts.

See:

```text
syndatagen/README.md
```

Typical synthetic workflow:

1. Open the provided Blender scene.
2. Put the target object into the documented scene collection.
3. Configure and run the synthetic generation script.
4. Use the generated `.r3d`, images, poses, and reference data with the CMC3D and script pipeline as needed.

Additional synthetic-data helper scripts can align reconstructed CMC3D meshes back into the Blender coordinate system and compute reconstruction error against the ground-truth scene.
