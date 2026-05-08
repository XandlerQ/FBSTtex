import bpy
import sys
import math
import mathutils
import os
import uuid

import numpy as np
from PIL import Image  # requires Pillow installed in Blender's Python

scripts_dir = bpy.path.abspath("//scripts")
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import r3d_io
import simkinect_noise_sim

# ============================================================
# CONFIG
# ============================================================

# Output relative root folder
BASE_OUTPUT_DIR = bpy.path.abspath("//run")

# Render resolution for the main pass
RENDER_WIDTH = 640
RENDER_HEIGHT = 480
JPEG_QUALITY = 95

# Clamp depth to this max (meters) for the Viewer/compositor
BACKGROUND_DEPTH_M = 25.0

# Target focal length in pixels
FX_TARGET = 525.0

# Per-output toggles
GENERATE_R3D = False
GENERATE_NOISY_IMAGES = False
GENERATE_GT_IMAGES_1X = True
GENERATE_GT_IMAGES_2X = False

# Choose render engine: True -> Cycles, False -> Eevee Next
USE_RAY_TRACING = False

# Enable depth emulation (holes/noise) after rendering deptt
EMULATE_REAL_DEPTH = True

# SimKinect tuning overrides (kept here for convenience)
SIMKINECT_DISCRETIZE_DISPARITY = False  # quantize disparity to 1/8 steps like Kinect.
SIMKINECT_SCALE_FACTOR = 175.0         # Barron/Bohg scale factor (see simkinect_noise_sim).

# Motion blur settings
ENABLE_MOTION_BLUR = False
MB_SAMPLES = 8        # number of sub-renders per frame when blur is on
MB_FRAC_MIN = 0.3     # min interpolation fraction toward previous pose
MB_FRAC_MAX = 0.999   # max interpolation fraction toward previous pose
MB_SEED = 2026        # RNG seed for inconsistent motion blur frame-to-frame
CLEAN_TEMP_AFTER = True  # remove temporary PNGs used for blur

# Camera / scan path
SENSOR_COUNT = 4          # number of sensors around the orbit
FRAMES_PER_SENSOR = 250   # frames per sensor
FPS = 30.0                # for the timestamps written to the R3D
RADIUS = 0.8              # orbit radius in meters
CAMERA_PATH_MODE = "cylinder"  # "sphere" or "cylinder"
CYLINDER_RADIUS = 1.0        # used when CAMERA_PATH_MODE == "cylinder"
CYLINDER_HEIGHT = 1.3       # used when CAMERA_PATH_MODE == "cylinder"
CAMERA_UP_SHIFT = 0.0        # global Z up-shift for sampled camera positions
CAMERA_LOOK_AT_TARGET = False  # if False, use mode-specific automatic look direction
LOOK_AT_TARGET = (0.0, 0.0, 0.0)  # point the camera looks at

# Pose noise (position + rotation).
POSITION_NOISE_STD = 0.00015  # meters
POSITION_NOISE_SEED = 12
ROT_NOISE_STD_DEG = 0.1       # degrees
ROT_NOISE_SEED = 34

# ============================================================
# PATHS
# ============================================================

scene = bpy.context.scene

base_root = BASE_OUTPUT_DIR
os.makedirs(base_root, exist_ok=True)

r3d_out_path = os.path.join(base_root, "scan.r3d")

# Output folders
color_dir = os.path.join(base_root, "color")
depth_dir = os.path.join(base_root, "depth")

color_gt_dir = os.path.join(base_root, "color_gt")
depth_gt_dir = os.path.join(base_root, "depth_gt")
color_2x_dir = os.path.join(base_root, "color_2x")
depth_2x_dir = os.path.join(base_root, "depth_2x")

# Temp folder for motion blur sub-renders
temp_dir = os.path.join(base_root, "temp")

os.makedirs(temp_dir, exist_ok=True)

if GENERATE_NOISY_IMAGES:
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

if GENERATE_GT_IMAGES_1X:
    os.makedirs(color_gt_dir, exist_ok=True)
    os.makedirs(depth_gt_dir, exist_ok=True)

if GENERATE_GT_IMAGES_2X:
    os.makedirs(color_2x_dir, exist_ok=True)
    os.makedirs(depth_2x_dir, exist_ok=True)

print("R3D output:", r3d_out_path if GENERATE_R3D else "(disabled)")
print("Noisy color images (JPEG) in:", color_dir if GENERATE_NOISY_IMAGES else "(disabled)")
print("Noisy depth PNGs (mm) in:", depth_dir if GENERATE_NOISY_IMAGES else "(disabled)")
print("GT 1x color in:", color_gt_dir if GENERATE_GT_IMAGES_1X else "(disabled)")
print("GT 1x depth in:", depth_gt_dir if GENERATE_GT_IMAGES_1X else "(disabled)")
print("GT 2x color in:", color_2x_dir if GENERATE_GT_IMAGES_2X else "(disabled)")
print("GT 2x depth in:", depth_2x_dir if GENERATE_GT_IMAGES_2X else "(disabled)")
print("Temp blur renders in:", temp_dir if ENABLE_MOTION_BLUR else "(disabled)")

simkinect_noise_sim.SIMKINECT_DISCRETIZE_DISPARITY = SIMKINECT_DISCRETIZE_DISPARITY
simkinect_noise_sim.SIMKINECT_SCALE_FACTOR = SIMKINECT_SCALE_FACTOR

# ============================================================
# COORDINATE SYSTEM CONVERSION
# ============================================================

blender_to_default = mathutils.Matrix((
    (1,  0,  0),
    (0, -1,  0),
    (0,  0, -1)
))

# ============================================================
# UTILS: INTRINSICS / EXTRINSICS
# ============================================================

def get_intrinsics(camera):
    """Returns intrinsics for blender camera"""
    cam = camera.data
    scene = bpy.context.scene

    f_mm = cam.lens
    
    sensor_width = cam.sensor_width
    sensor_height = cam.sensor_height
    
    resolution_x = scene.render.resolution_x
    resolution_y = scene.render.resolution_y
    
    scale = scene.render.resolution_percentage / 100.0
    pixel_aspect = scene.render.pixel_aspect_y / scene.render.pixel_aspect_x

    width = resolution_x * scale
    height = resolution_y * scale

    if cam.sensor_fit == "VERTICAL":
        sensor_size = sensor_height
        fx = f_mm / sensor_size * height
        fy = fx / pixel_aspect
    else:
        sensor_size = sensor_width
        fx = f_mm / sensor_size * width
        fy = fx / pixel_aspect

    cx = width / 2.0 - 0.5
    cy = height / 2.0 - 0.5

    return fx, fy, cx, cy, width, height


def get_pose_matrix(camera):
    """REturns a pose matrix for a blender camera"""
    cam_world = camera.matrix_world.copy()

    R = cam_world.to_3x3()
    T = camera.location.copy()

    R = R @ blender_to_default

    P = mathutils.Matrix((
        (R[0][0], R[0][1], R[0][2], T[0]),
        (R[1][0], R[1][1], R[1][2], T[1]),
        (R[2][0], R[2][1], R[2][2], T[2]),
        (0.0,     0.0,     0.0,     1.0),
    ))
    
    return P


def look_at(camera, target):
    """Adjusts the camera rotation to look at the target point"""
    cam_location = camera.location
    target = mathutils.Vector(target)
    forward = (cam_location - target).normalized()

    temp_right = mathutils.Vector((0, 0, 1))
    up = forward.cross(temp_right).normalized()
    right = up.cross(forward).normalized()

    rot_matrix = mathutils.Matrix((
        right,
        up,
        forward
    )).transposed()

    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = rot_matrix.to_quaternion()


def sensor_theta_deg(sensor_id: int, num_sensors: int) -> float:
    """Returns polar angle for a given sensor id and number of sensors for sphere trajectory mode"""
    if num_sensors <= 1:
        return 90.0
    return 90.0 - sensor_id * (90.0 / float(num_sensors))


def sensor_height_offset(sensor_id: int, num_sensors: int, cylinder_height: float) -> float:
    """Returns the z offset for a given sensor id and number of sensors for cylinder trajectory mode"""
    if num_sensors <= 1:
        return 0.0
    top = 0.5 * cylinder_height
    step = cylinder_height / float(num_sensors - 1)
    return top - sensor_id * step


def sensor_orbit_location(sensor_id: int, num_sensors: int, phi: float) -> mathutils.Vector:
    """Creates an orbit location for a given sensor id and number of sensors and an angle phi"""
    mode = CAMERA_PATH_MODE.lower()

    if mode == "sphere":
        theta_deg = sensor_theta_deg(sensor_id, num_sensors)
        theta = math.radians(theta_deg)
        x = RADIUS * math.sin(theta) * math.cos(phi)
        y = RADIUS * math.sin(theta) * math.sin(phi)
        z = RADIUS * math.cos(theta) + CAMERA_UP_SHIFT
    elif mode == "cylinder":
        x = CYLINDER_RADIUS * math.cos(phi)
        y = CYLINDER_RADIUS * math.sin(phi)
        z = sensor_height_offset(sensor_id, num_sensors, CYLINDER_HEIGHT) + CAMERA_UP_SHIFT
    else:
        raise ValueError(f"Unsupported CAMERA_PATH_MODE: {CAMERA_PATH_MODE!r}. Use 'sphere' or 'cylinder'.")

    return mathutils.Vector((x, y, z))


def camera_look_target_for_location(cam_loc: mathutils.Vector) -> mathutils.Vector:
    """Trajectory mode-specific look at target"""
    if CAMERA_LOOK_AT_TARGET:
        return mathutils.Vector(LOOK_AT_TARGET)

    mode = CAMERA_PATH_MODE.lower()
    if mode == "sphere":
        # Look to the center of the sampled sphere.
        return mathutils.Vector((0.0, 0.0, CAMERA_UP_SHIFT))
    if mode == "cylinder":
        # Look horizontally toward the cylinder axis at the same z.
        return mathutils.Vector((0.0, 0.0, cam_loc.z))

    raise ValueError(f"Unsupported CAMERA_PATH_MODE: {CAMERA_PATH_MODE!r}. Use 'sphere' or 'cylinder'.")

def get_depth_from_viewer_mm():
    """Accesses depth from the viewer"""
    depth_img = bpy.data.images.get("Viewer Node")
    
    if depth_img is None:
        raise RuntimeError("Viewer Node image not found. Is the compositor Viewer node present?")

    w_img, h_img = depth_img.size
    ch = depth_img.channels
    pixels = np.array(depth_img.pixels[:], dtype=np.float32)

    if ch == 1:
        depth_m = pixels.reshape((h_img, w_img))
    else:
        depth_m = pixels[0::ch].reshape((h_img, w_img))

    depth_m = np.flipud(depth_m)

    depth_mm = depth_m * 1000.0
    depth_mm = np.clip(depth_mm, 0.0, 65535.0).astype(np.uint16)
    
    return depth_mm


def frame_stem(timestep: int, sensor_id: int) -> str:
    return f"frame_{timestep:06d}_sensor{sensor_id}"

# ============================================================
# MOTION BLUR HELPERS
# ============================================================

_mb_rng = np.random.default_rng(MB_SEED)

def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    a = 0.055
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, (1.0 + a) * np.power(x, 1.0 / 2.4) - a)

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))

def save_rgb_linear_as_jpeg(rgb_lin: np.ndarray, path: str, quality: int = 95):
    if rgb_lin.ndim != 3 or rgb_lin.shape[2] != 3:
        raise RuntimeError(f"Expected RGB image [H,W,3], got {rgb_lin.shape}")

    rgb_srgb = linear_to_srgb(rgb_lin)
    rgb_u8 = np.ascontiguousarray((rgb_srgb * 255.0 + 0.5).astype(np.uint8))
    Image.fromarray(rgb_u8, mode="RGB").save(path, quality=int(quality), subsampling=0)

# ============================================================
# RENDER SCENE SETUP
# ============================================================

prefs = bpy.context.preferences

if USE_RAY_TRACING:
    scene.render.engine = "CYCLES"
    if "cycles" in prefs.addons:
        cprefs = prefs.addons["cycles"].preferences
        cprefs.compute_device_type = cprefs.compute_device_type or "CUDA"
        for dev in cprefs.devices:
            dev.use = dev.type in {"CUDA", "OPTIX", "METAL"}
    scene.cycles.device = "GPU"
    scene.cycles.samples = 4
else:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    eevee = scene.eevee
    eevee.taa_samples = 2
    eevee.taa_render_samples = 2

scene.render.resolution_x = int(RENDER_WIDTH)
scene.render.resolution_y = int(RENDER_HEIGHT)
scene.render.resolution_percentage = 100

cam = scene.camera.data
scene.render.pixel_aspect_x = 1.0
scene.render.pixel_aspect_y = 1.0
cam.sensor_fit = "HORIZONTAL"

vs = scene.view_settings
vs.view_transform = "Standard"
vs.look = "None"
vs.exposure = 0.0
vs.gamma = 1.0
vs.white_balance_temperature = 6500
vs.white_balance_tint = 10.0
scene.display_settings.display_device = "sRGB"

scale = scene.render.resolution_percentage / 100.0
width_px = scene.render.resolution_x * scale
cam.lens = float(FX_TARGET) * cam.sensor_width / width_px

scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = int(JPEG_QUALITY)
scene.render.image_settings.color_mode = "RGB"

# Enable Z pass
view_layer = bpy.context.view_layer
view_layer.use_pass_z = True

# Ensure compositor runs
scene.render.use_compositing = True

# ============================================================
# POSE NOISE
# ============================================================

_pos_rng = np.random.default_rng(POSITION_NOISE_SEED)
_rot_rng = np.random.default_rng(ROT_NOISE_SEED)

def apply_pose_with_noise(camera, perfect_loc: mathutils.Vector, target, pos_std_m: float, rot_std_deg: float):
    """
    Sets camera to perfect pose (loc + look_at), then applies gaussian position noise
    and gaussian rotation noise (local yaw/pitch/roll).
    """
    camera.location = perfect_loc
    look_at(camera, target)  # sets rotation_quaternion

    # position noise
    if pos_std_m > 0.0:
        dx, dy, dz = _pos_rng.normal(loc=0.0, scale=pos_std_m, size=3)
        camera.location.x += float(dx)
        camera.location.y += float(dy)
        camera.location.z += float(dz)

    # rotation noise
    if rot_std_deg > 0.0:
        rx, ry, rz = _rot_rng.normal(loc=0.0, scale=math.radians(rot_std_deg), size=3)
        noise_q = mathutils.Euler((float(rx), float(ry), float(rz)), "XYZ").to_quaternion()
        camera.rotation_mode = "QUATERNION"
        camera.rotation_quaternion = camera.rotation_quaternion @ noise_q


def set_camera_pose(camera, location: mathutils.Vector, rotation_quaternion: mathutils.Quaternion):
    camera.location = location.copy()
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = rotation_quaternion.copy()

# ============================================================
# Compositor: Depth -> Viewer
# ============================================================

scene.use_nodes = True
tree = scene.node_tree
nodes = tree.nodes
links = tree.links
nodes.clear()

rlayers = nodes.new("CompositorNodeRLayers")

viewer = nodes.new("CompositorNodeViewer")
viewer.use_alpha = False

clamp_depth = nodes.new("CompositorNodeMath")
clamp_depth.operation = "MINIMUM"
clamp_depth.inputs[1].default_value = BACKGROUND_DEPTH_M

links.new(rlayers.outputs["Depth"], clamp_depth.inputs[0])
links.new(clamp_depth.outputs[0], viewer.inputs[0])

# ============================================================
# CAMERA / SENSOR CALIBRATION
# ============================================================

# Cache the initial poses of all sensors for the calibration block of the r3d file
camera = scene.camera

if not camera:
    raise RuntimeError("No active camera set in the scene.")

fx, fy, cx, cy, width, height = get_intrinsics(camera)

sensor_abs_poses = []
first_frame_pose_by_sensor = {}
phi0 = -math.pi

for sensor_id in range(SENSOR_COUNT):
    perfect_loc = sensor_orbit_location(sensor_id, SENSOR_COUNT, phi0)
    
    apply_pose_with_noise(
        camera=camera,
        perfect_loc=perfect_loc,
        target=camera_look_target_for_location(perfect_loc),
        pos_std_m=POSITION_NOISE_STD,
        rot_std_deg=ROT_NOISE_STD_DEG,
    )
    
    bpy.context.view_layer.update()

    first_frame_pose_by_sensor[sensor_id] = (
        camera.location.copy(),
        camera.rotation_quaternion.copy(),
    )
    
    P = get_pose_matrix(camera).copy()
    
    sensor_abs_poses.append(P)

calibrations = []

if SENSOR_COUNT >= 2:
    for a in range(SENSOR_COUNT):
        for b in range(a + 1, SENSOR_COUNT):
            pose_a = sensor_abs_poses[a]
            pose_b = sensor_abs_poses[b]
            T_a_to_b = pose_b.inverted() @ pose_a
            calibrations.append(T_a_to_b)

assert len(calibrations) == SENSOR_COUNT * (SENSOR_COUNT - 1) // 2

# ============================================================
# PREV POSE INIT (for motion blur on first frame)
# ============================================================

prev_pose_by_sensor = {}

phi_last = -math.pi + (2.0 * math.pi) * ((FRAMES_PER_SENSOR - 1) / float(FRAMES_PER_SENSOR))

for sensor_id in range(SENSOR_COUNT):
    camera.location = sensor_orbit_location(sensor_id, SENSOR_COUNT, phi_last)
    look_at(camera, camera_look_target_for_location(camera.location))
    bpy.context.view_layer.update()

    prev_pose_by_sensor[sensor_id] = (camera.location.copy(), camera.rotation_quaternion.copy())

# ============================================================
# MAIN LOOP: MULTI-SENSOR SEQUENCE
# ============================================================

def render_color_and_depth(
    color_path,
    depth_png_path,
    emulate_real_depth: bool = False,
    motion_blur: bool = False,
    prev_pose=None,  # (Vector loc, Quaternion rot)
):
    """
    If motion_blur=True, averages MB_SAMPLES renders between previous and current FULL pose
    by rendering sub-samples to temp PNGs and averaging in linear.
    Depth is taken from the FINAL (current pose) render only
    """

    if motion_blur and ENABLE_MOTION_BLUR and MB_SAMPLES >= 2:
        cur_loc = camera.location.copy()
        cur_rot = camera.rotation_quaternion.copy()

        if prev_pose is None:
            prev_loc = cur_loc.copy()
            prev_rot = cur_rot.copy()
        else:
            prev_loc, prev_rot = prev_pose
            prev_loc = prev_loc.copy()
            prev_rot = prev_rot.copy()

        frac = float(_mb_rng.uniform(MB_FRAC_MIN, MB_FRAC_MAX))
        frac = max(0.0, min(1.0, frac))
        fractions = np.linspace(frac, 0.0, int(MB_SAMPLES), dtype=np.float32)

        orig_filepath = scene.render.filepath
        orig_format = scene.render.image_settings.file_format
        orig_quality = scene.render.image_settings.quality
        orig_color_mode = scene.render.image_settings.color_mode
        orig_color_depth = scene.render.image_settings.color_depth

        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"

        color_accum = None
        tmp_paths = []
        uid = uuid.uuid4().hex
        base = os.path.splitext(os.path.basename(color_path))[0]

        try:
            for i, f in enumerate(fractions):
                sample_loc = cur_loc.lerp(prev_loc, float(f))
                sample_rot = cur_rot.slerp(prev_rot, float(f))

                camera.location = sample_loc
                camera.rotation_mode = "QUATERNION"
                camera.rotation_quaternion = sample_rot
                bpy.context.view_layer.update()

                tmp_path = os.path.join(temp_dir, f"{base}_mb_{uid}_{i:02d}.png")
                tmp_paths.append(tmp_path)

                scene.render.filepath = tmp_path
                bpy.ops.render.render(write_still=True)

                with Image.open(tmp_path) as im:
                    im = im.convert("RGB")
                    rgb = np.asarray(im, dtype=np.float32) / 255.0
                rgb_lin = srgb_to_linear(rgb)

                if color_accum is None:
                    color_accum = rgb_lin
                else:
                    color_accum += rgb_lin

            color_accum /= float(len(fractions))
            
            save_rgb_linear_as_jpeg(color_accum, color_path, quality=orig_quality)

            depth_mm = get_depth_from_viewer_mm()

        finally:
            scene.render.filepath = orig_filepath
            scene.render.image_settings.file_format = orig_format
            scene.render.image_settings.quality = orig_quality
            scene.render.image_settings.color_mode = orig_color_mode
            scene.render.image_settings.color_depth = orig_color_depth

            if CLEAN_TEMP_AFTER:
                for p in tmp_paths:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
    else:
        scene.render.filepath = color_path
        bpy.ops.render.render(write_still=True)

        if not os.path.exists(color_path):
            raise RuntimeError(f"Color image not found: {color_path}")

        depth_mm = get_depth_from_viewer_mm()

    if emulate_real_depth:
        depth_mm = simkinect_noise_sim.add_simkinect_depth_emulation(depth_mm_u16=depth_mm, fx=fx)

    Image.fromarray(depth_mm, mode="I;16").save(depth_png_path, compress_level=3)


total_frames = SENSOR_COUNT * FRAMES_PER_SENSOR


def noisy_output_paths(stem: str):
    if GENERATE_NOISY_IMAGES:
        return (
            os.path.join(color_dir, f"{stem}_color.jpg"),
            os.path.join(depth_dir, f"{stem}_depth.png"),
            False,
        )
    return (
        os.path.join(temp_dir, f"{stem}_color_for_r3d.jpg"),
        os.path.join(temp_dir, f"{stem}_depth_for_r3d.png"),
        True,
    )

try:
    r3d = None
    try:
        if GENERATE_R3D:
            r3d = open(r3d_out_path, "wb")
            r3d_io.write_header_r3d(
                r3d,
                num_frames=total_frames,
                num_sensors=SENSOR_COUNT,
                fx=fx, fy=fy, cx=cx, cy=cy,
                width=width, height=height,
                calibrations=calibrations
            )

        global_frame_idx = 0

        for t_idx in range(FRAMES_PER_SENSOR):
            phi = -math.pi + (2.0 * math.pi) * (t_idx / float(FRAMES_PER_SENSOR))
            t_sec = t_idx / FPS

            for sensor_id in range(SENSOR_COUNT):
                global_frame_idx += 1
                scene.frame_set(global_frame_idx)

                if t_idx == 0:
                    first_loc, first_rot = first_frame_pose_by_sensor[sensor_id]
                    set_camera_pose(camera, first_loc, first_rot)
                else:
                    perfect_loc = sensor_orbit_location(sensor_id, SENSOR_COUNT, phi)
                    apply_pose_with_noise(
                        camera=camera,
                        perfect_loc=perfect_loc,
                        target=camera_look_target_for_location(perfect_loc),
                        pos_std_m=POSITION_NOISE_STD,
                        rot_std_deg=ROT_NOISE_STD_DEG,
                    )
                bpy.context.view_layer.update()

                stem = frame_stem(t_idx, sensor_id)
                prev_pose = prev_pose_by_sensor[sensor_id]

                noisy_color_path = None
                noisy_depth_path = None
                noisy_paths_are_temp = False

                if GENERATE_R3D or GENERATE_NOISY_IMAGES:
                    noisy_color_path, noisy_depth_path, noisy_paths_are_temp = noisy_output_paths(stem)
                    
                    render_color_and_depth(
                        color_path=noisy_color_path,
                        depth_png_path=noisy_depth_path,
                        emulate_real_depth=EMULATE_REAL_DEPTH,
                        motion_blur=ENABLE_MOTION_BLUR,
                        prev_pose=prev_pose,
                    )

                # Store current noisy pose for next frame
                prev_pose_by_sensor[sensor_id] = (camera.location.copy(), camera.rotation_quaternion.copy())

                if GENERATE_R3D:
                    with open(noisy_color_path, "rb") as cf:
                        color_bytes = cf.read()
                    with open(noisy_depth_path, "rb") as df:
                        depth_bytes = df.read()

                    pose_M = get_pose_matrix(camera)
                    r3d_io.write_frame_r3d(
                        r3d,
                        sensor_id=sensor_id,
                        color_bytes=color_bytes,
                        depth_bytes=depth_bytes,
                        color_t=t_sec,
                        depth_t=t_sec,
                        pose_matrix=pose_M,
                    )

                if noisy_paths_are_temp:
                    for path in (noisy_color_path, noisy_depth_path):
                        try:
                            os.remove(path)
                        except OSError:
                            pass

                if GENERATE_GT_IMAGES_1X:
                    color_gt_path = os.path.join(color_gt_dir, f"{stem}_color.jpg")
                    depth_gt_path = os.path.join(depth_gt_dir, f"{stem}_depth.png")
                    render_color_and_depth(
                        color_path=color_gt_path,
                        depth_png_path=depth_gt_path,
                        emulate_real_depth=False,
                        motion_blur=False,
                    )

                if GENERATE_GT_IMAGES_2X:
                    base_rx = scene.render.resolution_x
                    base_ry = scene.render.resolution_y
                    scene.render.resolution_x = int(base_rx * 2)
                    scene.render.resolution_y = int(base_ry * 2)

                    try:
                        color_2x_path = os.path.join(color_2x_dir, f"{stem}_color.jpg")
                        depth_2x_path = os.path.join(depth_2x_dir, f"{stem}_depth.png")
                        render_color_and_depth(
                            color_path=color_2x_path,
                            depth_png_path=depth_2x_path,
                            emulate_real_depth=False,
                            motion_blur=False,
                        )
                    finally:
                        scene.render.resolution_x = base_rx
                        scene.render.resolution_y = base_ry

                print(
                    f"Wrote frame {global_frame_idx}/{total_frames} "
                    f"(sensor {sensor_id}, t={t_idx})"
                )
    finally:
        if r3d is not None:
            r3d.close()

    print("Done. R3D:", r3d_out_path if GENERATE_R3D else "(disabled)")
    print("Noisy color JPEGs:", color_dir if GENERATE_NOISY_IMAGES else "(disabled)")
    print("Noisy depth PNGs (mm):", depth_dir if GENERATE_NOISY_IMAGES else "(disabled)")
    print("GT 1x color JPEGs:", color_gt_dir if GENERATE_GT_IMAGES_1X else "(disabled)")
    print("GT 1x depth PNGs (mm):", depth_gt_dir if GENERATE_GT_IMAGES_1X else "(disabled)")
    print("GT 2x color JPEGs:", color_2x_dir if GENERATE_GT_IMAGES_2X else "(disabled)")
    print("GT 2x depth PNGs (mm):", depth_2x_dir if GENERATE_GT_IMAGES_2X else "(disabled)")

finally:
    print("OK")
