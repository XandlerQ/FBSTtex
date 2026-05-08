import struct

PREAMBLE = b"FABLITEC"
VERSION = 3


def write_header_r3d(
    f,
    num_frames: int,
    num_sensors: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: float,
    height: float,
    calibrations,
):
    f.write(PREAMBLE)
    f.write(struct.pack("<i", VERSION))
    f.write(struct.pack("<i", num_frames))
    f.write(struct.pack("<i", num_sensors))

    if num_sensors >= 2:
        for M in calibrations:
            vals = []
            for col in range(4):
                for row in range(4):
                    vals.append(float(M[row][col]))
            f.write(struct.pack("<16d", *vals))

    w = int(width)
    h = int(height)

    K = [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]
    K_vals = []
    for col in range(3):
        for row in range(3):
            K_vals.append(float(K[row][col]))

    for _ in range(num_sensors):
        f.write(struct.pack("<i", w))
        f.write(struct.pack("<i", h))
        f.write(struct.pack("<9d", *K_vals))


def write_frame_r3d(f, sensor_id, color_bytes, depth_bytes, color_t, depth_t, pose_matrix):
    f.write(struct.pack("<i", int(sensor_id)))
    f.write(struct.pack("<i", len(color_bytes)))
    f.write(color_bytes)
    f.write(struct.pack("<i", len(depth_bytes)))
    f.write(depth_bytes)
    f.write(struct.pack("<d", float(color_t)))
    f.write(struct.pack("<d", float(depth_t)))

    pose_vals = []
    for col in range(4):
        for row in range(4):
            pose_vals.append(float(pose_matrix[row][col]))
    f.write(struct.pack("<16f", *pose_vals))
