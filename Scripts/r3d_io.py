"""
r3d_io.py

Custom Fablitec Full-Person Scanner .r3d file input/output
"""

import struct
from typing import BinaryIO, List, Tuple
import numpy as np

from scan_structs import Scan, Frame

# 8 byte preabmle word for r3d files
PREAMBLE = b"FABLITEC"
# Little-endian throughout
LE = "<"


def choose(n: int, k: int) -> int:
    """
    Returns a binomial coefficient "n choose k" 
    """
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    if k == 0:
        return 1
    r = 1
    for i in range(1, k + 1):
        r = r * (n - k + i) // i
    return r



def read_exact(file: BinaryIO, n: int) -> bytes:
    """
    Reads exact amount of bytes from the given file
    """
    bytes = file.read(n)
    if len(bytes) != n:
        raise EOFError(f"Unexpected EOF (wanted {n} bytes, got {len(bytes)})")
    return bytes


def read_int32(file: BinaryIO) -> int:
    """
    Reads an int32 from the given file
    """
    return struct.unpack(LE + "i", read_exact(file, 4))[0]


def read_float32(file: BinaryIO) -> float:
    """
    Reads a float32 from the given file
    """
    return struct.unpack(LE + "f", read_exact(file, 4))[0]


def read_double64(file: BinaryIO) -> float:
    """
    Reads a double64 from the given file
    """
    return struct.unpack(LE + "d", read_exact(file, 8))[0]


def read_ints(file: BinaryIO, count: int) -> List[int]:
    """
    Reads a series of int from the given file
    """
    return list(struct.unpack(LE + f"{count}i", read_exact(file, 4 * count)))


def read_floats(file: BinaryIO, count: int) -> List[float]:
    """
    Reads a series of float32 from the given file
    """
    return list(struct.unpack(LE + f"{count}f", read_exact(file, 4 * count)))


def read_doubles(file: BinaryIO, count: int) -> List[float]:
    """
    Reads a series of double64 from the given file
    """
    return list(struct.unpack(LE + f"{count}d", read_exact(file, 8 * count)))


def write_int32(file: BinaryIO, value: int):
    """
    Writes an int32 to the given file
    """
    file.write(struct.pack(LE + "i", int(value)))


def write_float32(file: BinaryIO, value: float):
    """
    Writes a float32 to the given file
    """
    file.write(struct.pack(LE + "f", float(value)))


def write_double64(file: BinaryIO, value: float):
    """
    Writes a double64 to the given file
    """
    file.write(struct.pack(LE + "d", float(value)))


def write_ints(file: BinaryIO, values: List[int]):
    """
    Writes a series of int32 values to the given file
    """
    if not values:
        return
    file.write(struct.pack(LE + f"{len(values)}i", *[int(v) for v in values]))


def write_floats(file: BinaryIO, values: List[float]):
    """
    Writes a series of float32 values to the given file
    """
    if not values:
        return
    file.write(struct.pack(LE + f"{len(values)}f", *[float(v) for v in values]))


def write_doubles(file: BinaryIO, values: List[float]):
    """
    Writes a series of double64 values to the given file
    """
    if not values:
        return
    file.write(struct.pack(LE + f"{len(values)}d", *[float(v) for v in values]))


def write_scan_description(file: BinaryIO,
                           numFrames: int,
                           numSensors: int,
                           calibrations: List[np.ndarray],
                           intrinsics: List[np.ndarray],
                           frameSizes: List[Tuple[int, int]],
                           version: int = 3):
    """
    Writes the r3d file header before per-frame data
    """
    file.write(PREAMBLE)
    write_int32(file, version)
    write_int32(file, numFrames)
    write_int32(file, numSensors)

    if numSensors >= 2:
        expected = choose(numSensors, 2)
        
        if len(calibrations) != expected:
            raise ValueError(f"Expected {expected} calibration matrices, got {len(calibrations)}")
        
        for M in calibrations:
            values = np.asarray(M, dtype=np.float64).T.reshape(-1).tolist()
            write_doubles(file, values)

    if len(intrinsics) != numSensors:
        raise ValueError("intrinsics length must match numSensors")
    
    if len(frameSizes) != numSensors:
        raise ValueError("frameSizes length must match numSensors")

    for K, (w, h) in zip(intrinsics, frameSizes):
        write_int32(file, int(w))
        write_int32(file, int(h))
        values = np.asarray(K, dtype=np.float64).T.reshape(-1).tolist()
        write_doubles(file, values)


def write_frame(f: BinaryIO, frame: Frame):
    write_int32(f, frame.sensorId)

    write_int32(f, len(frame.colorBytes))
    f.write(frame.colorBytes)
    write_int32(f, len(frame.depthBytes))
    f.write(frame.depthBytes)

    write_double64(f, frame.colorT)
    write_double64(f, frame.depthT)

    pose_values = np.asarray(frame.poseM, dtype=np.float32).T.reshape(-1).tolist()
    write_floats(f, pose_values)


def read_scan_description(file: BinaryIO) -> Scan:
    """
    Reads the entire r3d file header before the per frame data
    """
    # Read the preamble
    preamble = read_exact(file, 8)
    if preamble != PREAMBLE:
        raise ValueError("Not a Fablitec .r3d file: missing 'FABLITEC' preamble")

    # Read the file version, expect version 3
    version = read_int32(file)
    if version != 3:
        raise ValueError(f"Unsupported version: {version}")

    
    numFrames = read_int32(file)
    numSensors = read_int32(file)
    
    calibrations: List[np.ndarray] = []
    
    # If more than one sensor read calibration extrinsics
    if numSensors >= 2:
        # Binomial coefficient of combinations
        combinations = choose(numSensors, 2)
        
        for _ in range(combinations):
            values = read_doubles(file, 16)
            # Expect column major
            M = np.array(values, dtype=np.float64).reshape((4, 4)).T
            
            if np.isnan(M.sum()):
                raise ValueError("Invalid calibration matrix (contains NaN)")
            
            calibrations.append(M)

    intrinsics: List[np.ndarray] = []
    frameSizes: List[Tuple[int, int]] = []
    
    for _ in range(numSensors):
        w = read_int32(file)
        h = read_int32(file)
        frameSizes.append((w, h))
        
        values = read_doubles(file, 9)
        K = np.array(values, dtype=np.float64).reshape((3, 3)).T
        intrinsics.append(K)

    return Scan(
        version=version,
        numFrames=numFrames,
        numSensors=numSensors,
        calibrations=calibrations,
        intrinsics=intrinsics,
        frameSizes=frameSizes,
    )
    
    
def read_frame(f: BinaryIO, frameId: int = 0) -> Frame:
    # Read sensor id
    sId = read_int32(f)
    
    # Read color byte count and color bytes
    colorLen = read_int32(f)
    colorBytes = read_exact(f, colorLen)
    # Read depth byte count and color bytes
    depthLen = read_int32(f)
    depthBytes = read_exact(f, depthLen)
    
    # Read frame timestamps
    colorT = read_double64(f)
    depthT = read_double64(f)
    
    # Read pose, expect column major
    poseValues = read_floats(f, 16)
    P = np.array(poseValues, dtype=np.float64).reshape(4, 4).T
    
    return Frame(
        frameId = frameId,
        sensorId = sId,
        colorBytes = colorBytes,
        depthBytes = depthBytes,
        colorT = colorT,
        depthT = depthT,
        poseM = P
    )
