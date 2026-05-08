from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Scan:
    """
    3D scan description dataclass
    """
    version: int
    numFrames: int
    numSensors: int
    calibrations: List[np.ndarray]  # list of 4x4 (float64 in file)
    intrinsics: List[np.ndarray]    # list of 3x3 (float64 in file)
    frameSizes: List[Tuple[int, int]]  # (w, h)


@dataclass
class Frame:
    """
    3D scan frame dataclass
    """
    frameId: int
    sensorId: int
    colorBytes: bytes
    depthBytes: bytes
    colorT: float
    depthT: float
    poseM: np.ndarray