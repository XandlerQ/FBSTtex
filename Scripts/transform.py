from typing import Optional, Tuple
import numpy as np

def invert_transform_rt(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Invert transformation matrix, returns the rotation matrix and translation vector tuple"""
    R = M[:3, :3]
    t = M[:3, 3]
    Rinv = R.T
    tinv = -Rinv @ t
    return Rinv, tinv

def invert_transform(M: np.ndarray) -> np.ndarray:
    """Invert transformation matrix, returns the inverted transformation matrix"""
    R = M[:3, :3]
    t = M[:3, 3]

    Rinv = R.T
    tinv = -Rinv @ t

    Minv = np.eye(4, dtype=M.dtype)
    Minv[:3, :3] = Rinv
    Minv[:3, 3] = tinv

    return Minv


def apply_transform(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    R = M[:3, :3]
    t = M[:3, 3]
    
    return R @ p + t

def build_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R[:3, :3]
    M[:3, 3] = t[:3]
    return M


def se3_to_transform(rvec: np.ndarray, t: np.ndarray) -> np.ndarray:
    import cv2

    rmat, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return build_transform(rmat, np.asarray(t, dtype=np.float64).reshape(3)).astype(np.float64)


def transform_to_se3(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return rvec.reshape(3), T[:3, 3].copy()


def compose_transforms(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def rotation_matrix_from_vectors(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
    """
    Compute a rotation matrix R such that:
        R @ from_vec ~= to_vec
    """
    eps = 1e-12
    a = np.asarray(from_vec, dtype=np.float64)
    b = np.asarray(to_vec, dtype=np.float64)

    a /= np.linalg.norm(a) + eps
    b /= np.linalg.norm(b) + eps

    c = float(np.dot(a, b))

    if c > 1.0 - eps:
        return np.eye(3, dtype=np.float64)

    if c < -1.0 + eps:
        # 180-degree case: choose any axis orthogonal to a.
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(a, helper))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, helper)
        axis /= np.linalg.norm(axis) + eps
        return -np.eye(3, dtype=np.float64) + 2.0 * np.outer(axis, axis)

    v = np.cross(a, b)
    s = np.linalg.norm(v)

    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )

    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s + eps))


def rotation_to_quaternion_wxyz(R: np.ndarray) -> Tuple[float, float, float, float]:
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    
    tr = m00 + m11 + m22
    
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (m21 - m12) / S
        qy = (m02 - m20) / S
        qz = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / S
        qx = 0.25 * S
        qy = (m01 + m10) / S
        qz = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / S
        qx = (m01 + m10) / S
        qy = 0.25 * S
        qz = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / S
        qx = (m02 + m20) / S
        qy = (m12 + m21) / S
        qz = 0.25 * S
    
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    
    return tuple(q)


def backproject(u: float, v: float, depth: float,
                            fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    X = depth * (u - cx) / fx
    Y = depth * (v - cy) / fy
    Z = depth
    
    return np.array([X, Y, Z], dtype=np.float64)


def project(point: np.ndarray,
            fx: float, fy: float, cx: float, cy: float) -> Optional[Tuple[float, float]]:
    """
    Projects a point in camera space onto the image, returning (u, v)
    """
    Z = point[2]
    # If behind camera, return None
    if Z <= 0:
        return None
    
    X, Y = point[0], point[1]
    u = fx * (X / Z) + cx
    v = fy * (Y / Z) + cy
    return (u, v)
