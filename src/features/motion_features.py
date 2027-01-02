"""Causal horizontal acceleration and cumulative-risk postprocessing."""
import numpy as np
from scipy.optimize import isotonic_regression

ACCELERATION_NAMES = tuple(
    f"{actor}_acceleration_{component}"
    for actor in ("robot", "human")
    for component in ("x", "z", "magnitude")
)


def acceleration_features(timestamps, robot_positions, human_positions):
    """Fit position = offset + velocity*t + acceleration*t²/2 over observed frames."""
    t = np.asarray(timestamps, dtype=float)
    if (t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or t[-1] > 0):
        raise ValueError("Expected at least three increasing nonpositive timestamps")
    design = np.column_stack((np.ones_like(t), t, 0.5 * t**2))
    values = []
    for positions in (robot_positions, human_positions):
        xyz = np.asarray(positions, dtype=float)
        if xyz.shape != (len(t), 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected one finite 3D position per timestamp")
        acceleration = np.linalg.lstsq(design, xyz[:, [0, 2]], rcond=None)[0][2]
        values.extend([*acceleration, np.linalg.norm(acceleration)])
    return np.asarray(values, dtype=np.float32)


def project_risks(predictions):
    """Least-squares projection onto 0 <= p1 <= p2 <= p3 <= 1 per action."""
    p = np.asarray(predictions, dtype=float)
    if p.ndim != 2 or p.shape[1] != 9 or not np.isfinite(p).all():
        raise ValueError("Expected a finite (episodes, 9) matrix in action-major order")
    result = p.copy()
    for row in result.reshape(-1, 3):
        if row[0] > row[1] or row[1] > row[2]:
            row[:] = isotonic_regression(row).x
    return np.clip(result, 0, 1)
