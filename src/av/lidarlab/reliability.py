"""Bonus C: a cheap reliability flag for one LiDAR frame (instructor reference; not a core TODO).

``reliability_flag(frame_stats)`` maps three cheap signals to NORMAL / DEGRADED / UNRELIABLE:

* ``point_retention``      n_points / nominal n_points of a clean frame (drops under dropout / blocked sectors);
* ``ground_inlier_ratio``  RANSAC ground inliers / candidates (drops when the ground is noisy or missing);
* ``fusion_match_rate``    camera boxes confirmed by a LiDAR detection / camera boxes (drops under miscalibration or
                           missed LiDAR objects); may be None when the camera has no boxes (signal is skipped).

A signal below its ``unreliable`` threshold gives UNRELIABLE, otherwise below its ``degraded`` threshold gives
DEGRADED. The thresholds are tuned on the dev seeds in run_all.py, never on the held-out seeds. The flag
is a heuristic monitor, not a safety certificate.
"""
from __future__ import annotations

NORMAL, DEGRADED, UNRELIABLE = "NORMAL", "DEGRADED", "UNRELIABLE"
SIGNALS = ("point_retention", "ground_inlier_ratio", "fusion_match_rate")
DEFAULT_THRESHOLDS = {"point_retention": {"degraded": 0.8, "unreliable": 0.5},
                      "ground_inlier_ratio": {"degraded": 0.6, "unreliable": 0.4},
                      "fusion_match_rate": {"degraded": 0.8, "unreliable": 0.5}}

__all__ = ["reliability_flag", "NORMAL", "DEGRADED", "UNRELIABLE", "SIGNALS", "DEFAULT_THRESHOLDS"]


def reliability_flag(frame_stats, thresholds=None):
    """Bonus C. Return "NORMAL", "DEGRADED" or "UNRELIABLE" for ``frame_stats`` (dict with the keys in SIGNALS).

    Skip a signal that is missing or None. Any signal below its ``unreliable`` threshold -> UNRELIABLE;
    else any below its ``degraded`` threshold -> DEGRADED; else NORMAL.
    """
    cfg = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    degraded = False

    for key in SIGNALS:
        if not frame_stats or key not in frame_stats:
            continue
        val = frame_stats[key]
        if val is None:
            continue

        sig_cfg = cfg.get(key)
        if not sig_cfg:
            continue

        unreliable_thr = sig_cfg.get("unreliable")
        degraded_thr = sig_cfg.get("degraded")

        if unreliable_thr is not None and val < unreliable_thr:
            return UNRELIABLE
        if degraded_thr is not None and val < degraded_thr:
            degraded = True

    return DEGRADED if degraded else NORMAL
