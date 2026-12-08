"""Vendored from AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT licence), python/avsim/realdata/once.py;
TODO 1 added for the Day 22 lab.

Readers for ONCE-style sequences and the axis conventions (mirrors ``src/data/once.js``).

Frames:

* sensor frame, preset ``"once"``: origin at the LiDAR, +x left, +y rear, +z up
  (vehicle front is -y); label yaw from +x counter-clockwise in [0, 2*pi);
* sensor frame, preset ``"kitti"``: +x forward, +y left, +z up;
* **vehicle frame** (used everywhere else): origin at the LiDAR, +x forward,
  +y left, +z up, yaw counter-clockwise from +x in (-pi, pi].

``p_vehicle = Rz(axes["yaw"]) @ p_sensor`` and ``yaw_vehicle = yaw_sensor + axes["yaw"]``;
``"once"`` has ``yaw = pi/2`` (``x_v = -y_s``, ``y_v = x_s``).
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

__all__ = [
    "CLASSES", "AXIS_PRESETS", "parse_bin", "encode_bin", "parse_calib", "parse_labels", "format_labels",
    "detect_axes", "resolve_axes", "points_to_vehicle", "box_to_vehicle", "box_to_sensor", "stamp_of", "wrap_pi",
    "EGO_FOOTPRINT", "inside_ego", "drop_ego_labels",
]

CLASSES = {1: "Car", 2: "Truck", 3: "Bus", 4: "Cyclist", 5: "Pedestrian"}
AXIS_PRESETS = {"once": {"name": "once", "yaw": math.pi / 2}, "kitti": {"name": "kitti", "yaw": 0.0}}


def wrap_pi(a: float) -> float:
    """Wrap to [-pi, pi) the way the JavaScript helpers do."""
    a = (a + math.pi) % (2 * math.pi)
    if a < 0:
        a += 2 * math.pi
    return a - math.pi


def parse_bin(data, stride: int = 4):
    """Parse a float32 (x, y, z, intensity) sweep.

    Args:
        data: ``bytes`` or a path-like.
        stride: Floats per point.

    Returns:
        ``(xyz float32 (n, 3), intensity float32 (n,))`` in the sensor frame.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        with open(data, "rb") as f:
            data = f.read()
    a = np.frombuffer(data, dtype="<f4")
    n = a.size // stride
    a = a[: n * stride].reshape(n, stride)
    xyz = np.ascontiguousarray(a[:, :3], dtype=np.float32)
    inten = np.ascontiguousarray(a[:, 3], dtype=np.float32) if stride > 3 else np.zeros(n, np.float32)
    return xyz, inten


def encode_bin(xyz, intensity=None) -> bytes:
    """Encode points as float32 (x, y, z, intensity) bytes."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    out = np.zeros((len(xyz), 4), dtype="<f4")
    out[:, :3] = xyz
    if intensity is not None:
        out[:, 3] = np.asarray(intensity, dtype=np.float32)
    return out.tobytes()


def parse_calib(text):
    """Parse ``calib.json`` (text, dict or path).

    Returns:
        ``{"cameras": {name: {"name", "K" (3x3), "cam_to_sensor" (4x4), "dist" (5,), "size" [w, h]}}, "names", "image_size"}``.
    """
    if isinstance(text, dict):
        j = text
    else:
        s = str(text)
        if s.lstrip().startswith("{"):
            j = json.loads(s)
        else:
            with open(s, encoding="utf-8") as f:
                j = json.load(f)
    c = j.get("calib", j)
    meta = j.get("meta_info", {}) or {}
    size = (j.get("note") or {}).get("image_size") or meta.get("image_size") or [1920, 1020]
    cams = {}
    for name in sorted(c):
        e = c[name]
        if not isinstance(e, dict) or "cam_intrinsic" not in e or "cam_to_velo" not in e:
            continue
        d = list(e.get("distortion", []))[:5]
        d += [0.0] * (5 - len(d))
        cams[name] = {"name": name, "K": np.array(e["cam_intrinsic"], float), "cam_to_sensor": np.array(e["cam_to_velo"], float),
                      "dist": np.array(d, float), "size": list(size)}
    return {"cameras": cams, "names": list(cams), "image_size": list(size), "meta": meta}


def parse_labels(text: str):
    """Parse ``x y z l w h yaw class`` lines into a list of box dicts (sensor frame)."""
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            v = [float(x) for x in re.split(r"[\s,]+", line)]
        except ValueError:
            continue
        if len(v) < 7 or not all(math.isfinite(x) for x in v[:7]):
            continue
        out.append({"x": v[0], "y": v[1], "z": v[2], "len": v[3], "wid": v[4], "hgt": v[5], "yaw": v[6],
                    "cls": int(v[7]) if len(v) > 7 and math.isfinite(v[7]) else 1})
    return out


EGO_FOOTPRINT = {"front": 2.4, "rear": 2.3, "half_width": 0.95}
"""Ego car footprint around the LiDAR origin, vehicle frame (x forward, y left), metres (same as the viewer)."""


def inside_ego(b, fp=EGO_FOOTPRINT) -> bool:
    """True when a vehicle-frame box centre lies on the ego car (a label of the ego itself, never another road user)."""
    return -fp["rear"] < b["x"] < fp["front"] and abs(b["y"]) < fp["half_width"]


def drop_ego_labels(boxes, fp=EGO_FOOTPRINT):
    """Vehicle-frame boxes without the ones centred on the ego car (see :func:`inside_ego`)."""
    return [b for b in boxes if not inside_ego(b, fp)]


def format_labels(boxes) -> str:
    """Inverse of :func:`parse_labels` (6 decimals)."""
    lines = [" ".join(f"{b[k]:.6f}" for k in ("x", "y", "z", "len", "wid", "hgt", "yaw")) + f" {int(b['cls'])}" for b in boxes]
    return "\n".join(lines) + ("\n" if lines else "")


def detect_axes(calib, camera: str = "cam01", snap: bool = True):
    """Guess the axis convention from the front camera's optical axis (third column of ``cam_to_velo``)."""
    cams = calib["cameras"]
    cam = cams.get(camera) or (cams[next(iter(cams))] if cams else None)
    if cam is None:
        return dict(AXIS_PRESETS["once"], forward=[0, -1, 0])
    T = cam["cam_to_sensor"]
    f = [float(T[0, 2]), float(T[1, 2]), float(T[2, 2])]
    yaw = -math.atan2(f[1], f[0])
    if snap:
        yaw = _js_round(yaw / (math.pi / 2)) * (math.pi / 2)
    yaw = wrap_pi(yaw)
    name = "custom"
    if abs(wrap_pi(yaw - math.pi / 2)) < 1e-6:
        name = "once"
    elif abs(yaw) < 1e-6:
        name = "kitti"
    return {"name": name, "yaw": yaw, "forward": f}


def _js_round(x: float) -> float:
    return math.floor(x + 0.5)


def resolve_axes(axes="auto", calib=None):
    """``"once"``, ``"kitti"``, ``"auto"`` (needs ``calib``) or ``{"yaw": ...}`` -> axes dict."""
    if isinstance(axes, dict):
        return {"name": axes.get("name", "custom"), "yaw": float(axes.get("yaw", 0.0))}
    if axes in (None, "auto"):
        return detect_axes(calib) if calib else dict(AXIS_PRESETS["once"])
    if axes not in AXIS_PRESETS:
        raise ValueError(f"unknown axes preset: {axes}")
    return dict(AXIS_PRESETS[axes])


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (0.0 if abs(c) < 1e-12 else c), (0.0 if abs(s) < 1e-12 else s)


def _rotate_points(xyz, yaw) -> np.ndarray:
    """Provided helper (used by the data loader): rotate (n, 3) points about z by ``yaw``."""
    c, s = _rot(yaw)
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    out = np.empty((len(p), 3), dtype=np.float32)
    out[:, 0] = c * p[:, 0] - s * p[:, 1]
    out[:, 1] = s * p[:, 0] + c * p[:, 1]
    out[:, 2] = p[:, 2]
    return out


def _rotate_box(b, yaw):
    """Provided helper (used by the data loader): rotate a box dict about z by ``yaw``."""
    c, s = _rot(yaw)
    o = dict(b)
    o["x"], o["y"] = c * b["x"] - s * b["y"], s * b["x"] + c * b["y"]
    o["yaw"] = wrap_pi(b["yaw"] + yaw)
    return o


def points_to_vehicle(xyz, axes) -> np.ndarray:
    """TODO 1a. Rotate sensor-frame points (n, 3) into the vehicle frame.

    ``axes["yaw"]`` is the rotation angle (``once``: pi/2, ``kitti``: 0). With
    ``c, s = cos(yaw), sin(yaw)`` (use :func:`_rot`, which snaps 6e-17 to 0):
    ``x' = c*x - s*y``, ``y' = s*x + c*y``, ``z' = z``. Return float32 (n, 3).
    Example (once): sensor ``(0, -10, 1)`` (10 m in front) -> vehicle ``(10, 0, 1)``.
    """
    yaw = axes["yaw"]
    return _rotate_points(xyz, yaw)


def box_to_vehicle(b, axes):
    """TODO 1b. Sensor-frame box dict -> vehicle-frame box dict.

    Rotate the centre (x, y) like the points, keep z/len/wid/hgt/cls, and set
    ``yaw = wrap_pi(yaw + axes["yaw"])``. Return a NEW dict (do not modify ``b``).
    """
    yaw = axes["yaw"]
    return _rotate_box(b, yaw)


def box_to_sensor(b, axes):
    """Vehicle-frame box dict -> sensor-frame box dict (yaw in [0, 2*pi))."""
    o = _rotate_box(b, -axes["yaw"])
    if o["yaw"] < 0:
        o["yaw"] += 2 * math.pi
    return o


def sensor_from_vehicle(axes) -> np.ndarray:
    """4x4 ``T_sensor_from_vehicle``."""
    c, s = _rot(-axes["yaw"])
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)


def stamp_of(path: str):
    """Millisecond stamp from a file name like ``1616442581800.bin`` (or None)."""
    m = re.search(r"(?:^|[/\\])(\d+)\.[A-Za-z0-9]+$", str(path))
    return int(m.group(1)) if m else None
