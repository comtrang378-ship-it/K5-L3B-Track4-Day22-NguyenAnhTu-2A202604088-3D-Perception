"""Vendored from AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT licence), python/avsim/realdata/project.py;
TODO 7 added for the Day 22 lab.

Pinhole camera with OpenCV radial-tangential distortion (mirrors ``src/data/project.js``).

Points are given in the vehicle frame (x forward, y left, z up).
``p_cam = inv(cam_to_sensor) @ T_sensor_from_vehicle @ p_vehicle``; ``x = X/Z, y = Y/Z``;
``r2 = x^2 + y^2``; ``radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3``;
``xd = x radial + 2 p1 x y + p2 (r2 + 2 x^2)``; ``yd = y radial + p1 (r2 + 2 y^2) + 2 p2 x y``;
``u = fx xd + skew yd + cx``; ``v = fy yd + cy``. Points beyond the radius where the
radial mapping stops increasing (``r_max``) are rejected, as are points with depth < ``near``.
"""
from __future__ import annotations

import numpy as np

from .once import sensor_from_vehicle

__all__ = ["default_camera", "make_camera", "project_points", "project_point", "monotonic_radius", "box_corners", "project_box"]


def monotonic_radius(dist) -> float:
    """Largest normalised radius where ``r (1 + k1 r^2 + k2 r^4 + k3 r^6)`` is still increasing (cap 4)."""
    k1, k2, _, _, k3 = [float(v) for v in dist]
    prev = 1.0
    r = 0.01
    while r <= 4:  # same float accumulation as the JavaScript loop
        r2 = r * r
        d = 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2 + 7 * k3 * r2 * r2 * r2
        if d <= 0.05 and prev > 0.05:
            return r - 0.01
        prev = d
        r += 0.01
    return 4.0


def _inv_rigid(T):
    R = T[:3, :3]
    t = T[:3, 3]
    o = np.eye(4)
    o[:3, :3] = R.T
    o[:3, 3] = -R.T @ t
    return o


def make_camera(calib_cam, axes, near: float = 0.1, extrinsic_delta=None):
    """Build a camera dict from a parsed calibration entry and the axes."""
    T = _inv_rigid(np.asarray(calib_cam["cam_to_sensor"], float)) @ sensor_from_vehicle(axes)
    if extrinsic_delta is not None:
        T = np.asarray(extrinsic_delta, float) @ T
    return {"name": calib_cam["name"], "K": np.asarray(calib_cam["K"], float), "dist": np.asarray(calib_cam["dist"], float),
            "width": calib_cam["size"][0], "height": calib_cam["size"][1], "cam_from_vehicle": T,
            "vehicle_from_cam": _inv_rigid(T), "r_max": monotonic_radius(calib_cam["dist"]), "near": near}


def default_camera(name: str = "cam01", extrinsic_delta=None):
    """Camera of the synthetic rig (ONCE axes). ``extrinsic_delta`` is a 4x4 calibration error (see faults.extrinsic_delta)."""
    from .once import parse_calib, resolve_axes  # noqa: PLC0415
    from .synthetic import synthetic_calib  # noqa: PLC0415
    calib = parse_calib(synthetic_calib())
    return make_camera(calib["cameras"][name], resolve_axes("once"), extrinsic_delta=extrinsic_delta)


def project_points(cam, xyz, clip: bool = True):
    """TODO 7. Project (n, 3) vehicle-frame points into the image of ``cam`` (from make_camera).

1. camera coordinates: ``[X, Y, Z, 1] = cam["cam_from_vehicle"] @ [x, y, z, 1]``
       (this 4x4 already contains ``inv(cam_to_velo) @ T_sensor_from_vehicle``);
2. valid = ``Z >= cam["near"]``; normalised ``a = X/Z, b = Y/Z`` (guard Z for invalid
       points), ``r2 = a^2 + b^2``; also invalid when ``r2 > cam["r_max"]**2`` (beyond that
       radius the distortion polynomial folds back and gives wrong pixels);
3. ``k1, k2, p1, p2, k3 = cam["dist"]`` (OpenCV order);
       ``radial = 1 + k1 r2 + k2 r2^2 + k3 r2^3``;
       ``xd = a radial + 2 p1 a b + p2 (r2 + 2 a^2)``; ``yd = b radial + p1 (r2 + 2 b^2) + 2 p2 a b``;
4. ``u = K[0,0] xd + K[0,1] yd + K[0,2]``, ``v = K[1,1] yd + K[1,2]``;
5. if ``clip``: also invalid when outside ``0 <= u < width``, ``0 <= v < height``.

    Returns:
        ``(uv (n, 2) float with NaN where invalid, Z (n,) depth for every point, valid bool (n,))``.
    """
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    n = pts.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=float), np.empty((0,), dtype=float), np.empty((0,), dtype=bool)

    T = cam["cam_from_vehicle"]
    cam_pts = pts @ T[:3, :3].T + T[:3, 3]
    X, Y, Z = cam_pts[:, 0], cam_pts[:, 1], cam_pts[:, 2]

    near = float(cam["near"])
    r_max = float(cam["r_max"])
    valid = Z >= near

    safe_Z = np.where(valid, Z, 1.0)
    a = X / safe_Z
    b = Y / safe_Z
    r2 = a * a + b * b

    valid &= r2 <= r_max * r_max

    k1, k2, p1, p2, k3 = [float(v) for v in cam["dist"]]
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = a * radial + 2.0 * p1 * a * b + p2 * (r2 + 2.0 * a * a)
    yd = b * radial + p1 * (r2 + 2.0 * b * b) + 2.0 * p2 * a * b

    K = cam["K"]
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]

    if clip:
        w = float(cam["width"])
        h = float(cam["height"])
        valid &= (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)

    uv = np.column_stack([u, v])
    uv[~valid] = np.nan
    return uv, Z, valid


def project_point(cam, p, clip: bool = True):
    """Project one point; returns ``(u, v, depth)`` or None."""
    uv, Z, ok = project_points(cam, np.asarray(p, float)[None, :], clip=clip)
    return None if not ok[0] else (float(uv[0, 0]), float(uv[0, 1]), float(Z[0]))


def box_corners(b) -> np.ndarray:
    """8 corners (bottom FL, FR, RR, RL, then top) of a vehicle-frame box dict."""
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    hl, hw, hh = b["len"] / 2, b["wid"] / 2, b["hgt"] / 2
    loc = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
    return np.array([[b["x"] + c * lx - s * ly, b["y"] + s * lx + c * ly, b["z"] + dz] for dz in (-hh, hh) for lx, ly in loc])


BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def project_box(cam, b, steps: int = 24):
    """Project the 12 box edges as polylines (each an (m, 2) array), subdividing for distortion."""
    k = box_corners(b)
    T = cam["cam_from_vehicle"]
    out = []
    for i, j in BOX_EDGES:
        A = T[:3, :3] @ k[i] + T[:3, 3]
        B = T[:3, :3] @ k[j] + T[:3, 3]
        n = cam["near"]
        if A[2] < n and B[2] < n:
            continue
        if A[2] < n or B[2] < n:
            t = (n - A[2]) / (B[2] - A[2])
            C = A + t * (B - A)
            C[2] = n
            if A[2] < n:
                A = C
            else:
                B = C
        ts = np.linspace(0, 1, steps + 1)
        P = A[None, :] + ts[:, None] * (B - A)[None, :]
        # Project directly in camera coordinates.
        a, bb = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
        r2 = a * a + bb * bb
        k1, k2, p1, p2, k3 = cam["dist"]
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = a * radial + 2 * p1 * a * bb + p2 * (r2 + 2 * a * a)
        yd = bb * radial + p1 * (r2 + 2 * bb * bb) + 2 * p2 * a * bb
        K = cam["K"]
        uv = np.stack([K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)
        good = r2 <= cam["r_max"] ** 2
        cur = []
        for g, q in zip(good, uv):
            if g:
                cur.append(q)
            elif cur:
                if len(cur) > 1:
                    out.append(np.array(cur))
                cur = []
        if len(cur) > 1:
            out.append(np.array(cur))
    return out
