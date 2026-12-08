"""Vendored from AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT licence), python/avsim/realdata/perception.py.

Clustering, L-shape boxes, BEV IoU and the detection pipeline. Day 22 lab changes:
TODO 3 (``dbscan``), TODO 4 (``fit_lshape``), TODO 5 (``iou_bev``), TODO 6
(``evaluate_detections``); added ``fit_aabb``, the ``box``/``ground_method`` options
and an optional Patchwork++ ground step in ``run_pipeline``."""
from __future__ import annotations

import math
import time

import numpy as np

from .ground import plane_z, ransac_ground
from .hungarian import hungarian
from .nn import Grid2D

__all__ = ["cluster_grid", "dbscan", "fit_lshape", "fit_aabb", "bev_corners", "iou_bev", "points_in_box", "run_pipeline",
           "evaluate_detections", "visible_labels", "PIPELINE_DEFAULTS"]

PIPELINE_DEFAULTS = {
    "max_range": 50.0, "ego_len": 5.0, "ego_wid": 2.4,
    "ground": {"iters": 300, "dist": 0.15, "seed": 1, "max_range": 30},  # av-sim uses 100; see README (RANSAC iterations)
    "h_min": 0.25, "h_max": 3.5,
    "cluster": "grid", "grid": {"cell": 0.3, "reach": 1, "min_pts": 8}, "dbscan": {"eps": 0.5, "min_pts": 4, "min_cluster": 8},
    "lshape": {"criterion": "closeness"}, "box_fit": "lshape", "ground_method": "ransac",
    "box": {"min_len": 0.3, "max_len": 12.0, "max_wid": 3.2, "min_hgt": 0.8, "max_hgt": 3.8, "max_area": 36.0},
}


def _finalize(label, min_pts):
    """Renumber clusters by first appearance and drop small ones (in place)."""
    lab = label
    valid = lab >= 0
    if not valid.any():
        return {"label": lab, "members": [], "n": 0}
    ids, first, counts = np.unique(lab[valid], return_index=True, return_counts=True)
    pos = np.nonzero(valid)[0]
    order = np.argsort(pos[first], kind="stable")
    remap = {}
    k = 0
    for oi in order:
        if counts[oi] >= min_pts:
            remap[int(ids[oi])] = k
            k += 1
    lut = np.full(int(ids.max()) + 1, -1, np.int64)
    for a, b in remap.items():
        lut[a] = b
    new = np.where(valid, lut[np.where(valid, lab, 0)], -1)
    members = [np.nonzero(new == c)[0].astype(np.int32) for c in range(k)]
    return {"label": new.astype(np.int32), "members": members, "n": k}


def cluster_grid(xyz, mask, cell=0.3, reach=1, min_pts=5):
    """Connected components of occupied BEV cells (8-neighbourhood dilated by ``reach``)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    n = len(p)
    m = np.asarray(mask, bool)
    inv = 1.0 / cell
    ix = np.floor(p[:, 0] * inv).astype(np.int64)
    iy = np.floor(p[:, 1] * inv).astype(np.int64)
    key = (ix + 32768) * 65536 + (iy + 32768)
    sel = np.nonzero(m)[0]
    label = np.full(n, -1, np.int64)
    if not len(sel):
        return _finalize(label, min_pts)
    ukeys, inv_idx = np.unique(key[sel], return_inverse=True)
    ncell = len(ukeys)
    cx = ukeys // 65536 - 32768
    cy = ukeys % 65536 - 32768
    parent = np.arange(ncell)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if not dx and not dy:
                continue
            nk = (cx + dx + 32768) * 65536 + (cy + dy + 32768)
            pos = np.minimum(np.searchsorted(ukeys, nk), ncell - 1)
            hit = np.nonzero(ukeys[pos] == nk)[0]
            for c, o in zip(hit, pos[hit]):
                ra, rb = find(c), find(o)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
    roots = np.array([find(c) for c in range(ncell)])
    label[sel] = roots[inv_idx]
    return _finalize(label, min_pts)


def dbscan(xyz, mask, eps=0.5, min_pts=4, min_cluster=5):
    """TODO 3. DBSCAN in bird's-eye view (x, y only) over the points where ``mask`` is True.

    A point is a *core* point if it has at least ``min_pts`` neighbours within ``eps``
    (the point itself counts). Visit masked points in index order; each unvisited core
    point starts a new cluster that grows (breadth-first) through the neighbours of core
    points; non-core neighbours become border points of that cluster; the rest is noise
    (-1). Build ``label`` (one int per INPUT point, -1 for unmasked/noise) and finish with
    ``return _finalize(label, min_cluster)``, which renumbers clusters and drops those with
    fewer than ``min_cluster`` points. Neighbour search: ``Grid2D(xs, ys, cell=eps)`` and
    ``radius_padded(eps)`` (see nn.py), or ``scipy.spatial.cKDTree.query_ball_point``.
    """

    p = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n = len(p)

    m = np.asarray(mask, dtype=bool)
    selected = np.flatnonzero(m)

    label = np.full(n, -1, dtype=np.int64)

    if len(selected) == 0:
        return _finalize(label, min_cluster)

    # Lấy tọa độ XY của các điểm được chọn
    xy = p[selected, :2].astype(np.float64)

    eps2 = float(eps) ** 2

    # Spatial Hashing: chia mặt phẳng thành các ô vuông
    cell_coords = np.floor(xy / eps).astype(np.int64)

    grid = {}

    for i, cell in enumerate(cell_coords):
        key = (int(cell[0]), int(cell[1]))
        grid.setdefault(key, []).append(i)

    # Tìm các điểm nằm trong bán kính eps
    def get_neighbors(i):
        cx, cy = cell_coords[i]
        candidates = []

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                key = (int(cx + dx), int(cy + dy))
                candidates.extend(grid.get(key, []))

        if not candidates:
            return []

        candidates = np.asarray(candidates, dtype=np.int64)

        diff = xy[candidates] - xy[i]
        dist2 = np.sum(diff * diff, axis=1)

        return candidates[dist2 <= eps2].tolist()

    visited = np.zeros(len(selected), dtype=bool)

    cluster_id = 0

    # Duyệt các điểm theo thứ tự ban đầu
    for i in range(len(selected)):

        if visited[i]:
            continue

        visited[i] = True

        neighbors = get_neighbors(i)

        # Không đủ min_pts: đây là noise tạm thời
        if len(neighbors) < min_pts:
            continue

        # Bắt đầu cluster mới
        label[selected[i]] = cluster_id

        queue = list(neighbors)
        queued = set(queue)

        head = 0

        while head < len(queue):

            j = queue[head]
            head += 1

            # Gán điểm vào cluster nếu chưa được gán
            if label[selected[j]] == -1:
                label[selected[j]] = cluster_id

            # Chỉ mở rộng từ điểm chưa được xét
            if visited[j]:
                continue

            visited[j] = True

            j_neighbors = get_neighbors(j)

            # Chỉ core point mới mở rộng cluster
            if len(j_neighbors) >= min_pts:

                for k in j_neighbors:

                    if k not in queued:
                        queue.append(k)
                        queued.add(k)

        cluster_id += 1

    return _finalize(label, min_cluster)




def fit_lshape(xs, ys, step=math.pi / 180, criterion="closeness", d0=0.01):
    """TODO 4. Search-based L-shape rectangle fit (Zhang et al. 2017, closeness criterion).

    For each heading ``theta = k * step`` in [0, pi/2) (``n = round((pi/2) / step)`` values):
    project the points on ``e1 = (cos, sin)`` and ``e2 = (-sin, cos)`` -> c1, c2;
    closeness: ``d1 = min(max(c1) - c1, c1 - min(c1))``, same for d2,
    ``score = sum(1 / max(min(d1, d2), d0))``. Take the FIRST theta with the highest score;
    the rectangle spans [min, max] of c1 and c2 at that theta. Centre = the middle of both
    ranges rotated back to x, y. ``len`` is the longer side; if the e2 extent is longer,
    swap and add pi/2 to yaw; finally keep yaw in (-pi/2, pi/2] (subtract pi if larger).
    ``criterion="area"`` (smallest area) is a bonus; the tests only use "closeness".

    Returns:
        ``{x, y, len, wid, yaw, score}`` (floats).
    """
    xs = np.asarray(xs, dtype=np.float64).reshape(-1)
    ys = np.asarray(ys, dtype=np.float64).reshape(-1)

    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")

    if len(xs) < 2:
        raise ValueError("At least two points are required")

    if step <= 0:
        raise ValueError("step must be positive")

    points = np.column_stack((xs, ys))

    n = round((math.pi / 2) / step)

    best_score = -np.inf
    best_result = None

    for k in range(n):
        theta = k * step

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # Project points onto the two perpendicular axes
        c1 = xs * cos_t + ys * sin_t
        c2 = -xs * sin_t + ys * cos_t

        min1, max1 = np.min(c1), np.max(c1)
        min2, max2 = np.min(c2), np.max(c2)

        extent1 = max1 - min1
        extent2 = max2 - min2

        if criterion == "closeness":
            d1 = np.minimum(max1 - c1, c1 - min1)
            d2 = np.minimum(max2 - c2, c2 - min2)

            score = float(
                np.sum(1.0 / np.maximum(np.minimum(d1, d2), d0))
            )

            # Keep the first theta when scores are tied
            if score > best_score:
                best_score = score
                best_result = (
                    theta, min1, max1, min2, max2, score
                )

        elif criterion == "area":
            score = float(extent1 * extent2)

            if best_result is None or score < best_score:
                best_score = score
                best_result = (
                    theta, min1, max1, min2, max2, score
                )

        else:
            raise ValueError(
                "criterion must be 'closeness' or 'area'"
            )

    theta, min1, max1, min2, max2, score = best_result

    # Rectangle center in projected coordinates
    center1 = (min1 + max1) / 2.0
    center2 = (min2 + max2) / 2.0

    # Rotate center back to original x-y coordinates
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    center_x = center1 * cos_t - center2 * sin_t
    center_y = center1 * sin_t + center2 * cos_t

    # Rectangle dimensions
    extent1 = max1 - min1
    extent2 = max2 - min2

    if extent2 > extent1:
        length = extent2
        width = extent1
        yaw = theta + math.pi / 2
    else:
        length = extent1
        width = extent2
        yaw = theta

    # Normalize yaw to (-pi/2, pi/2]
    if yaw > math.pi / 2:
        yaw -= math.pi

    return {
        "x": float(center_x),
        "y": float(center_y),
        "len": float(length),
        "wid": float(width),
        "yaw": float(yaw),
        "score": float(score),
    }


def fit_aabb(xs, ys):
    """Provided baseline: axis-aligned box (yaw 0) around the points, for the L-shape comparison."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    ex, ey = float(xs.max() - xs.min()), float(ys.max() - ys.min())
    x, y = float(xs.min() + xs.max()) / 2, float(ys.min() + ys.max()) / 2
    if ey > ex:
        return {"x": x, "y": y, "len": ey, "wid": ex, "yaw": math.pi / 2, "score": 0.0}
    return {"x": x, "y": y, "len": ex, "wid": ey, "yaw": 0.0, "score": 0.0}


def _js_round(x):
    return math.floor(x + 0.5)


def bev_corners(b):
    """Counter-clockwise BEV corners of a box dict."""
    c, s, hl, hw = math.cos(b["yaw"]), math.sin(b["yaw"]), b["len"] / 2, b["wid"] / 2
    return [(b["x"] + c * u - s * v, b["y"] + s * u + c * v) for u, v in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _clip(subject, clip):
    """TODO 5a. Sutherland-Hodgman: clip polygon ``subject`` by the CONVEX polygon ``clip``.

    Both are lists of (x, y) in counter-clockwise order. For each clip edge a -> b keep the
    part of the current polygon on the LEFT of the edge (cross product >= 0), adding the
    intersection point whenever a polygon edge crosses the clip edge. Returns the list of
    vertices of the intersection (may be empty).
    """

    output = [np.asarray(p, dtype=np.float64) for p in subject]
    clip = [np.asarray(p, dtype=np.float64) for p in clip]

    if len(output) == 0 or len(clip) < 3:
        return []

    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        edge = b - a

        input_list = output
        output = []

        if len(input_list) == 0:
            break

        def cross(p):
            return edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])

        previous = input_list[-1]
        d_previous = cross(previous)

        for current in input_list:
            d_current = cross(current)

            previous_inside = d_previous >= -1e-10
            current_inside = d_current >= -1e-10

            if previous_inside and current_inside:
                output.append(current)

            elif previous_inside and not current_inside:
                denominator = d_previous - d_current

                if abs(denominator) > 1e-12:
                    t = d_previous / denominator
                    intersection = previous + t * (current - previous)
                    output.append(intersection)

            elif not previous_inside and current_inside:
                denominator = d_previous - d_current

                if abs(denominator) > 1e-12:
                    t = d_previous / denominator
                    intersection = previous + t * (current - previous)
                    output.append(intersection)

                output.append(current)

            previous = current
            d_previous = d_current

    return [(float(p[0]), float(p[1])) for p in output]


def iou_bev(a, b) -> float:
    """TODO 5b. BEV IoU of two rotated rectangles (dicts with x, y, len, wid, yaw).

    intersection polygon = ``_clip(bev_corners(a), bev_corners(b))``; its area by the
    shoelace formula (0 if fewer than 3 vertices); ``IoU = inter / (area_a + area_b - inter)``.
    Optional speed-up: return 0 early when the centres are far apart.
    """

    poly_a = bev_corners(a)
    poly_b = bev_corners(b)

    intersection = _clip(poly_a, poly_b)

    def polygon_area(points):
        if len(points) < 3:
            return 0.0

        points = np.asarray(points, dtype=np.float64)

        x = points[:, 0]
        y = points[:, 1]

        area = 0.5 * abs(
            np.sum(
                x * np.roll(y, -1)
                - y * np.roll(x, -1)
            )
        )

        return float(area)

    inter_area = polygon_area(intersection)

    area_a = float(a["len"]) * float(a["wid"])
    area_b = float(b["len"]) * float(b["wid"])

    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0

    return float(inter_area / union_area)


def points_in_box(xyz, b, margin=0.0):
    """Boolean mask of points inside a 3D box (z = centre)."""
    p = np.asarray(xyz, np.float32).reshape(-1, 3).astype(np.float64)
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    dx, dy, dz = p[:, 0] - b["x"], p[:, 1] - b["y"], p[:, 2] - b["z"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= b["len"] / 2 + margin) & (np.abs(v) <= b["wid"] / 2 + margin) & (np.abs(dz) <= b["hgt"] / 2 + margin)


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = dict(base[k], **v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def patchwork_ground(xyz):
    """Optional ground step with Patchwork++ (``pip install pypatchworkpp``, BSD-2).

    Returns the same keys as :func:`ransac_ground` (the plane is a least-squares fit to the
    Patchwork++ ground points, used for box z and ``height``) plus ``nonground`` (bool mask).
    Raises ImportError with an install hint when the package is missing.
    """
    try:
        import pypatchworkpp  # noqa: PLC0415 - optional dependency
    except ImportError as exc:
        raise ImportError("Patchwork++ is optional: pip install pypatchworkpp (then rerun with --ground patchwork)") from exc
    p = np.asarray(xyz, np.float32).reshape(-1, 3)
    pp = pypatchworkpp.patchworkpp(pypatchworkpp.Parameters())
    pts = np.zeros((len(p), 4), np.float32)
    pts[:, :3] = p
    pp.estimateGround(pts)
    gi = np.asarray(pp.getGroundIndices(), np.int64)
    nonground = np.ones(len(p), bool)
    nonground[gi] = False
    q = p[gi].astype(np.float64)
    if len(q) >= 3:
        A = np.column_stack([q[:, 0], q[:, 1], np.ones(len(q))])
        (a1, b1, c1), *_ = np.linalg.lstsq(A, q[:, 2], rcond=None)
    else:
        a1 = b1 = 0.0
        c1 = float(np.percentile(p[:, 2], 5)) if len(p) else 0.0
    L = math.sqrt(a1 * a1 + b1 * b1 + 1)
    normal, d = [-a1 / L, -b1 / L, 1 / L], -c1 / L
    pd = p.astype(np.float64)
    height = (normal[0] * pd[:, 0] + normal[1] * pd[:, 1] + normal[2] * pd[:, 2] + d).astype(np.float32)
    return {"normal": normal, "d": d, "inliers": int(len(gi)), "candidates": int(len(p)), "height": height, "nonground": nonground}


def run_pipeline(xyz, **opts):
    """crop -> ground -> height filter -> clustering -> box fit -> size filter.

    Options (see ``PIPELINE_DEFAULTS``): ``cluster`` "grid"|"dbscan", ``box_fit`` "lshape"|"aabb",
    ``ground_method`` "ransac"|"patchwork", ``ground_result`` (a precomputed ground dict, to
    reuse one ground fit across a sweep). Returns detections, stages (name, count, ms) and masks."""
    o = _merge(PIPELINE_DEFAULTS, opts)
    p32 = np.asarray(xyz, np.float32).reshape(-1, 3)
    p = p32.astype(np.float64)
    n = len(p)
    stages = []
    t = [time.perf_counter()]
    t_start = t[0]

    def lap(name, count):
        t1 = time.perf_counter()
        stages.append({"name": name, "count": int(count), "ms": (t1 - t[0]) * 1000})
        t[0] = t1

    lap("input", n)
    kept = (p[:, 0] ** 2 + p[:, 1] ** 2 <= o["max_range"] ** 2) & ~((np.abs(p[:, 0]) < o["ego_len"] / 2) & (np.abs(p[:, 1]) < o["ego_wid"] / 2))
    lap("crop", kept.sum())
    if o.get("ground_result") is not None:
        g = o["ground_result"]
    elif o["ground_method"] == "patchwork":
        g = patchwork_ground(p32)
    else:
        g = ransac_ground(p32, **o["ground"])
    h = g["height"]
    ground = kept & (h < o["h_min"])
    obj = kept & (h >= o["h_min"]) & (h <= o["h_max"])
    if "nonground" in g:  # Patchwork++ decides ground per point; the plane only gives box z
        obj = kept & g["nonground"] & (h <= o["h_max"])
        ground = kept & ~g["nonground"]
    lap("ground", obj.sum())
    cl = dbscan(p32, obj, **o["dbscan"]) if o["cluster"] == "dbscan" else cluster_grid(p32, obj, **o["grid"])
    lap("cluster", cl["n"])
    raw = []
    for k, idx in enumerate(cl["members"]):
        r = fit_aabb(p[idx, 0], p[idx, 1]) if o["box_fit"] == "aabb" else fit_lshape(p[idx, 0], p[idx, 1], **o["lshape"])
        zg = plane_z(g, r["x"], r["y"])
        hgt = max(0.1, float(p32[idx, 2].max()) - zg)
        raw.append({"x": r["x"], "y": r["y"], "z": zg + hgt / 2, "len": max(r["len"], 0.1), "wid": max(r["wid"], 0.1), "hgt": hgt,
                    "yaw": r["yaw"], "points": int(len(idx)), "cluster": k})
    lap("boxes", len(raw))
    bo = o["box"]
    dets = [d for d in raw if bo["min_len"] <= d["len"] <= bo["max_len"] and d["wid"] <= bo["max_wid"]
            and bo["min_hgt"] <= d["hgt"] <= bo["max_hgt"] and d["len"] * d["wid"] <= bo["max_area"]]
    lap("filter", len(dets))
    return {"detections": dets, "raw_boxes": raw, "ground": {"normal": g["normal"], "d": g["d"]}, "stages": stages,
            "masks": {"kept": kept, "ground": ground, "object": obj}, "label": cl["label"], "height": h,
            "total_ms": (time.perf_counter() - t_start) * 1000}


def evaluate_detections(dets, gts, max_dist=2.0, min_iou=0.0, max_range=math.inf):
    """TODO 6. Match detections to ground truth and score them.

    1. keep detections D and labels G whose centre is within ``max_range`` of the origin;
    2. cost[i][j] = BEV centre distance hypot(dx, dy); use ``math.inf`` (forbidden) when the
       distance is > ``max_dist`` or (if ``min_iou > 0``) ``iou_bev < min_iou``;
    3. ``hungarian(cost)["pairs"]`` gives the optimal one-to-one matches (inf pairs dropped);
    4. tp = list of ``{"det": det index, "gt": gt index, "iou": iou_bev, "dist": distance}``
       (indices into the ORIGINAL lists); fp = unmatched detection indices in D;
       fn = unmatched label indices in G;
    5. precision = TP / (TP + FP), recall = TP / (TP + FN), mean_iou = mean IoU over TP
       (each 0.0 when its denominator is 0).

    Returns:
        ``{"tp", "fp", "fn", "precision", "recall", "mean_iou"}``.
    """
    # Filter detections and ground truths by distance from origin
    D = [
        (i, det)
        for i, det in enumerate(dets)
        if math.hypot(float(det["x"]), float(det["y"])) <= max_range
    ]

    G = [
        (j, gt)
        for j, gt in enumerate(gts)
        if math.hypot(float(gt["x"]), float(gt["y"])) <= max_range
    ]

    n_det = len(D)
    n_gt = len(G)

    # Build cost matrix
    cost = np.full((n_det, n_gt), math.inf, dtype=np.float64)
    iou_matrix = np.zeros((n_det, n_gt), dtype=np.float64)
    dist_matrix = np.zeros((n_det, n_gt), dtype=np.float64)

    for i, (_, det) in enumerate(D):
        for j, (_, gt) in enumerate(G):
            dx = float(det["x"]) - float(gt["x"])
            dy = float(det["y"]) - float(gt["y"])

            dist = math.hypot(dx, dy)
            iou = iou_bev(det, gt)

            dist_matrix[i, j] = dist
            iou_matrix[i, j] = iou

            if dist <= max_dist and (
                min_iou <= 0 or iou >= min_iou
            ):
                cost[i, j] = dist

    # Hungarian one-to-one matching
    pairs = hungarian(cost)["pairs"]

    tp = []
    matched_det = set()
    matched_gt = set()

    for i, j in pairs:
        # Ignore forbidden matches
        if not math.isfinite(cost[i, j]):
            continue

        det_index = D[i][0]
        gt_index = G[j][0]

        matched_det.add(i)
        matched_gt.add(j)

        tp.append({
            "det": det_index,
            "gt": gt_index,
            "iou": float(iou_matrix[i, j]),
            "dist": float(dist_matrix[i, j]),
        })

    # Unmatched detections and ground truths
    fp = [
        original_index
        for i, (original_index, _) in enumerate(D)
        if i not in matched_det
    ]

    fn = [
        original_index
        for j, (original_index, _) in enumerate(G)
        if j not in matched_gt
    ]

    # Calculate metrics
    tp_count = len(tp)
    fp_count = len(fp)
    fn_count = len(fn)

    precision = (
        tp_count / (tp_count + fp_count)
        if tp_count + fp_count > 0
        else 0.0
    )

    recall = (
        tp_count / (tp_count + fn_count)
        if tp_count + fn_count > 0
        else 0.0
    )

    mean_iou = (
        sum(item["iou"] for item in tp) / tp_count
        if tp_count > 0
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "mean_iou": float(mean_iou),
    }


def visible_labels(xyz, labels, min_points=5):
    """Labels with at least ``min_points`` LiDAR points inside; returns ``(visible, counts)``."""
    counts = [int(points_in_box(xyz, b).sum()) for b in labels]
    return [b for b, c in zip(labels, counts) if c >= min_points], counts
