"""Late camera/LiDAR fusion for the Day 22 lab (written for the lab; one TODO: ``iou_2d``).

LiDAR detections are projected into the image and kept only if a 2D camera detection overlaps them
(2D IoU >= threshold). Detections that fall outside the camera field of view cannot be checked and are
passed through unchanged. The camera detections are *synthetic*: projected ground-truth boxes with seeded
pixel noise and a seeded miss rate, so the experiment needs no image data and no neural network.

Idea from late-fusion work: VaLID (arXiv 2409.15529) verifies LiDAR detections with a camera detector to
remove false positives; LCF3D (arXiv 2601.09812) also recovers missed objects with a camera-frustum step
(not implemented here). Caveat: a camera check is only as trustworthy as the camera; frustum-style
attacks on camera-LiDAR fusion are documented (USENIX Security 2022), so fusion is a filter, not a proof.
"""
from __future__ import annotations

import numpy as np

from .project import box_corners, project_points

__all__ = ["iou_2d", "box_2d", "camera_detections", "fuse", "DEFAULT_IOU_THR", "PIXEL_SIGMA", "MISS_RATE"]

DEFAULT_IOU_THR = 0.3
PIXEL_SIGMA = 4.0   # pixel noise of each camera box edge
MISS_RATE = 0.10    # fraction of visible objects the "camera detector" misses


def iou_2d(a, b) -> float:
    """TODO 8. Intersection-over-union of two axis-aligned image boxes ``(x1, y1, x2, y2)``.

1. intersection width ``iw = min(a.x2, b.x2) - max(a.x1, b.x1)`` and height ``ih`` likewise;
       if ``iw <= 0`` or ``ih <= 0`` the boxes do not overlap -> ``0.0``;
2. ``inter = iw * ih``; ``union = area(a) + area(b) - inter`` with ``area = max(0, x2-x1) * max(0, y2-y1)``;
3. return ``inter / union``, or ``0.0`` when ``union <= 0`` (degenerate boxes).
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0

    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0

    return float(inter / union)


def box_2d(cam, b):
    """2D image box ``(x1, y1, x2, y2)`` of a vehicle-frame 3D box, clipped to the image; None if not in view.

    All 8 corners must be in front of the camera and inside the distortion-valid radius (corners may fall
    outside the image; the box is clipped), and the clipped box must have positive area.
    """
    uv, _, ok = project_points(cam, box_corners(b), clip=False)
    if not ok.all():
        return None
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    x1, x2 = max(0.0, x1), min(float(cam["width"]), x2)
    y1, y2 = max(0.0, y1), min(float(cam["height"]), y2)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return (float(x1), float(y1), float(x2), float(y2))


def camera_detections(cam, labels, seed, pixel_sigma=PIXEL_SIGMA, miss_rate=MISS_RATE):
    """Synthetic 2D camera detections from ground-truth ``labels`` (list of box dicts), deterministic in ``seed``.

    Each label in view becomes its projected box with N(0, pixel_sigma) noise on every edge; with probability
    ``miss_rate`` it is dropped. Random numbers are drawn for every label so the stream does not depend on
    which labels are in view. No hallucinated boxes are generated (an optimistic camera).
    """
    rng = np.random.default_rng(seed)
    out = []
    for b in labels:
        noise = rng.normal(0.0, pixel_sigma, 4)
        missed = rng.random() < miss_rate
        box = box_2d(cam, b)
        if box is None or missed:
            continue
        x1, y1, x2, y2 = (np.array(box) + noise).tolist()
        if x2 - x1 > 1 and y2 - y1 > 1:
            out.append((x1, y1, x2, y2))
    return out


def fuse(cam, detections, cam_dets, iou_thr=DEFAULT_IOU_THR, keep_outside_fov=True):
    """Keep LiDAR detections confirmed by a camera box (greedy one-to-one matching by descending 2D IoU).

    Returns ``(kept, stats)``; ``stats`` has ``n_in_fov`` (LiDAR detections that project into the image),
    ``n_matched`` and ``cam_match_rate`` = matched camera boxes / camera boxes (None when there are none).
    Detections outside the field of view are kept when ``keep_outside_fov`` (the camera cannot judge them).
    """
    boxes = [box_2d(cam, d) for d in detections]
    pairs = []
    for i, bx in enumerate(boxes):
        if bx is None:
            continue
        for j, cb in enumerate(cam_dets):
            v = iou_2d(bx, cb)
            if v >= iou_thr:
                pairs.append((v, i, j))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_i, used_j = set(), set()
    for v, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    kept = [d for i, (d, bx) in enumerate(zip(detections, boxes))
            if i in used_i or (bx is None and keep_outside_fov)]
    n_fov = sum(bx is not None for bx in boxes)
    return kept, {"n_in_fov": n_fov, "n_matched": len(used_i),
                  "cam_match_rate": (len(used_j) / len(cam_dets)) if cam_dets else None}
