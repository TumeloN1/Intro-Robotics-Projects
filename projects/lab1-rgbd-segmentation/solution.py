from __future__ import annotations
from typing import Dict, Any, Optional
import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import DBSCAN

from utils.segmentation_types import SegmentationResult
from utils.ocid_io import Intrinsics
from utils.segmentation import (
    table_mask_from_ransac,
    foreground_from_plane,
    cleanup_mask,
    backproject,
)

DEFAULT_PARAMS: Dict[str, Any] = {
    "max_range_m": 2.0,

    "ransac": {
        "iters": 2000,
        "inlier_thresh_m": 0.008,
        "min_inliers": 5000,
        "seed": 0,
    },
    "open_iters": 1,
    "close_iters": 2,

    "prepass_min_area": 300,

    "xyz_scale": 0.05,

    "color_scale": 30.0,

    "dbscan_eps": 0.5,

    "dbscan_min_samples": 15,

    "min_object_size": 800,
}

def _rgb_to_lab(rgb_f32: np.ndarray) -> np.ndarray:

    lin = np.where(
        rgb_f32 <= 0.04045,
        rgb_f32 / 12.92,
        ((rgb_f32 + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)

    M = np.array(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        dtype=np.float32,
    )
    xyz = lin @ M.T                                          # (N, 3)
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)

    delta = 6.0 / 29.0
    f = np.where(
        xyz > delta ** 3,
        xyz ** (1.0 / 3.0),
        xyz / (3.0 * delta ** 2) + 4.0 / 29.0,
    ).astype(np.float32)

    L = 116.0 * f[:, 1] - 16.0
    a = 500.0 * (f[:, 0] - f[:, 1])
    b = 200.0 * (f[:, 1] - f[:, 2])
    return np.stack([L, a, b], axis=1)

def _build_features(
    pts_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    xyz_scale: float,
    color_scale: float,
) -> np.ndarray:

    lab      = _rgb_to_lab(colors_rgb)
    xyz_feat = pts_xyz.astype(np.float32) / xyz_scale
    lab_feat = lab / color_scale
    return np.concatenate([xyz_feat, lab_feat], axis=1)    # (N, 6)


def _cluster_blob(
    pts_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    eps: float,
    min_samples: int,
    xyz_scale: float,
    color_scale: float,
) -> np.ndarray:

    N = pts_xyz.shape[0]
    if N < min_samples:
        return np.zeros(N, dtype=np.int32)

    feats = _build_features(pts_xyz, colors_rgb, xyz_scale, color_scale)
    ids   = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        algorithm="ball_tree",
        n_jobs=-1,
    ).fit_predict(feats)
    return ids.astype(np.int32)


def solve(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    K: Intrinsics,
    params: Optional[Dict[str, Any]] = None,
) -> SegmentationResult:

    if params is None:
        params = {}
    cfg        = {**DEFAULT_PARAMS, **{k: v for k, v in params.items() if k != "ransac"}}
    ransac_cfg = {**DEFAULT_PARAMS["ransac"], **params.get("ransac", {})}

    H, W      = depth_m.shape
    max_range = float(cfg["max_range_m"])

    table_mask, plane = table_mask_from_ransac(depth_m, K, max_range, ransac_cfg)

    if plane is None:
        return SegmentationResult(
            labels=np.zeros((H, W), dtype=np.int32),
            num_objects=0,
            diagnostics={"error": "No table plane found"},
        )

    fg_mask = foreground_from_plane(
        depth_m, K, plane, max_range, margin_m=0.01
    )

    fg_clean = cleanup_mask(
        fg_mask,
        open_iters=int(cfg["open_iters"]),
        close_iters=int(cfg["close_iters"]),
    )

    struct8 = np.ones((3, 3), dtype=bool)
    blob_labels, num_blobs = ndi.label(fg_clean, structure=struct8)

    if num_blobs == 0:
        return SegmentationResult(
            labels=np.zeros((H, W), dtype=np.int32),
            num_objects=0,
            diagnostics={"error": "No foreground blobs after cleanup"},
        )

    pts_all, idxs_all = backproject(depth_m, K)
    in_range  = pts_all[:, 2] < max_range
    pts_all   = pts_all[in_range]
    idxs_all  = idxs_all[in_range]

    pt_index_map = np.full((H, W), -1, dtype=np.int32)
    pt_index_map[idxs_all[:, 0], idxs_all[:, 1]] = np.arange(
        idxs_all.shape[0], dtype=np.int32
    )

    rgb_f32 = rgb.astype(np.float32) / 255.0

    eps          = float(cfg["dbscan_eps"])
    min_samples  = int(cfg["dbscan_min_samples"])
    xyz_scale    = float(cfg["xyz_scale"])
    color_scale  = float(cfg["color_scale"])
    prepass_min  = int(cfg["prepass_min_area"])
    min_obj_size = int(cfg["min_object_size"])

    final_labels = np.zeros((H, W), dtype=np.int32)
    next_label   = 1

    for blob_id in range(1, num_blobs + 1):
        blob_px = np.argwhere(blob_labels == blob_id)

        if blob_px.shape[0] < prepass_min:
            continue

        vs, us  = blob_px[:, 0], blob_px[:, 1]
        pt_idx  = pt_index_map[vs, us]
        valid   = pt_idx >= 0

        if valid.sum() < min_samples:
            if blob_px.shape[0] >= min_obj_size:
                final_labels[vs, us] = next_label
                next_label += 1
            continue

        vs_v  = vs[valid];  us_v  = us[valid]
        xyz_v = pts_all[pt_idx[valid]]
        rgb_v = rgb_f32[vs_v, us_v]

        cluster_ids = _cluster_blob(
            xyz_v, rgb_v,
            eps, min_samples, xyz_scale, color_scale,
        )

        for cid in np.unique(cluster_ids):
            if cid == -1:
                continue
            member = cluster_ids == cid
            if member.sum() < min_obj_size:
                continue
            final_labels[vs_v[member], us_v[member]] = next_label
            next_label += 1

    num_objects = next_label - 1

    return SegmentationResult(
        labels=final_labels,
        num_objects=num_objects,
        diagnostics={
            "table_inliers": int(table_mask.sum()),
            "fg_pixels":     int(fg_mask.sum()),
            "prepass_blobs": num_blobs,
            "num_objects":   num_objects,
            "plane_normal":  plane.n.tolist(),
            "plane_offset":  float(plane.d),
        },
    )