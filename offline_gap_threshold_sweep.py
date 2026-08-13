#!/usr/bin/env python3
"""Official-geometry threshold sweep from cached raw patch-score grids (no GPU).

Rebuilds the detector's dense averaged confidence map from the patch grid,
then applies local_max_size / NMS / DBSCAN exactly like WalnutDetector, but with
KDTree NMS so low thresholds do not hang on O(n^2) cdist.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from diagnose_fn_raw_peaks import load_annotation_points, resolve_path
from evaluate_walnut_annotations import match_detections


def rebuild_confidence_map(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Paint patch scores onto a dense map and average overlaps (detector geometry)."""
    half = patch_size // 2
    x_starts = (x_centers - half).astype(np.int32)
    y_starts = (y_centers - half).astype(np.int32)
    height = int(y_starts[-1] + patch_size)
    width = int(x_starts[-1] + patch_size)
    conf = np.zeros((height, width), dtype=np.float64)
    count = np.zeros((height, width), dtype=np.int32)
    for row, y0 in enumerate(y_starts):
        for col, x0 in enumerate(x_starts):
            conf[y0 : y0 + patch_size, x0 : x0 + patch_size] += float(scores[row, col])
            count[y0 : y0 + patch_size, x0 : x0 + patch_size] += 1
    out = np.zeros_like(conf, dtype=np.float32)
    np.divide(conf, count, out=out, where=count > 0)
    return out


def detections_from_map(
    confidence_map: np.ndarray,
    threshold: float,
    local_max_size: int,
    nms_radius: float,
    cluster_eps: float,
) -> tuple[list[tuple[int, int]], list[float]]:
    size = local_max_size if local_max_size % 2 == 1 else local_max_size + 1
    size = max(3, size)
    peak_mask = (maximum_filter(confidence_map, size=size) == confidence_map) & (
        confidence_map > threshold
    )
    ys, xs = np.where(peak_mask)
    if len(xs) == 0:
        return [], []

    confs = confidence_map[ys, xs]
    order = np.argsort(confs)[::-1]
    centers = np.column_stack((xs[order], ys[order])).astype(np.float64)
    conf_arr = confs[order].astype(np.float64)

    if nms_radius > 0 and len(centers) > 1:
        keep = np.ones(len(centers), dtype=bool)
        tree = cKDTree(centers)
        for i in range(len(centers)):
            if not keep[i]:
                continue
            for j in tree.query_ball_point(centers[i], nms_radius):
                if j > i:
                    keep[j] = False
        centers = centers[keep]
        conf_arr = conf_arr[keep]

    if cluster_eps > 0 and len(centers) > 0:
        labels = DBSCAN(eps=cluster_eps, min_samples=1).fit(centers).labels_
        clustered_centers: list[tuple[int, int]] = []
        clustered_confs: list[float] = []
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            mask = labels == cluster_id
            pts = centers[mask]
            cfs = conf_arr[mask]
            weighted = np.average(pts, axis=0, weights=cfs)
            clustered_centers.append((int(weighted[0]), int(weighted[1])))
            clustered_confs.append(float(np.max(cfs)))
        return clustered_centers, clustered_confs

    return [(int(x), int(y)) for x, y in centers], [float(c) for c in conf_arr]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline dense-map threshold sweep from gapfinetune cached scores"
    )
    parser.add_argument("--cache_dir", default="Results/gap_finetune/raw_score_cache")
    parser.add_argument(
        "--annotation_dir", default=r"C:\Users\ksharma12\Desktop\quad\annotations"
    )
    parser.add_argument("--split_file", default="output/dataset_quad_R/split.json")
    parser.add_argument(
        "--output",
        default=(
            "Results/gap_finetune/evaluation_gapfinetune_thr_0.3_0.7/"
            "threshold_sweep_summary.json"
        ),
    )
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--thr_min", type=float, default=0.3)
    parser.add_argument("--thr_max", type=float, default=0.9)
    parser.add_argument("--thr_step", type=float, default=0.1)
    parser.add_argument("--cluster_eps", type=float, default=10.0)
    parser.add_argument("--nms_radius", type=float, default=6.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    parser.add_argument("--match_radius", type=float, default=48.0)
    args = parser.parse_args()

    cache_dir = resolve_path(args.cache_dir)
    annotation_dir = resolve_path(args.annotation_dir)
    split = json.loads(resolve_path(args.split_file).read_text(encoding="utf-8"))
    stems = split["test"]
    thresholds = [
        round(float(t), 1)
        for t in np.arange(args.thr_min, args.thr_max + args.thr_step / 2, args.thr_step)
    ]

    print("Rebuilding dense confidence maps from score grids...", flush=True)
    t0 = time.perf_counter()
    maps: dict[str, tuple[np.ndarray, list[tuple[int, int]]]] = {}
    for i, stem in enumerate(stems, start=1):
        cache_path = cache_dir / (
            f"{stem}_p{args.patch_size}_s{args.stride}_b{args.batch_size}_notf32.npz"
        )
        if not cache_path.is_file():
            raise SystemExit(f"Missing cache: {cache_path}")
        cached = np.load(cache_path)
        conf_map = rebuild_confidence_map(
            cached["x_centers"],
            cached["y_centers"],
            cached["scores"],
            args.patch_size,
        )
        gt = [
            (int(x), int(y))
            for x, y in sorted(load_annotation_points(annotation_dir / f"{stem}.txt"))
        ]
        maps[stem] = (conf_map, gt)
        print(
            f"  [{i}/{len(stems)}] {stem} map={conf_map.shape} gt={len(gt)}",
            flush=True,
        )
    print(f"Maps ready in {time.perf_counter() - t0:.1f}s\n", flush=True)

    results: list[dict] = []
    print("Offline dense-map threshold sweep (gapfinetune_v1)")
    print(
        f"{'thr':>5} {'GT':>6} {'Det':>6} {'TP':>6} {'FP':>6} {'FN':>6} "
        f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'MAE':>7} {'sec':>6}"
    )
    print("-" * 86, flush=True)

    for threshold in thresholds:
        t1 = time.perf_counter()
        total_tp = total_fp = total_fn = 0
        total_gt = total_det = 0
        count_errors: list[int] = []
        for stem, (conf_map, gt) in maps.items():
            centers, _confidences = detections_from_map(
                conf_map,
                threshold=threshold,
                local_max_size=args.local_max_size,
                nms_radius=args.nms_radius,
                cluster_eps=args.cluster_eps,
            )
            tp, fp, fn = match_detections(centers, gt, args.match_radius)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_gt += len(gt)
            total_det += len(centers)
            count_errors.append(abs(len(centers) - len(gt)))

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        mae = float(np.mean(count_errors)) if count_errors else 0.0
        elapsed = time.perf_counter() - t1
        row = {
            "threshold": threshold,
            "ground_truth_count": total_gt,
            "detection_count": total_det,
            "count_bias": total_det - total_gt,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "count_error_mae": mae,
            "seconds": elapsed,
        }
        results.append(row)
        print(
            f"{threshold:5.1f} {total_gt:6d} {total_det:6d} {total_tp:6d} "
            f"{total_fp:6d} {total_fn:6d} {precision:7.3f} {recall:7.3f} "
            f"{f1:7.3f} {mae:7.2f} {elapsed:6.1f}",
            flush=True,
        )

    output = resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    best = max(results, key=lambda row: row["f1"])
    summary = {
        "method": "offline_from_cached_raw_scores_dense_map",
        "model": "models/R/walnut_classifier_gapfinetune_v1.pth",
        "cache_dir": str(cache_dir),
        "note": (
            "Dense confidence maps rebuilt from patch grids; local_max/NMS/DBSCAN "
            "match WalnutDetector geometry (KDTree NMS). Validate thr=0.4 vs "
            "official GPU eval P=0.517 R=0.539 F1=0.528."
        ),
        "detector": {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "cluster_eps": args.cluster_eps,
            "nms_radius": args.nms_radius,
            "local_max_size": args.local_max_size,
            "match_radius": args.match_radius,
            "cluster": True,
        },
        "baseline_original_thr0.4": {
            "precision": 0.814,
            "recall": 0.526,
            "f1": 0.639,
        },
        "official_gapfinetune_thr0.4": {
            "precision": 0.517,
            "recall": 0.539,
            "f1": 0.528,
        },
        "results": results,
        "best_by_f1": best,
    }
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    txt = output.with_suffix(".txt")
    lines = [
        "gapfinetune_v1 offline dense-map threshold sweep",
        "Original thr=0.4: P=0.814 R=0.526 F1=0.639",
        "Official gapfinetune thr=0.4: P=0.517 R=0.539 F1=0.528",
        "",
        f"{'thr':>5} {'GT':>6} {'Det':>6} {'TP':>6} {'FP':>6} {'FN':>6} "
        f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'MAE':>7}",
        "-" * 78,
    ]
    for row in results:
        lines.append(
            f"{row['threshold']:5.1f} {row['ground_truth_count']:6d} "
            f"{row['detection_count']:6d} {row['tp']:6d} {row['fp']:6d} "
            f"{row['fn']:6d} {row['precision']:7.3f} {row['recall']:7.3f} "
            f"{row['f1']:7.3f} {row['count_error_mae']:7.2f}"
        )
    lines.extend(
        [
            "",
            f"Best F1: thr={best['threshold']:.1f} F1={best['f1']:.3f} "
            f"(P={best['precision']:.3f} R={best['recall']:.3f})",
            f"Original baseline F1=0.639; delta={best['f1'] - 0.639:+.3f}",
        ]
    )
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {output}", flush=True)
    print(f"Saved {txt}", flush=True)


if __name__ == "__main__":
    main()
