#!/usr/bin/env python3
"""Investigate new FPs: gapfinetune@0.5 present, original@0.4 absent.

Compares official detection lists, classifies against GT, then samples
near-walnut vs background examples with raw score comparisons from caches.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from diagnose_fn_raw_peaks import load_annotation_points, resolve_path
from evaluate_walnut_annotations import _find_image, classify_detections


def load_gap_detections(path: Path) -> list[tuple[int, int, float]]:
    dets: list[tuple[int, int, float]] = []
    if not path.is_file():
        return dets
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        dets.append((int(float(parts[0])), int(float(parts[1])), float(parts[2])))
    return dets


def load_original_detections(match_coords: Path) -> list[tuple[int, int, float]]:
    """TP+FP lines from original eval match_coordinates files."""
    dets: list[tuple[int, int, float]] = []
    if not match_coords.is_file():
        return dets
    for line in match_coords.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if parts[0] not in {"TP", "FP"}:
            continue
        # FP/TP x y conf ...
        dets.append((int(parts[1]), int(parts[2]), float(parts[3])))
    return dets


def nearest_grid_score(
    x: float, y: float, x_centers: np.ndarray, y_centers: np.ndarray, scores: np.ndarray
) -> tuple[float, int, int]:
    col = int(np.argmin(np.abs(x_centers.astype(np.float64) - x)))
    row = int(np.argmin(np.abs(y_centers.astype(np.float64) - y)))
    return float(scores[row, col]), row, col


def category_for_distance(dist_gt: float, near_px: float) -> str:
    return "near_walnut" if dist_gt <= near_px else "background_scattered"


def save_crop(
    image: np.ndarray,
    cx: int,
    cy: int,
    out_path: Path,
    half: int = 80,
    gt_pts: list[tuple[int, int]] | None = None,
    label: str = "",
) -> None:
    h, w = image.shape[:2]
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(w, cx + half), min(h, cy + half)
    crop = image[y0:y1, x0:x1].copy()
    # mark FP center
    lx, ly = cx - x0, cy - y0
    cv2.circle(crop, (lx, ly), 8, (0, 0, 255), 2)
    cv2.drawMarker(crop, (lx, ly), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    if gt_pts:
        for gx, gy in gt_pts:
            if x0 <= gx < x1 and y0 <= gy < y1:
                cv2.circle(crop, (gx - x0, gy - y0), 6, (0, 255, 0), 2)
    if label:
        cv2.putText(
            crop,
            label,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gap_det_dir",
        default="Results/gap_finetune/offline_vs_official_thr0.5/official_detections",
    )
    parser.add_argument(
        "--original_match_dir",
        default="Results/quad_R_f1_lowmerge_thr_0.4_0.6/0.4/match_coordinates",
    )
    parser.add_argument(
        "--original_cache",
        default="Results/fn_peak_diagnosis_full/raw_score_cache",
    )
    parser.add_argument(
        "--finetuned_cache",
        default="Results/gap_finetune/raw_score_cache",
    )
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument(
        "--annotation_dir", default=r"C:\Users\ksharma12\Desktop\quad\annotations"
    )
    parser.add_argument("--split_file", default="output/dataset_quad_R/split.json")
    parser.add_argument(
        "--output_dir", default="Results/gap_finetune/fp_investigation"
    )
    parser.add_argument("--match_radius", type=float, default=48.0)
    parser.add_argument(
        "--absent_radius",
        type=float,
        default=12.0,
        help="Original detection within this radius means FP was not 'absent'",
    )
    parser.add_argument(
        "--near_walnut_px",
        type=float,
        default=28.0,
        help="Primary near-walnut cutoff (also report 48px)",
    )
    parser.add_argument("--sample_size", type=int, default=20)
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    gap_det_dir = resolve_path(args.gap_det_dir)
    original_match_dir = resolve_path(args.original_match_dir)
    original_cache = resolve_path(args.original_cache)
    finetuned_cache = resolve_path(args.finetuned_cache)
    image_dir = resolve_path(args.image_dir)
    annotation_dir = resolve_path(args.annotation_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "near_walnut").mkdir(exist_ok=True)
    (output_dir / "background_scattered").mkdir(exist_ok=True)

    stems = json.loads(resolve_path(args.split_file).read_text(encoding="utf-8"))["test"]

    new_fps: list[dict] = []
    n_gap_fp = 0
    n_gap_fp_also_original = 0

    for stem in stems:
        gap = load_gap_detections(gap_det_dir / f"{stem}.txt")
        orig = load_original_detections(original_match_dir / f"{stem}.txt")
        gt = [
            (int(x), int(y))
            for x, y in sorted(load_annotation_points(annotation_dir / f"{stem}.txt"))
        ]
        gap_xy = [(x, y) for x, y, _ in gap]
        gap_cf = [c for _, _, c in gap]
        _tp, fp_list, _fn = classify_detections(
            gap_xy, gt, confidences=gap_cf, match_radius=args.match_radius
        )
        n_gap_fp += len(fp_list)

        orig_xy = np.asarray([(x, y) for x, y, _ in orig], dtype=np.float64).reshape(
            -1, 2
        )
        orig_tree = cKDTree(orig_xy) if len(orig_xy) else None
        gt_arr = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
        gt_tree = cKDTree(gt_arr) if len(gt_arr) else None

        for x, y, conf in fp_list:
            if orig_tree is not None:
                d_orig, _ = orig_tree.query([x, y], k=1)
                if float(d_orig) <= args.absent_radius:
                    n_gap_fp_also_original += 1
                    continue
                dist_orig = float(d_orig)
            else:
                dist_orig = float("inf")

            if gt_tree is not None:
                dist_gt, gi = gt_tree.query([x, y], k=1)
                dist_gt = float(dist_gt)
                nearest_gt = (int(gt_arr[gi, 0]), int(gt_arr[gi, 1]))
            else:
                dist_gt = float("inf")
                nearest_gt = (None, None)

            cat28 = category_for_distance(dist_gt, args.near_walnut_px)
            cat48 = category_for_distance(dist_gt, 48.0)
            new_fps.append(
                {
                    "stem": stem,
                    "x": int(x),
                    "y": int(y),
                    "gap_conf": float(conf),
                    "dist_nearest_gt": dist_gt,
                    "nearest_gt_x": nearest_gt[0],
                    "nearest_gt_y": nearest_gt[1],
                    "dist_nearest_original_det": dist_orig,
                    "category_28px": cat28,
                    "category_48px": cat48,
                }
            )

    # Attach raw scores from caches
    by_stem: dict[str, list[dict]] = {}
    for row in new_fps:
        by_stem.setdefault(row["stem"], []).append(row)

    for stem, rows in by_stem.items():
        op = original_cache / (
            f"{stem}_p{args.patch_size}_s{args.stride}_b{args.batch_size}_notf32.npz"
        )
        fp = finetuned_cache / (
            f"{stem}_p{args.patch_size}_s{args.stride}_b{args.batch_size}_notf32.npz"
        )
        if not op.is_file() or not fp.is_file():
            for row in rows:
                row["original_raw_score"] = None
                row["gap_raw_score"] = None
                row["raw_delta"] = None
            continue
        o = np.load(op)
        f = np.load(fp)
        for row in rows:
            o_s, _, _ = nearest_grid_score(
                row["x"], row["y"], o["x_centers"], o["y_centers"], o["scores"]
            )
            f_s, _, _ = nearest_grid_score(
                row["x"], row["y"], f["x_centers"], f["y_centers"], f["scores"]
            )
            row["original_raw_score"] = o_s
            row["gap_raw_score"] = f_s
            row["raw_delta"] = f_s - o_s

    counts_28 = Counter(r["category_28px"] for r in new_fps)
    counts_48 = Counter(r["category_48px"] for r in new_fps)

    # Stratified sample: up to sample_size, prefer balance near vs background
    near = [r for r in new_fps if r["category_28px"] == "near_walnut"]
    bg = [r for r in new_fps if r["category_28px"] == "background_scattered"]
    rng.shuffle(near)
    rng.shuffle(bg)
    n_near = min(len(near), args.sample_size // 2)
    n_bg = min(len(bg), args.sample_size - n_near)
    # if one side short, fill from the other
    if n_near + n_bg < args.sample_size:
        extra = args.sample_size - n_near - n_bg
        if len(near) > n_near:
            take = min(extra, len(near) - n_near)
            n_near += take
            extra -= take
        if extra > 0 and len(bg) > n_bg:
            n_bg += min(extra, len(bg) - n_bg)
    sample = near[:n_near] + bg[:n_bg]
    rng.shuffle(sample)

    # Score jump bins for all new FPs and for sample
    def jump_bin(delta: float | None) -> str:
        if delta is None:
            return "unknown"
        if delta < 0.05:
            return "modest_<0.05"
        if delta < 0.15:
            return "moderate_0.05_0.15"
        return "large_>=0.15"

    for row in new_fps:
        row["jump_bin"] = jump_bin(row.get("raw_delta"))

    # Save crops for sample
    sample_rows: list[dict] = []
    for i, row in enumerate(sample, start=1):
        stem = row["stem"]
        img_path = _find_image(Path(image_dir), stem)
        if img_path is None:
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        cat = row["category_28px"]
        fname = (
            f"{i:02d}_{stem}_x{row['x']}_y{row['y']}_"
            f"dGT{row['dist_nearest_gt']:.0f}_"
            f"dS{row['raw_delta']:+.3f}.jpg"
        )
        out = output_dir / cat / fname
        gt_nearby = []
        if row["nearest_gt_x"] is not None:
            gt_nearby = [(int(row["nearest_gt_x"]), int(row["nearest_gt_y"]))]
        label = (
            f"{cat} gap={row['gap_conf']:.2f} "
            f"raw {row['original_raw_score']:.2f}->{row['gap_raw_score']:.2f} "
            f"(d={row['raw_delta']:+.2f}) dGT={row['dist_nearest_gt']:.0f}"
        )
        save_crop(image, row["x"], row["y"], out, gt_pts=gt_nearby, label=label)
        sample_row = dict(row)
        sample_row["example_id"] = i
        sample_row["image_path"] = str(out)
        sample_rows.append(sample_row)

    # Write CSVs
    all_csv = output_dir / "new_fps_all.csv"
    sample_csv = output_dir / "new_fps_sample.csv"
    fields = [
        "stem",
        "x",
        "y",
        "gap_conf",
        "dist_nearest_gt",
        "nearest_gt_x",
        "nearest_gt_y",
        "dist_nearest_original_det",
        "category_28px",
        "category_48px",
        "original_raw_score",
        "gap_raw_score",
        "raw_delta",
        "jump_bin",
    ]
    with all_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in new_fps:
            writer.writerow({k: row.get(k) for k in fields})
    with sample_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["example_id", "image_path"] + fields)
        writer.writeheader()
        for row in sample_rows:
            writer.writerow({k: row.get(k) for k in ["example_id", "image_path"] + fields})

    deltas = [r["raw_delta"] for r in new_fps if r.get("raw_delta") is not None]
    sample_deltas = [r["raw_delta"] for r in sample_rows if r.get("raw_delta") is not None]

    summary = {
        "definition": {
            "gap_model_thr": 0.5,
            "original_model_thr": 0.4,
            "fp_match_radius": args.match_radius,
            "absent_radius_px": args.absent_radius,
            "near_walnut_primary_px": args.near_walnut_px,
            "note": (
                "new_fp = gapfinetune@0.5 false positive with no original@0.4 "
                f"detection within {args.absent_radius}px"
            ),
        },
        "counts": {
            "gap_fp_total": n_gap_fp,
            "gap_fp_also_near_original_det": n_gap_fp_also_original,
            "new_fp_total": len(new_fps),
            "by_category_28px": dict(counts_28),
            "by_category_48px": dict(counts_48),
            "pct_near_walnut_28px": (
                100.0 * counts_28.get("near_walnut", 0) / len(new_fps) if new_fps else 0.0
            ),
            "pct_background_28px": (
                100.0
                * counts_28.get("background_scattered", 0)
                / len(new_fps)
                if new_fps
                else 0.0
            ),
            "jump_bins_all": dict(Counter(r["jump_bin"] for r in new_fps)),
            "jump_bins_sample": dict(Counter(r["jump_bin"] for r in sample_rows)),
        },
        "score_deltas_all_new_fps": {
            "n": len(deltas),
            "mean": float(np.mean(deltas)) if deltas else None,
            "median": float(np.median(deltas)) if deltas else None,
            "p25": float(np.percentile(deltas, 25)) if deltas else None,
            "p75": float(np.percentile(deltas, 75)) if deltas else None,
            "fraction_original_below_0.4": (
                float(np.mean([r["original_raw_score"] < 0.4 for r in new_fps]))
                if new_fps
                else None
            ),
            "fraction_gap_at_least_0.5": (
                float(np.mean([r["gap_raw_score"] >= 0.5 for r in new_fps]))
                if new_fps
                else None
            ),
        },
        "score_deltas_sample": {
            "n": len(sample_deltas),
            "mean": float(np.mean(sample_deltas)) if sample_deltas else None,
            "median": float(np.median(sample_deltas)) if sample_deltas else None,
        },
        "sample_size": len(sample_rows),
        "outputs": {
            "all_csv": str(all_csv),
            "sample_csv": str(sample_csv),
            "near_walnut_dir": str(output_dir / "near_walnut"),
            "background_dir": str(output_dir / "background_scattered"),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "New FP investigation: gapfinetune@0.5 FP absent under original@0.4",
        "",
        f"gap FP total:                         {n_gap_fp}",
        f"  of which near an original detection: {n_gap_fp_also_original}",
        f"new FPs (original absent @{args.absent_radius}px): {len(new_fps)}",
        "",
        f"Category @ {args.near_walnut_px:.0f}px to nearest GT:",
        f"  near_walnut:           {counts_28.get('near_walnut', 0)} "
        f"({summary['counts']['pct_near_walnut_28px']:.1f}%)",
        f"  background_scattered:  {counts_28.get('background_scattered', 0)} "
        f"({summary['counts']['pct_background_28px']:.1f}%)",
        "",
        "Category @ 48px to nearest GT:",
        f"  near_walnut:           {counts_48.get('near_walnut', 0)}",
        f"  background_scattered:  {counts_48.get('background_scattered', 0)}",
        "",
        "Raw score deltas (gap - original) on all new FPs:",
        f"  mean={summary['score_deltas_all_new_fps']['mean']:.3f} "
        f"median={summary['score_deltas_all_new_fps']['median']:.3f}",
        f"  jump bins: {summary['counts']['jump_bins_all']}",
        f"  fraction original raw <0.4: "
        f"{summary['score_deltas_all_new_fps']['fraction_original_below_0.4']:.3f}",
        f"  fraction gap raw >=0.5: "
        f"{summary['score_deltas_all_new_fps']['fraction_gap_at_least_0.5']:.3f}",
        "",
        f"Saved {len(sample_rows)} example crops under {output_dir}",
    ]
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
