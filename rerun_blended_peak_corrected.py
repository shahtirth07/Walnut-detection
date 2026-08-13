#!/usr/bin/env python3
"""
Re-classify the 838 blended_peak pairs with the TP reference point corrected.

Two bugs motivated this rerun:
  Bug 1 — the "TP" point fed to classify_pair was the post-NMS/DBSCAN merged
    detection centroid, which can land in the low-score valley between two real
    peaks. It is replaced here by the ground-truth annotation coordinate of the
    walnut that detection was credited to.
  Bug 2 — near_radius was scaled down to 6 for the stride=4 test, which pushed
    real TP-side peaks outside the search window. This rerun pins it to 12,
    matching the original patch=24/stride=8 categorization basis. (The original
    full run already used 12, so any change here is attributable to Bug 1 alone.)

Raw scores come from the original run's cached grids, so no rescoring is needed.

Example:
  python rerun_blended_peak_corrected.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from device_utils import add_device_argument, resolve_device
from diagnose_fn_raw_peaks import (
    PINNED_BATCH_SIZE,
    Pair,
    Point,
    classify_pair,
    find_image,
    format_score,
    load_annotation_points,
    pin_numerics,
    raw_patch_score_grid,
    resolve_path,
)
from stride_test_blended_peaks import (
    DISTANCE_BINS,
    classify_stride4 as classify_with_separation,
    distance_bin,
)
from walnut_detector import WalnutDetector


WORKSPACE = Path(__file__).resolve().parent
BIN_LABELS = [label for _, _, label in DISTANCE_BINS] + ["other"]


def annotation_points(annotation_dir: Path, stem: str) -> list[Point]:
    return [Point(x, y) for x, y in sorted(load_annotation_points(annotation_dir / f"{stem}.txt"))]


def nearest_point(candidates: list[Point], target: Point) -> tuple[Point | None, float]:
    best: Point | None = None
    best_distance = math.inf
    for candidate in candidates:
        distance = math.hypot(candidate.x - target.x, candidate.y - target.y)
        if distance < best_distance:
            best, best_distance = candidate, distance
    return best, best_distance


def load_cached_grid(
    cache_dir: Path,
    stem: str,
    patch_size: int,
    stride: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    cache_path = cache_dir / f"{stem}_p{patch_size}_s{stride}_b{batch_size}_notf32.npz"
    if not cache_path.is_file():
        return None
    cached = np.load(cache_path)
    return cached["x_centers"], cached["y_centers"], cached["scores"]


def crop_bounds_multi(
    points: list[Point],
    image_shape: tuple[int, ...],
    minimum_size: int,
    margin: int,
) -> tuple[int, int, int, int]:
    """Smallest window (>= minimum_size) containing every point plus a margin."""
    height, width = image_shape[:2]
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) + 2 * margin
    size = min(max(minimum_size, span), min(height, width))
    center_x = (max(xs) + min(xs)) / 2
    center_y = (max(ys) + min(ys)) / 2
    x0 = int(round(center_x - size / 2))
    y0 = int(round(center_y - size / 2))
    x0 = max(0, min(x0, width - size))
    y0 = max(0, min(y0, height - size))
    return x0, y0, x0 + size, y0 + size


def visualize_corrected_pair(
    row: dict[str, object],
    image: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
    peak_mask: np.ndarray,
    minimum_window: int,
    output_path: Path,
) -> None:
    """Image crop + raw confidence heatmap with FN, old merged TP, and GT TP markers."""
    fn = Point(int(row["fn_x"]), int(row["fn_y"]))
    old_tp = Point(int(row["old_tp_x"]), int(row["old_tp_y"]))
    gt_tp = Point(int(row["gt_tp_x"]), int(row["gt_tp_y"]))

    x0, y0, x1, y1 = crop_bounds_multi(
        [fn, old_tp, gt_tp], image.shape, minimum_window, margin=28
    )
    rgb_crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

    x_mask = (x_centers >= x0) & (x_centers < x1)
    y_mask = (y_centers >= y0) & (y_centers < y1)
    crop_scores = scores[np.ix_(y_mask, x_mask)]
    extent = [0, x1 - x0, y1 - y0, 0]

    figure, axes = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True)
    axes[0].imshow(rgb_crop)
    axes[0].set_title("Raw image crop")

    axes[1].imshow(rgb_crop)
    heat = axes[1].imshow(
        crop_scores,
        cmap="turbo",
        alpha=0.62,
        vmin=0.0,
        vmax=1.0,
        extent=extent,
        interpolation="bilinear",
    )
    axes[1].set_title("Raw per-patch confidence overlay")
    figure.colorbar(heat, ax=axes[1], fraction=0.046, pad=0.04)

    grid = axes[2].imshow(
        crop_scores,
        cmap="turbo",
        vmin=0.0,
        vmax=1.0,
        extent=extent,
        interpolation="nearest",
    )
    axes[2].set_title("Raw score grid (patch centers)")
    figure.colorbar(grid, ax=axes[2], fraction=0.046, pad=0.04)

    for axis in axes:
        axis.scatter(
            fn.x - x0, fn.y - y0,
            marker="x", s=150, linewidths=3, c="yellow",
            label="FN (ground truth)", zorder=12,
        )
        axis.scatter(
            old_tp.x - x0, old_tp.y - y0,
            marker="o", s=130, facecolors="none", edgecolors="cyan", linewidths=2.5,
            label="old TP (merged detection centroid)", zorder=11,
        )
        axis.scatter(
            gt_tp.x - x0, gt_tp.y - y0,
            marker="s", s=150, facecolors="none", edgecolors="magenta", linewidths=3,
            label="new TP (ground truth walnut)", zorder=12,
        )
        axis.plot(
            [old_tp.x - x0, gt_tp.x - x0],
            [old_tp.y - y0, gt_tp.y - y0],
            color="white", linewidth=1.2, linestyle="--", alpha=0.8, zorder=10,
        )
        axis.set_xlim(0, x1 - x0)
        axis.set_ylim(y1 - y0, 0)
        axis.set_axis_off()

    peak_rows, peak_columns = np.where(peak_mask & np.outer(y_mask, x_mask))
    if len(peak_rows):
        axes[2].scatter(
            x_centers[peak_columns] - x0,
            y_centers[peak_rows] - y0,
            marker="+", c="white", s=60, linewidths=1.5,
            label="raw local maximum", zorder=9,
        )

    figure.suptitle(
        f"pair {row['pair_id']} | {row['stem']}\n"
        f"blended_peak -> {row['corrected_category']} | "
        f"FN-GT_TP distance={float(row['corrected_distance_px']):.1f}px "
        f"(old {float(row['original_distance_px']):.1f}px) | "
        f"merged centroid was {float(row['old_tp_to_gt_tp_px']):.1f}px off the real walnut\n"
        f"FN peak={format_score(row['corrected_fn_peak_score'])} | "
        f"GT-TP peak={format_score(row['corrected_tp_peak_score'])}",
        fontsize=10,
    )
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=155, bbox_inches="tight")
    plt.close(figure)


def stratified_pick(
    rows: list[dict[str, object]], count: int, seed: int
) -> list[dict[str, object]]:
    """Pick `count` rows spread across corrected distance bins."""
    rng = random.Random(seed)
    by_bin: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_bin[str(row["corrected_distance_bin"])].append(row)

    labels = [label for label in BIN_LABELS if by_bin[label]]
    if not labels:
        return []

    quotas = {label: 0 for label in labels}
    remaining = min(count, len(rows))
    while remaining > 0:
        progressed = False
        for label in labels:
            if remaining == 0:
                break
            if quotas[label] < len(by_bin[label]):
                quotas[label] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    picked: list[dict[str, object]] = []
    for label in labels:
        pool = list(by_bin[label])
        rng.shuffle(pool)
        picked.extend(pool[: quotas[label]])
    picked.sort(key=lambda row: int(row["pair_id"]))
    return picked


def bin_breakdown(rows: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    breakdown: dict[str, dict[str, object]] = {}
    for label in BIN_LABELS:
        subset = [row for row in rows if row["corrected_distance_bin"] == label]
        if not subset:
            continue
        counts = Counter(str(row["corrected_category"]) for row in subset)
        breakdown[label] = {
            "n": len(subset),
            "categories": dict(counts),
            "percentages": {
                category: round(100.0 * count / len(subset), 2)
                for category, count in counts.items()
            },
        }
    return breakdown


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-classify blended_peak pairs against ground-truth TP anchors"
    )
    parser.add_argument(
        "--full_csv", default="Results/fn_peak_diagnosis_full/pair_diagnostics_all.csv"
    )
    parser.add_argument(
        "--cache_dir", default="Results/fn_peak_diagnosis_full/raw_score_cache"
    )
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument(
        "--annotation_dir", default=r"C:\Users\ksharma12\Desktop\quad\annotations"
    )
    parser.add_argument(
        "--model_path", default="models/R/walnut_classifier_best_precision.pth"
    )
    parser.add_argument("--output_dir", default="Results/blended_peak_corrected")
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--near_radius", type=float, default=12.0)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--no_peak_threshold", type=float, default=0.10)
    parser.add_argument("--batch_size", type=int, default=PINNED_BATCH_SIZE)
    parser.add_argument("--window_size", type=int, default=96)
    parser.add_argument("--viz_separated", type=int, default=18)
    parser.add_argument("--viz_blended", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    numeric_info = pin_numerics()
    full_csv = resolve_path(args.full_csv)
    cache_dir = resolve_path(args.cache_dir)
    image_dir = resolve_path(args.image_dir)
    annotation_dir = resolve_path(args.annotation_dir)
    output_dir = resolve_path(args.output_dir)
    viz_dir = output_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    with full_csv.open(newline="", encoding="utf-8") as handle:
        blended = [
            row for row in csv.DictReader(handle) if row["category"] == "blended_peak"
        ]
    if not blended:
        raise SystemExit(f"No blended_peak rows in {full_csv}")

    print("Corrected blended_peak re-classification")
    print(f"Source CSV:    {full_csv}")
    print(f"blended_peak:  {len(blended)} pairs")
    print(f"TP anchor:     ground-truth annotation (was merged detection centroid)")
    print(f"near_radius:   {args.near_radius} (unscaled, matches original run)")
    print(f"Raw scores:    cached grids p{args.patch_size}_s{args.stride}")
    print(f"Output:        {output_dir}")

    grid_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    annotation_cache: dict[str, list[Point]] = {}
    image_cache: dict[str, np.ndarray] = {}
    peak_cache: dict[int, np.ndarray] = {}
    detector: WalnutDetector | None = None
    device = resolve_device(args.device)

    results: list[dict[str, object]] = []
    unresolved: list[dict[str, object]] = []

    for row in tqdm(blended, desc="Re-classifying", unit="pair"):
        pair_id = int(row["pair_id"])
        stem = row["stem"]
        fn = Point(int(row["fn_x"]), int(row["fn_y"]))
        old_tp = Point(int(row["tp_x"]), int(row["tp_y"]))

        if stem not in annotation_cache:
            annotation_cache[stem] = annotation_points(annotation_dir, stem)
        points = annotation_cache[stem]

        # The GT walnut the merged detection was credited to: nearest annotation
        # to the merged centroid, excluding the FN's own annotation.
        candidates = [point for point in points if point != fn]
        gt_tp, old_tp_to_gt = nearest_point(candidates, old_tp)
        fn_nearest_gt, _ = nearest_point(candidates, fn)
        if gt_tp is None:
            unresolved.append({"pair_id": pair_id, "stem": stem, "reason": "no other GT point"})
            continue

        if stem not in grid_cache:
            cached = load_cached_grid(
                cache_dir, stem, args.patch_size, args.stride, args.batch_size
            )
            if cached is None:
                if stem not in image_cache:
                    image_cache[stem] = cv2.imread(str(find_image(image_dir, stem)))
                if detector is None:
                    detector = WalnutDetector(
                        model_path=str(resolve_path(args.model_path)),
                        patch_size=args.patch_size,
                        stride=args.stride,
                        confidence_threshold=args.threshold,
                        device=device,
                    )
                cached = raw_patch_score_grid(
                    image_cache[stem], detector, args.batch_size
                )
            grid_cache[stem] = cached
        x_centers, y_centers, scores = grid_cache[stem]

        corrected_distance = math.hypot(gt_tp.x - fn.x, gt_tp.y - fn.y)
        corrected_pair = Pair(stem, fn, gt_tp, corrected_distance)

        category, reason, details = classify_with_separation(
            corrected_pair,
            x_centers,
            y_centers,
            scores,
            args.threshold,
            args.no_peak_threshold,
            args.near_radius,
        )
        # classify_with_separation promotes "two distinct peaks" to now_separated,
        # which would hide every weak_peak. Keep the un-promoted label too.
        base_category, _, _ = classify_pair(
            corrected_pair,
            x_centers,
            y_centers,
            scores,
            args.threshold,
            args.no_peak_threshold,
            args.near_radius,
        )

        fn_peak_score = details["fn_peak_score"]
        peak_cache[pair_id] = details["peak_mask"]  # type: ignore[assignment]

        results.append(
            {
                "pair_id": pair_id,
                "stem": stem,
                "fn_x": fn.x,
                "fn_y": fn.y,
                "old_tp_x": old_tp.x,
                "old_tp_y": old_tp.y,
                "gt_tp_x": gt_tp.x,
                "gt_tp_y": gt_tp.y,
                "old_tp_to_gt_tp_px": round(old_tp_to_gt, 2),
                "gt_anchor_is_fn_nearest_neighbor": gt_tp == fn_nearest_gt,
                "original_distance_px": round(float(row["distance_px"]), 2),
                "corrected_distance_px": round(corrected_distance, 2),
                "corrected_distance_bin": distance_bin(corrected_distance),
                "original_category": row["category"],
                "corrected_category": category,
                "corrected_category_no_separation_promotion": base_category,
                "changed": category != row["category"],
                "corrected_reason": reason,
                "original_fn_nearest_score": round(float(row["fn_nearest_score"]), 4),
                "corrected_fn_nearest_score": round(
                    float(details["fn_nearest_score"]), 4  # type: ignore[arg-type]
                ),
                "corrected_fn_peak_score": fn_peak_score,
                "corrected_tp_peak_score": details["tp_peak_score"],
                "corrected_shared_peak_score": details["shared_peak_score"],
                "fn_peak_above_detector_threshold": (
                    fn_peak_score is not None and float(fn_peak_score) >= args.threshold
                ),
            }
        )

    if not results:
        raise SystemExit("No pairs could be re-classified")

    csv_path = output_dir / "corrected_reclassification.csv"
    fieldnames = list(results[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    total = len(results)
    transitions = Counter(
        f"blended_peak->{row['corrected_category']}" for row in results
    )
    base_counts = Counter(
        str(row["corrected_category_no_separation_promotion"]) for row in results
    )
    changed = sum(1 for row in results if row["changed"])
    truly_blended = [row for row in results if row["corrected_category"] == "blended_peak"]
    separated = [row for row in results if row["corrected_category"] == "now_separated"]
    separated_actionable = sum(
        1 for row in separated if row["fn_peak_above_detector_threshold"]
    )
    anchor_moved = sum(1 for row in results if float(row["old_tp_to_gt_tp_px"]) > 0)
    anchor_offsets = [float(row["old_tp_to_gt_tp_px"]) for row in results]
    anchor_disagreement = sum(
        1 for row in results if not row["gt_anchor_is_fn_nearest_neighbor"]
    )
    over_28 = sum(1 for row in results if row["corrected_distance_bin"] == "other")

    summary = {
        "source_csv": str(full_csv),
        "original_blended_peak_count": len(blended),
        "reclassified_count": total,
        "unresolved": unresolved,
        "fixes_applied": {
            "tp_reference_point": "ground-truth annotation nearest the merged detection centroid (excluding the FN itself)",
            "near_radius": args.near_radius,
            "near_radius_note": (
                "the original full run already used near_radius=12, so category "
                "changes here are attributable to the TP anchor fix alone"
            ),
        },
        "configuration": {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "threshold": args.threshold,
            "no_peak_threshold": args.no_peak_threshold,
            "near_radius": args.near_radius,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "numeric_pinning": numeric_info,
        },
        "transitions": {
            key: {"count": count, "percentage": round(100.0 * count / total, 2)}
            for key, count in transitions.most_common()
        },
        "changed_count": changed,
        "changed_percentage": round(100.0 * changed / total, 2),
        "truly_blended_count": len(truly_blended),
        "truly_blended_percentage_of_original_838": round(
            100.0 * len(truly_blended) / total, 2
        ),
        "now_separated_count": len(separated),
        "now_separated_fn_peak_above_detector_threshold": separated_actionable,
        "category_without_separation_promotion": dict(base_counts),
        "tp_anchor_shift_px": {
            "pairs_where_anchor_moved": anchor_moved,
            "mean": round(float(np.mean(anchor_offsets)), 2),
            "median": round(float(np.median(anchor_offsets)), 2),
            "p90": round(float(np.percentile(anchor_offsets, 90)), 2),
            "max": round(float(np.max(anchor_offsets)), 2),
        },
        "gt_anchor_not_fn_nearest_neighbor": anchor_disagreement,
        "corrected_distance_over_28px": over_28,
        "distance_bins_all_838": bin_breakdown(results),
        "distance_bins_truly_blended": bin_breakdown(truly_blended),
        "output_csv": str(csv_path),
    }

    # Visualizations: flipped-to-now_separated plus a truly-blended comparison set.
    viz_separated = stratified_pick(separated, args.viz_separated, args.seed)
    viz_blended = stratified_pick(truly_blended, args.viz_blended, args.seed + 1)
    print(
        f"\nRendering {len(viz_separated)} now_separated + {len(viz_blended)} "
        f"truly-blended visualizations"
    )
    for row in tqdm(viz_separated + viz_blended, desc="Visualizing", unit="png"):
        stem = str(row["stem"])
        if stem not in image_cache:
            image_cache[stem] = cv2.imread(str(find_image(image_dir, stem)))
        x_centers, y_centers, scores = grid_cache[stem]
        output_path = viz_dir / (
            f"pair_{int(row['pair_id']):04d}_{stem}_"
            f"blended-to-{row['corrected_category']}.png"
        )
        visualize_corrected_pair(
            row,
            image_cache[stem],
            x_centers,
            y_centers,
            scores,
            peak_cache[int(row["pair_id"])],
            args.window_size,
            output_path,
        )
        row["visualization"] = str(output_path)

    summary["visualizations"] = {
        "now_separated_pair_ids": [int(row["pair_id"]) for row in viz_separated],
        "truly_blended_pair_ids": [int(row["pair_id"]) for row in viz_blended],
        "directory": str(viz_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print(f"CORRECTED CATEGORY BREAKDOWN  (n={total} original blended_peak pairs)")
    print("=" * 70)
    for key, count in transitions.most_common():
        print(f"  {key:34s}: {count:4d}  ({100.0 * count / total:5.1f}%)")
    print(f"\n  changed by the fix              : {changed}/{total} "
          f"({100.0 * changed / total:.1f}%)")

    original_total = 1218
    print("\nEffect on the headline figure:")
    print(
        f"  original: {len(blended)}/{original_total} pairs = "
        f"{100.0 * len(blended) / original_total:.1f}% blended_peak"
    )
    print(
        f"  corrected: {len(truly_blended)}/{original_total} pairs = "
        f"{100.0 * len(truly_blended) / original_total:.1f}% truly blended_peak"
    )
    print(
        f"  merge artifacts (now_separated): {len(separated)} "
        f"({100.0 * len(separated) / total:.1f}% of the 838), of which "
        f"{separated_actionable} have an FN peak >= {args.threshold}"
    )

    print("\nWithout the now_separated promotion (raw classify_pair labels):")
    for category, count in base_counts.most_common():
        print(f"  {category:22s}: {count:4d}  ({100.0 * count / total:5.1f}%)")

    shift = summary["tp_anchor_shift_px"]
    print("\nTP anchor shift (merged centroid -> real walnut), px:")
    print(
        f"  moved in {shift['pairs_where_anchor_moved']}/{total} pairs | "
        f"mean {shift['mean']} | median {shift['median']} | "
        f"p90 {shift['p90']} | max {shift['max']}"
    )
    if anchor_disagreement:
        print(
            f"  note: in {anchor_disagreement} pairs the anchor differs from the "
            f"FN's own nearest GT neighbour"
        )

    print("\nDistance vs outcome for the TRULY BLENDED subset "
          f"(n={len(truly_blended)}):")
    for label in BIN_LABELS:
        stats = summary["distance_bins_truly_blended"].get(label)
        all_stats = summary["distance_bins_all_838"].get(label)
        if not stats or not all_stats:
            continue
        share = 100.0 * stats["n"] / all_stats["n"]
        print(
            f"  {label:8s}: {stats['n']:4d} truly blended of {all_stats['n']:4d} "
            f"pairs in bin ({share:5.1f}% stayed blended)"
        )

    print(f"\nSaved {csv_path}")
    print(f"Saved {output_dir / 'summary.json'}")
    print(f"Saved {len(viz_separated) + len(viz_blended)} visualizations to {viz_dir}")
    if unresolved:
        print(f"Unresolved pairs: {len(unresolved)}")


if __name__ == "__main__":
    main()
