#!/usr/bin/env python3
"""
Sanity-check the blended_peak -> no_peak transitions from the stride=4 test.

For each pair that was blended_peak at stride=8 and no_peak at stride=4, test
three candidate explanations:
  1. borderline / collapsed raw score at the FN coordinate
  2. near_radius artifact (re-classify the stride=4 grid with near_radius=12)
  3. ROI boundary effect (FN closer than one patch_size to the ROI edge)

Reuses raw-score generation and peak logic from the existing scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from device_utils import add_device_argument, resolve_device
from diagnose_fn_raw_peaks import (
    PINNED_BATCH_SIZE,
    Pair,
    Point,
    classify_pair,
    find_image,
    nearest_grid_score,
    pin_numerics,
    resolve_path,
)
from stride_test_blended_peaks import classify_stride4, raw_patch_score_grid_roi
from walnut_detector import WalnutDetector


WORKSPACE = Path(__file__).resolve().parent


def optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explain blended_peak -> no_peak transitions at stride=4"
    )
    parser.add_argument(
        "--comparison_csv",
        default="Results/stride_test/blended_peak_stride_comparison.csv",
    )
    parser.add_argument(
        "--full_csv",
        default="Results/fn_peak_diagnosis_full/pair_diagnostics_all.csv",
    )
    parser.add_argument(
        "--coarse_cache_dir",
        default="Results/fn_peak_diagnosis_full/raw_score_cache",
    )
    parser.add_argument(
        "--viz_dir",
        default="Results/stride_test/visualizations",
    )
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument(
        "--model_path", default="models/R/walnut_classifier_best_precision.pth"
    )
    parser.add_argument(
        "--output_csv", default="Results/stride_test/no_peak_anomaly_check.csv"
    )
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--coarse_stride", type=int, default=8)
    parser.add_argument("--fine_stride", type=int, default=4)
    parser.add_argument("--fine_near_radius", type=float, default=6.0)
    parser.add_argument("--wide_near_radius", type=float, default=12.0)
    parser.add_argument("--max_scan_radius", type=int, default=28)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--no_peak_threshold", type=float, default=0.10)
    parser.add_argument("--borderline_high", type=float, default=0.10)
    parser.add_argument("--collapsed_max", type=float, default=0.02)
    parser.add_argument("--batch_size", type=int, default=PINNED_BATCH_SIZE)
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    pin_numerics()

    comparison_csv = resolve_path(args.comparison_csv)
    full_csv = resolve_path(args.full_csv)
    coarse_cache_dir = resolve_path(args.coarse_cache_dir)
    viz_dir = resolve_path(args.viz_dir)
    image_dir = resolve_path(args.image_dir)
    model_path = resolve_path(args.model_path)
    output_csv = resolve_path(args.output_csv)

    with comparison_csv.open(newline="", encoding="utf-8") as handle:
        comparison_rows = list(csv.DictReader(handle))
    targets = [
        row
        for row in comparison_rows
        if row["category_stride8"] == "blended_peak"
        and row["category_stride4"] == "no_peak"
    ]
    if not targets:
        raise SystemExit("No blended_peak -> no_peak pairs found")

    with full_csv.open(newline="", encoding="utf-8") as handle:
        full_by_id = {int(row["pair_id"]): row for row in csv.DictReader(handle)}

    viz_names = {path.name: path for path in viz_dir.glob("*.png")} if viz_dir.is_dir() else {}

    device = resolve_device(args.device)
    detector = WalnutDetector(
        model_path=str(model_path),
        patch_size=args.patch_size,
        stride=args.fine_stride,
        confidence_threshold=args.threshold,
        device=device,
        cluster_eps=10,
        nms_radius=6,
    )

    print("no_peak anomaly check")
    print(f"Comparison CSV: {comparison_csv}")
    print(f"Targets:        {len(targets)} pairs (blended_peak -> no_peak)")
    print(
        f"Radii:          fine={args.fine_near_radius}, "
        f"wide={args.wide_near_radius} (both on the stride={args.fine_stride} grid)"
    )
    print(f"ROI edge flag:  FN within {args.patch_size}px of ROI boundary")

    image_cache: dict[str, np.ndarray] = {}
    coarse_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    results: list[dict[str, object]] = []

    for row in targets:
        pair_id = int(row["pair_id"])
        stem = row["stem"]
        pair = Pair(
            stem,
            Point(int(row["fn_x"]), int(row["fn_y"])),
            Point(int(row["tp_x"]), int(row["tp_y"])),
            float(row["distance_px"]),
        )
        x0, y0 = int(row["roi_x0"]), int(row["roi_y0"])
        x1, y1 = int(row["roi_x1"]), int(row["roi_y1"])

        if stem not in image_cache:
            image_cache[stem] = cv2.imread(str(find_image(image_dir, stem)))
        image = image_cache[stem]

        # Stride=8 raw score at the same FN coordinate, from the existing cache.
        if stem not in coarse_cache:
            cache_path = coarse_cache_dir / (
                f"{stem}_p{args.patch_size}_s{args.coarse_stride}_"
                f"b{PINNED_BATCH_SIZE}_notf32.npz"
            )
            if cache_path.is_file():
                cached = np.load(cache_path)
                coarse_cache[stem] = (
                    cached["x_centers"],
                    cached["y_centers"],
                    cached["scores"],
                )
            else:
                detector.reconfigure(stride=args.coarse_stride)
                coarse_cache[stem] = raw_patch_score_grid_roi(
                    image, detector, args.batch_size, x0, y0, x1, y1
                )
                detector.reconfigure(stride=args.fine_stride)
        cx, cy, cscores = coarse_cache[stem]
        fn_score_stride8 = nearest_grid_score(pair.fn, cx, cy, cscores)

        # Recompute the stride=4 ROI grid used by the stride test.
        fx, fy, fscores = raw_patch_score_grid_roi(
            image, detector, args.batch_size, x0, y0, x1, y1
        )
        fn_score_stride4 = nearest_grid_score(pair.fn, fx, fy, fscores)

        category_fine, _, details_fine = classify_stride4(
            pair,
            fx,
            fy,
            fscores,
            args.threshold,
            args.no_peak_threshold,
            args.fine_near_radius,
        )
        category_wide, reason_wide, details_wide = classify_stride4(
            pair,
            fx,
            fy,
            fscores,
            args.threshold,
            args.no_peak_threshold,
            args.wide_near_radius,
        )

        # Smallest radius at which a TP-side local maximum appears, since the
        # blended_peak branch is gated on tp_peak (or a corridor peak) existing.
        min_radius_with_tp_peak = None
        min_radius_not_no_peak = None
        for radius in range(int(args.fine_near_radius), args.max_scan_radius + 1, 2):
            category_scan, _, details_scan = classify_stride4(
                pair,
                fx,
                fy,
                fscores,
                args.threshold,
                args.no_peak_threshold,
                float(radius),
            )
            if min_radius_with_tp_peak is None and details_scan["tp_peak_score"] is not None:
                min_radius_with_tp_peak = radius
            if min_radius_not_no_peak is None and category_scan != "no_peak":
                min_radius_not_no_peak = radius
            if min_radius_with_tp_peak is not None and min_radius_not_no_peak is not None:
                break

        reclassified = category_wide != category_fine
        distance_to_edge = min(
            pair.fn.x - x0,
            pair.fn.y - y0,
            (x1 - 1) - pair.fn.x,
            (y1 - 1) - pair.fn.y,
        )

        viz_match = next(
            (name for name in viz_names if name.startswith(f"pair_{pair_id:04d}_")),
            "",
        )

        borderline = args.collapsed_max <= fn_score_stride4 < args.borderline_high
        collapsed = fn_score_stride4 < args.collapsed_max
        edge_effect = distance_to_edge < args.patch_size
        strong_signal = fn_score_stride4 >= args.no_peak_threshold

        if reclassified or min_radius_not_no_peak is not None:
            explanation = "near_radius_artifact"
        elif collapsed:
            explanation = "score_collapse"
        elif borderline:
            explanation = "borderline_threshold"
        elif edge_effect:
            explanation = "roi_edge_effect"
        elif strong_signal:
            explanation = "unexplained_strong_signal"
        else:
            explanation = "unexplained"

        results.append(
            {
                "pair_id": pair_id,
                "stem": stem,
                "distance_px": round(pair.distance, 2),
                "fn_score_stride8": round(fn_score_stride8, 4),
                "fn_score_stride4": round(fn_score_stride4, 4),
                "fn_peak_score_stride4_r6": details_fine["fn_peak_score"],
                "tp_peak_score_stride4_r6": details_fine["tp_peak_score"],
                "fn_peak_score_stride4_r12": details_wide["fn_peak_score"],
                "tp_peak_score_stride4_r12": details_wide["tp_peak_score"],
                "near_radius12_would_reclassify_as": (
                    f"yes: {category_wide}" if reclassified else "no"
                ),
                "min_radius_with_tp_peak": min_radius_with_tp_peak,
                "min_radius_not_no_peak": min_radius_not_no_peak,
                "distance_to_roi_edge_px": int(distance_to_edge),
                "roi_edge_flag": edge_effect,
                "visualization": viz_match,
                "explanation": explanation,
            }
        )
        print(
            f"  pair {pair_id:4d}: s8={fn_score_stride8:.3f} s4={fn_score_stride4:.3f} "
            f"r12->{category_wide:14s} tp_peak@r>={str(min_radius_with_tp_peak):>4s} "
            f"edge={int(distance_to_edge):3d}px -> {explanation}"
        )

    fieldnames = list(results[0].keys())
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    total = len(results)
    counts = Counter(str(row["explanation"]) for row in results)
    reclass = sum(
        1 for row in results if str(row["near_radius12_would_reclassify_as"]) != "no"
    )
    edge_flagged = sum(1 for row in results if row["roi_edge_flag"])
    strong = sum(1 for row in results if float(row["fn_score_stride4"]) >= 0.10)
    dropped = sum(
        1
        for row in results
        if float(row["fn_score_stride4"]) < float(row["fn_score_stride8"]) - 0.10
    )
    missing_tp_peak = sum(
        1 for row in results if row["tp_peak_score_stride4_r6"] is None
    )

    summary = {
        "targets": total,
        "explanation_counts": dict(counts),
        "near_radius12_reclassified": reclass,
        "roi_edge_flagged": edge_flagged,
        "fn_score_stride4_at_or_above_no_peak_threshold": strong,
        "fn_score_dropped_more_than_0.10_vs_stride8": dropped,
        "missing_tp_peak_at_r6": missing_tp_peak,
        "min_radius_with_tp_peak": {
            str(row["pair_id"]): row["min_radius_with_tp_peak"] for row in results
        },
        "output_csv": str(output_csv),
    }
    (output_csv.parent / "no_peak_anomaly_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 64)
    print(f"NO_PEAK ANOMALY SUMMARY  (n={total})")
    print("=" * 64)
    for explanation, count in counts.most_common():
        print(f"{explanation:28s}: {count}/{total} ({100.0 * count / total:.1f}%)")
    print(f"\nnear_radius=12 reclassifies:   {reclass}/{total}")
    print(f"ROI-edge flagged:              {edge_flagged}/{total}")
    print(f"FN score s4 >= 0.10:           {strong}/{total}")
    print(f"FN score dropped >0.10 vs s8:  {dropped}/{total}")
    print(f"No TP peak at r=6:             {missing_tp_peak}/{total}")
    print(f"\nSaved {output_csv}")


if __name__ == "__main__":
    main()
