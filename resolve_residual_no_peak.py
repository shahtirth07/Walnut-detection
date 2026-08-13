#!/usr/bin/env python3
"""
Resolve the residual no_peak labels left by the corrected blended_peak rerun.

classify_pair falls through to no_peak whenever no TP-side local maximum is found
within near_radius, regardless of how strong the FN response is. For the pairs
that land there, widen the TP-side search until a maximum appears and report the
category they would take, so the corrected breakdown has no ambiguous bucket.

Example:
  python resolve_residual_no_peak.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from diagnose_fn_raw_peaks import PINNED_BATCH_SIZE, Pair, Point, resolve_path
from rerun_blended_peak_corrected import load_cached_grid
from stride_test_blended_peaks import classify_stride4 as classify_with_separation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Widen the TP-side radius for residual no_peak pairs"
    )
    parser.add_argument(
        "--corrected_csv",
        default="Results/blended_peak_corrected/corrected_reclassification.csv",
    )
    parser.add_argument(
        "--cache_dir", default="Results/fn_peak_diagnosis_full/raw_score_cache"
    )
    parser.add_argument(
        "--output_csv",
        default="Results/blended_peak_corrected/residual_no_peak_resolved.csv",
    )
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=PINNED_BATCH_SIZE)
    parser.add_argument("--near_radius", type=float, default=12.0)
    parser.add_argument("--max_scan_radius", type=int, default=40)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--no_peak_threshold", type=float, default=0.10)
    args = parser.parse_args()

    corrected_csv = resolve_path(args.corrected_csv)
    cache_dir = resolve_path(args.cache_dir)
    output_csv = resolve_path(args.output_csv)

    with corrected_csv.open(newline="", encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    targets = [row for row in all_rows if row["corrected_category"] == "no_peak"]
    if not targets:
        raise SystemExit("No residual no_peak rows to resolve")

    grid_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    results: list[dict[str, object]] = []

    print(f"Resolving {len(targets)} residual no_peak pairs")
    print(f"TP-side radius scan: {args.near_radius:.0f} -> {args.max_scan_radius}px")

    for row in targets:
        stem = row["stem"]
        pair = Pair(
            stem,
            Point(int(row["fn_x"]), int(row["fn_y"])),
            Point(int(row["gt_tp_x"]), int(row["gt_tp_y"])),
            float(row["corrected_distance_px"]),
        )
        if stem not in grid_cache:
            cached = load_cached_grid(
                cache_dir, stem, args.patch_size, args.stride, args.batch_size
            )
            if cached is None:
                raise SystemExit(f"Missing cached grid for {stem}")
            grid_cache[stem] = cached
        x_centers, y_centers, scores = grid_cache[stem]

        resolved_radius = None
        resolved_category = "no_peak"
        for radius in range(int(args.near_radius), args.max_scan_radius + 1, 2):
            category, _, details = classify_with_separation(
                pair,
                x_centers,
                y_centers,
                scores,
                args.threshold,
                args.no_peak_threshold,
                float(radius),
            )
            if details["tp_peak_score"] is not None:
                resolved_radius = radius
                resolved_category = category
                break

        results.append(
            {
                "pair_id": int(row["pair_id"]),
                "stem": stem,
                "corrected_distance_px": float(row["corrected_distance_px"]),
                "corrected_distance_bin": row["corrected_distance_bin"],
                "fn_nearest_score": float(row["corrected_fn_nearest_score"]),
                "fn_peak_score": row["corrected_fn_peak_score"],
                "radius_where_tp_peak_appears": resolved_radius,
                "resolved_category": resolved_category,
            }
        )

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    counts = Counter(str(row["resolved_category"]) for row in results)
    radii = [
        row["radius_where_tp_peak_appears"]
        for row in results
        if row["radius_where_tp_peak_appears"] is not None
    ]

    # Fold the resolved labels back into the full 838 breakdown.
    resolved_by_id = {int(row["pair_id"]): str(row["resolved_category"]) for row in results}
    final = Counter(
        resolved_by_id.get(int(row["pair_id"]), row["corrected_category"])
        for row in all_rows
    )
    total = len(all_rows)

    summary = {
        "residual_no_peak_count": len(results),
        "resolved_categories": dict(counts),
        "tp_peak_radius_px": {
            "resolved": len(radii),
            "unresolved_within_max_scan": len(results) - len(radii),
            "median": float(np.median(radii)) if radii else None,
            "max": int(max(radii)) if radii else None,
        },
        "final_breakdown_of_838": {
            category: {"count": count, "percentage": round(100.0 * count / total, 2)}
            for category, count in final.most_common()
        },
        "output_csv": str(output_csv),
    }
    (output_csv.parent / "residual_no_peak_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nResolved categories:")
    for category, count in counts.most_common():
        print(f"  {category:16s}: {count}/{len(results)}")
    if radii:
        print(
            f"TP peak appears at radius: median {np.median(radii):.0f}px, "
            f"max {max(radii)}px"
        )

    print(f"\nFINAL breakdown of the original 838 blended_peak pairs (n={total}):")
    for category, count in final.most_common():
        print(f"  {category:16s}: {count:4d}  ({100.0 * count / total:5.1f}%)")
    original_total = 1218
    truly = final["blended_peak"]
    print(
        f"\nHeadline: {truly}/{original_total} = "
        f"{100.0 * truly / original_total:.1f}% of all eligible FN-TP pairs are "
        f"truly blended (was 68.8%)"
    )
    print(f"\nSaved {output_csv}")


if __name__ == "__main__":
    main()
