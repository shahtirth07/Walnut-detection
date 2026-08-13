#!/usr/bin/env python3
"""Compare original vs gap-finetuned raw peaks on the same 778 test pairs.

Uses ground-truth anchors and a corrected category rule that does not require
a TP-side peak merely to avoid falling through to no_peak.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from diagnose_fn_raw_peaks import (
    PINNED_BATCH_SIZE,
    Pair,
    Point,
    corridor_peaks,
    find_image,
    highest,
    load_or_generate_scores,
    local_maxima,
    nearest_grid_score,
    pin_numerics,
    points_near,
    resolve_path,
)
from device_utils import add_device_argument, resolve_device
from walnut_detector import WalnutDetector


def optional_float(value: str) -> float | None:
    return None if value == "" else float(value)


def load_original_truly_blended(
    corrected_csv: Path, residual_csv: Path
) -> list[dict[str, str]]:
    with corrected_csv.open(newline="", encoding="utf-8") as handle:
        corrected = list(csv.DictReader(handle))
    with residual_csv.open(newline="", encoding="utf-8") as handle:
        residual = list(csv.DictReader(handle))
    residual_blended = {
        int(row["pair_id"])
        for row in residual
        if row["resolved_category"] == "blended_peak"
    }
    return [
        row
        for row in corrected
        if row["corrected_category"] == "blended_peak"
        or int(row["pair_id"]) in residual_blended
    ]


def classify_corrected(
    pair: Pair,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    no_peak_threshold: float,
    near_radius: float,
) -> tuple[str, dict[str, float | None]]:
    """Ground-truth-anchored categories without the old TP-gating bug."""
    peaks = local_maxima(scores)
    fn_peak = highest(
        points_near(x_centers, y_centers, peaks, pair.fn, near_radius), scores
    )
    tp_peak = highest(
        points_near(x_centers, y_centers, peaks, pair.tp, near_radius), scores
    )
    shared_peak = highest(
        corridor_peaks(
            x_centers,
            y_centers,
            peaks,
            pair,
            perpendicular_radius=near_radius,
            minimum_score=no_peak_threshold,
            scores=scores,
        ),
        scores,
    )
    fn_nearest = nearest_grid_score(pair.fn, x_centers, y_centers, scores)
    fn_peak_score = float(scores[fn_peak]) if fn_peak is not None else None
    tp_peak_score = float(scores[tp_peak]) if tp_peak is not None else None
    shared_peak_score = float(scores[shared_peak]) if shared_peak is not None else None
    distinct = fn_peak is not None and tp_peak is not None and fn_peak != tp_peak

    if distinct and fn_peak_score is not None and fn_peak_score >= threshold:
        category = "now_separated"
    elif distinct and fn_peak_score is not None and fn_peak_score >= no_peak_threshold:
        category = "weak_peak"
    else:
        meaningful_fn = max(
            fn_nearest,
            fn_peak_score if fn_peak_score is not None else 0.0,
        )
        category = "blended_peak" if meaningful_fn >= no_peak_threshold else "no_peak"

    return category, {
        "fn_nearest_score": fn_nearest,
        "fn_peak_score": fn_peak_score,
        "tp_peak_score": tp_peak_score,
        "shared_peak_score": shared_peak_score,
    }


def distance_bin(distance: float) -> str:
    if 0 <= distance < 7:
        return "0-7px"
    if 7 <= distance < 14:
        return "7-14px"
    if 14 <= distance < 21:
        return "14-21px"
    if 21 <= distance <= 28:
        return "21-28px"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned peaks on 778 pairs")
    parser.add_argument(
        "--corrected_csv",
        default="Results/blended_peak_corrected/corrected_reclassification.csv",
    )
    parser.add_argument(
        "--residual_csv",
        default="Results/blended_peak_corrected/residual_no_peak_resolved.csv",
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
        "--model_path", default="models/R/walnut_classifier_gapfinetune_v1.pth"
    )
    parser.add_argument(
        "--output_dir", default="Results/gap_finetune/pair_diagnostic"
    )
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--no_peak_threshold", type=float, default=0.1)
    parser.add_argument("--near_radius", type=float, default=12.0)
    parser.add_argument("--batch_size", type=int, default=PINNED_BATCH_SIZE)
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    pin_numerics()
    corrected_csv = resolve_path(args.corrected_csv)
    residual_csv = resolve_path(args.residual_csv)
    original_cache = resolve_path(args.original_cache)
    finetuned_cache = resolve_path(args.finetuned_cache)
    image_dir = resolve_path(args.image_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    finetuned_cache.mkdir(parents=True, exist_ok=True)

    rows = load_original_truly_blended(corrected_csv, residual_csv)
    if len(rows) != 778:
        raise SystemExit(f"Expected 778 original truly-blended pairs, found {len(rows)}")

    device = resolve_device(args.device)
    detector = WalnutDetector(
        model_path=str(resolve_path(args.model_path)),
        patch_size=args.patch_size,
        stride=args.stride,
        confidence_threshold=args.threshold,
        device=device,
        cluster_eps=10,
        nms_radius=6,
    )

    by_stem: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_stem[row["stem"]].append(row)

    results: list[dict[str, object]] = []
    for stem, stem_rows in tqdm(by_stem.items(), desc="Test image raw grids", unit="image"):
        original_path = original_cache / (
            f"{stem}_p{args.patch_size}_s{args.stride}_"
            f"b{args.batch_size}_notf32.npz"
        )
        if not original_path.is_file():
            raise FileNotFoundError(f"Missing original raw-score cache: {original_path}")
        original = np.load(original_path)
        original_grid = (
            original["x_centers"],
            original["y_centers"],
            original["scores"],
        )

        _, fine_x, fine_y, fine_scores = load_or_generate_scores(
            stem,
            image_dir,
            finetuned_cache,
            detector,
            args.batch_size,
        )
        fine_grid = (fine_x, fine_y, fine_scores)

        for row in stem_rows:
            pair = Pair(
                stem,
                Point(int(row["fn_x"]), int(row["fn_y"])),
                Point(int(row["gt_tp_x"]), int(row["gt_tp_y"])),
                float(row["corrected_distance_px"]),
            )
            original_category, original_details = classify_corrected(
                pair,
                *original_grid,
                args.threshold,
                args.no_peak_threshold,
                args.near_radius,
            )
            fine_category, fine_details = classify_corrected(
                pair,
                *fine_grid,
                args.threshold,
                args.no_peak_threshold,
                args.near_radius,
            )
            results.append(
                {
                    "pair_id": int(row["pair_id"]),
                    "stem": stem,
                    "fn_x": pair.fn.x,
                    "fn_y": pair.fn.y,
                    "gt_tp_x": pair.tp.x,
                    "gt_tp_y": pair.tp.y,
                    "distance_px": pair.distance,
                    "distance_bin": distance_bin(pair.distance),
                    "original_category_recomputed": original_category,
                    "finetuned_category": fine_category,
                    "changed": fine_category != original_category,
                    "original_fn_nearest_score": original_details["fn_nearest_score"],
                    "finetuned_fn_nearest_score": fine_details["fn_nearest_score"],
                    "original_fn_peak_score": original_details["fn_peak_score"],
                    "finetuned_fn_peak_score": fine_details["fn_peak_score"],
                    "original_tp_peak_score": original_details["tp_peak_score"],
                    "finetuned_tp_peak_score": fine_details["tp_peak_score"],
                }
            )

    csv_path = output_dir / "original_778_pair_reclassification.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    transitions = Counter(
        f"{row['original_category_recomputed']}->{row['finetuned_category']}"
        for row in results
    )
    original_counts = Counter(str(row["original_category_recomputed"]) for row in results)
    fine_counts = Counter(str(row["finetuned_category"]) for row in results)
    by_distance: dict[str, dict[str, object]] = {}
    for label in ("0-7px", "7-14px", "14-21px", "21-28px", "other"):
        subset = [row for row in results if row["distance_bin"] == label]
        if not subset:
            continue
        counts = Counter(str(row["finetuned_category"]) for row in subset)
        by_distance[label] = {
            "n": len(subset),
            "categories": dict(counts),
            "now_separated_percentage": 100.0 * counts["now_separated"] / len(subset),
        }

    summary = {
        "pair_count": len(results),
        "configuration": {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "threshold": args.threshold,
            "near_radius": args.near_radius,
            "ground_truth_anchored": True,
            "no_peak_tp_gating_bug_removed": True,
        },
        "original_recomputed_categories": dict(original_counts),
        "finetuned_categories": dict(fine_counts),
        "transitions": {
            key: {
                "count": count,
                "percentage": 100.0 * count / len(results),
            }
            for key, count in transitions.most_common()
        },
        "by_distance": by_distance,
        "output_csv": str(csv_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("ORIGINAL 778 TEST-PAIR RECLASSIFICATION")
    print("=" * 70)
    print(f"Original recomputed: {dict(original_counts)}")
    print(f"Fine-tuned:          {dict(fine_counts)}")
    print("Transitions:")
    for transition, count in transitions.most_common():
        print(
            f"  {transition:34s}: {count:4d}/{len(results)} "
            f"({100.0 * count / len(results):5.1f}%)"
        )
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
