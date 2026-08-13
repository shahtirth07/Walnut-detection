#!/usr/bin/env python3
"""
Test whether blended_peak FNs separate under a finer sliding-window stride.

Reuses raw-score generation and classify_pair logic from diagnose_fn_raw_peaks.py.
Only the local ROI around each FN-TP pair is rescored at stride=4.

near_radius scaling:
  stride=8 used near_radius=12 (~1.5 grid steps).
  Default for stride=4 is near_radius=6 (same ~1.5 grid steps). Configurable.

Example:
  python stride_test_blended_peaks.py --device auto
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
import torch
from tqdm import tqdm

from device_utils import add_device_argument, resolve_device
from diagnose_fn_raw_peaks import (
    PINNED_BATCH_SIZE,
    Point,
    Pair,
    classify_pair,
    crop_bounds,
    find_image,
    format_score,
    pin_numerics,
    resolve_path,
)
from walnut_detector import WalnutDetector


WORKSPACE = Path(__file__).resolve().parent
DISTANCE_BINS = (
    (0.0, 7.0, "0-7px"),
    (7.0, 14.0, "7-14px"),
    (14.0, 21.0, "14-21px"),
    (21.0, 28.0001, "21-28px"),
)


def raw_patch_score_grid_roi(
    image: np.ndarray,
    detector: WalnutDetector,
    batch_size: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Raw softmax walnut scores for patches whose centers fall in [x0,x1) x [y0,y1).

    Same preprocessing/model path as diagnose_fn_raw_peaks.raw_patch_score_grid,
    restricted to a local ROI so whole-image rescoring is unnecessary.
    """
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]
    patch_size = detector.patch_size
    stride = detector.stride
    half = patch_size // 2

    # Patch top-lefts whose centers land inside the ROI and stay in-bounds.
    x_start_min = max(0, int(math.ceil((x0 - half) / stride) * stride))
    y_start_min = max(0, int(math.ceil((y0 - half) / stride) * stride))
    x_start_max = min(width - patch_size, int(math.floor((x1 - 1 - half) / stride) * stride))
    y_start_max = min(height - patch_size, int(math.floor((y1 - 1 - half) / stride) * stride))

    if x_start_max < x_start_min or y_start_max < y_start_min:
        raise ValueError(f"Empty ROI patch grid for bounds {(x0, y0, x1, y1)}")

    x_starts = np.arange(x_start_min, x_start_max + 1, stride, dtype=np.int32)
    y_starts = np.arange(y_start_min, y_start_max + 1, stride, dtype=np.int32)
    x_centers = x_starts + half
    y_centers = y_starts + half
    scores = np.empty((len(y_starts), len(x_starts)), dtype=np.float32)

    indexed: list[tuple[int, int, np.ndarray]] = []
    for row, y in enumerate(y_starts):
        for column, x in enumerate(x_starts):
            indexed.append((row, column, image_rgb[y : y + patch_size, x : x + patch_size]))

    for start in range(0, len(indexed), batch_size):
        batch = indexed[start : start + batch_size]
        tensors = torch.stack([detector.transform(item[2]) for item in batch]).to(
            detector.device
        )
        with torch.inference_mode():
            probabilities = torch.softmax(detector.model(tensors), dim=1)[:, 1]
        batch_scores = probabilities.detach().cpu().numpy()
        for (row, column, _), score in zip(batch, batch_scores):
            scores[row, column] = float(score)

    return x_centers, y_centers, scores


def load_blended_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["category"] == "blended_peak"]
    return rows


def distance_bin(distance: float) -> str:
    for lo, hi, label in DISTANCE_BINS:
        if lo <= distance < hi:
            return label
    return "other"


def sample_by_distance(
    rows: list[dict[str, str]],
    sample_size: int,
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    by_bin: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_bin[distance_bin(float(row["distance_px"]))].append(row)

    labels = [label for _, _, label in DISTANCE_BINS if by_bin[label]]
    if not labels:
        raise SystemExit("No blended_peak rows available to sample")

    # Even allocation across bins, leftover by remaining pool size.
    base = sample_size // len(labels)
    quotas = {label: min(len(by_bin[label]), base) for label in labels}
    remaining = sample_size - sum(quotas.values())
    while remaining > 0:
        candidates = [label for label in labels if quotas[label] < len(by_bin[label])]
        if not candidates:
            break
        label = max(candidates, key=lambda item: len(by_bin[item]) - quotas[item])
        quotas[label] += 1
        remaining -= 1

    sampled: list[dict[str, str]] = []
    for label in labels:
        pool = list(by_bin[label])
        rng.shuffle(pool)
        sampled.extend(pool[: quotas[label]])
    sampled.sort(key=lambda row: int(row["pair_id"]))
    return sampled


def classify_stride4(
    pair: Pair,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    no_peak_threshold: float,
    near_radius: float,
) -> tuple[str, str, dict[str, object]]:
    """Same classify_pair rules, with now_separated when two distinct maxima appear."""
    category, reason, details = classify_pair(
        pair,
        x_centers,
        y_centers,
        scores,
        threshold,
        no_peak_threshold,
        near_radius,
    )
    fn_peak = details["fn_peak"]
    tp_peak = details["tp_peak"]
    distinct = (
        fn_peak is not None
        and tp_peak is not None
        and fn_peak != tp_peak
    )
    if distinct:
        return (
            "now_separated",
            "two distinct raw-grid maxima near FN and TP at finer stride",
            details,
        )
    return category, reason, details


def side_by_side_viz(
    row: dict[str, object],
    image: np.ndarray,
    grids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    window_size: int,
    output_path: Path,
) -> None:
    pair = Pair(
        str(row["stem"]),
        Point(int(row["fn_x"]), int(row["fn_y"])),
        Point(int(row["tp_x"]), int(row["tp_y"])),
        float(row["distance_px"]),
    )
    x0, y0, x1, y1 = crop_bounds(pair, image.shape, window_size)
    rgb_crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

    figure, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    panels = [
        ("stride8", axes[0, 0], axes[0, 1], "stride=8 (baseline)"),
        ("stride4", axes[1, 0], axes[1, 1], "stride=4 (finer)"),
    ]
    for key, ax_img, ax_grid, title in panels:
        x_centers, y_centers, scores = grids[key]
        x_mask = (x_centers >= x0) & (x_centers < x1)
        y_mask = (y_centers >= y0) & (y_centers < y1)
        crop_scores = scores[np.ix_(y_mask, x_mask)]
        extent = [0, x1 - x0, y1 - y0, 0]

        ax_img.imshow(rgb_crop)
        heat = ax_img.imshow(
            crop_scores,
            cmap="turbo",
            alpha=0.62,
            vmin=0.0,
            vmax=1.0,
            extent=extent,
            interpolation="bilinear",
        )
        ax_img.set_title(f"{title} heatmap")
        figure.colorbar(heat, ax=ax_img, fraction=0.046, pad=0.04)

        grid = ax_grid.imshow(
            crop_scores,
            cmap="turbo",
            vmin=0.0,
            vmax=1.0,
            extent=extent,
            interpolation="nearest",
        )
        ax_grid.set_title(f"{title} score grid")
        figure.colorbar(grid, ax=ax_grid, fraction=0.046, pad=0.04)

        for axis in (ax_img, ax_grid):
            axis.scatter(
                pair.fn.x - x0,
                pair.fn.y - y0,
                marker="x",
                s=120,
                linewidths=2.5,
                c="yellow",
                zorder=10,
            )
            axis.scatter(
                pair.tp.x - x0,
                pair.tp.y - y0,
                marker="o",
                s=100,
                facecolors="none",
                edgecolors="cyan",
                linewidths=2.5,
                zorder=10,
            )
            axis.set_xlim(0, x1 - x0)
            axis.set_ylim(y1 - y0, 0)
            axis.set_axis_off()

    figure.suptitle(
        f"pair {row['pair_id']} | d={float(row['distance_px']):.1f}px | "
        f"s8={row['category_stride8']} -> s4={row['category_stride4']}\n"
        f"FN peak s4={format_score(row.get('fn_peak_score_s4'))} | "
        f"TP peak s4={format_score(row.get('tp_peak_score_s4'))}",
        fontsize=11,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def pick_viz_rows(results: list[dict[str, object]], n: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    separated = [row for row in results if row["category_stride4"] == "now_separated"]
    stayed = [row for row in results if row["category_stride4"] == "blended_peak"]
    other = [
        row
        for row in results
        if row["category_stride4"] not in {"now_separated", "blended_peak"}
    ]
    target_sep = min(len(separated), max(3, n // 2))
    target_stay = min(len(stayed), max(3, n - target_sep - min(2, len(other))))
    target_other = min(len(other), n - target_sep - target_stay)

    chosen: list[dict[str, object]] = []
    for pool, count in (
        (separated, target_sep),
        (stayed, target_stay),
        (other, target_other),
    ):
        pool = list(pool)
        rng.shuffle(pool)
        chosen.extend(pool[:count])

    # Fill remaining slots if any.
    leftover = [row for row in results if row not in chosen]
    rng.shuffle(leftover)
    chosen.extend(leftover[: max(0, n - len(chosen))])
    chosen.sort(key=lambda row: int(row["pair_id"]))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare blended_peak pairs at stride=8 vs local stride=4"
    )
    parser.add_argument(
        "--diagnostics_csv",
        default="Results/fn_peak_diagnosis_full/pair_diagnostics_all.csv",
    )
    parser.add_argument(
        "--image_dir",
        default=r"C:\Users\ksharma12\Desktop\quad",
    )
    parser.add_argument(
        "--model_path",
        default="models/R/walnut_classifier_best_precision.pth",
    )
    parser.add_argument("--output_dir", default="Results/stride_test")
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--coarse_stride", type=int, default=8)
    parser.add_argument("--fine_stride", type=int, default=4)
    parser.add_argument("--coarse_near_radius", type=float, default=12.0)
    parser.add_argument(
        "--fine_near_radius",
        type=float,
        default=None,
        help="Default: coarse_near_radius * (fine_stride/coarse_stride) = 6.0",
    )
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--no_peak_threshold", type=float, default=0.10)
    parser.add_argument("--window_size", type=int, default=96)
    parser.add_argument("--sample_size", type=int, default=45)
    parser.add_argument("--viz_count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=PINNED_BATCH_SIZE)
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    fine_near_radius = (
        args.fine_near_radius
        if args.fine_near_radius is not None
        else args.coarse_near_radius * (args.fine_stride / args.coarse_stride)
    )

    numeric_info = pin_numerics()
    diagnostics_csv = resolve_path(args.diagnostics_csv)
    image_dir = resolve_path(args.image_dir)
    model_path = resolve_path(args.model_path)
    output_dir = resolve_path(args.output_dir)
    viz_dir = output_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    blended = load_blended_rows(diagnostics_csv)
    sampled = sample_by_distance(blended, args.sample_size, args.seed)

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

    print("Blended-peak stride separation test")
    print(f"Source CSV:     {diagnostics_csv}")
    print(f"Blended rows:   {len(blended)}")
    print(f"Sampled:        {len(sampled)} (distance-stratified)")
    print(
        f"Fine grid:      patch={args.patch_size}, stride={args.fine_stride}, "
        f"near_radius={fine_near_radius:.1f} "
        f"(scaled from {args.coarse_near_radius} at stride={args.coarse_stride})"
    )
    print(f"ROI window:     {args.window_size}px local only")
    print(f"Numeric pin:    {numeric_info}")
    print(f"Output:         {output_dir}")

    bin_counts = Counter(distance_bin(float(row["distance_px"])) for row in sampled)
    print(f"Sample bins:    {dict(bin_counts)}")

    # Cache full images and optional coarse grids from the prior diagnosis cache.
    coarse_cache_dir = (
        WORKSPACE / "Results" / "fn_peak_diagnosis_full" / "raw_score_cache"
    )
    image_cache: dict[str, np.ndarray] = {}
    coarse_grid_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    results: list[dict[str, object]] = []

    for index, row in enumerate(tqdm(sampled, desc="Stride-4 ROI scoring"), start=1):
        stem = row["stem"]
        pair = Pair(
            stem,
            Point(int(row["fn_x"]), int(row["fn_y"])),
            Point(int(row["tp_x"]), int(row["tp_y"])),
            float(row["distance_px"]),
        )

        if stem not in image_cache:
            image_path = find_image(image_dir, stem)
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load {image_path}")
            image_cache[stem] = image
        image = image_cache[stem]

        x0, y0, x1, y1 = crop_bounds(pair, image.shape, args.window_size)
        x_centers, y_centers, scores = raw_patch_score_grid_roi(
            image,
            detector,
            args.batch_size,
            x0,
            y0,
            x1,
            y1,
        )
        category4, reason4, details4 = classify_stride4(
            pair,
            x_centers,
            y_centers,
            scores,
            args.threshold,
            args.no_peak_threshold,
            fine_near_radius,
        )

        # Optionally load stride-8 grid for visualization from existing cache.
        if stem not in coarse_grid_cache:
            cache_name = (
                f"{stem}_p{args.patch_size}_s{args.coarse_stride}_"
                f"b{PINNED_BATCH_SIZE}_notf32.npz"
            )
            cache_path = coarse_cache_dir / cache_name
            if cache_path.is_file():
                cached = np.load(cache_path)
                coarse_grid_cache[stem] = (
                    cached["x_centers"],
                    cached["y_centers"],
                    cached["scores"],
                )

        changed = category4 != "blended_peak"
        results.append(
            {
                "pair_id": int(row["pair_id"]),
                "stem": stem,
                "fn_x": int(row["fn_x"]),
                "fn_y": int(row["fn_y"]),
                "tp_x": int(row["tp_x"]),
                "tp_y": int(row["tp_y"]),
                "distance_px": float(row["distance_px"]),
                "distance_bin": distance_bin(float(row["distance_px"])),
                "category_stride8": "blended_peak",
                "category_stride4": category4,
                "changed": changed,
                "now_separated": category4 == "now_separated",
                "reason_stride4": reason4,
                "fn_nearest_score_s4": float(details4["fn_nearest_score"]),
                "fn_peak_score_s4": details4["fn_peak_score"],
                "tp_peak_score_s4": details4["tp_peak_score"],
                "shared_peak_score_s4": details4["shared_peak_score"],
                "fine_near_radius": fine_near_radius,
                "roi_x0": x0,
                "roi_y0": y0,
                "roi_x1": x1,
                "roi_y1": y1,
                "_scores_s4": (x_centers, y_centers, scores),
            }
        )

    # Write comparison CSV (without in-memory arrays).
    csv_path = output_dir / "blended_peak_stride_comparison.csv"
    fieldnames = [
        "pair_id",
        "stem",
        "fn_x",
        "fn_y",
        "tp_x",
        "tp_y",
        "distance_px",
        "distance_bin",
        "category_stride8",
        "category_stride4",
        "changed",
        "now_separated",
        "reason_stride4",
        "fn_nearest_score_s4",
        "fn_peak_score_s4",
        "tp_peak_score_s4",
        "shared_peak_score_s4",
        "fine_near_radius",
        "roi_x0",
        "roi_y0",
        "roi_x1",
        "roi_y1",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in fieldnames})

    total = len(results)
    cat_counts = Counter(str(row["category_stride4"]) for row in results)
    separated = sum(1 for row in results if row["now_separated"])
    stayed = sum(1 for row in results if row["category_stride4"] == "blended_peak")

    by_bin: dict[str, dict[str, int]] = {}
    for label in [item[2] for item in DISTANCE_BINS]:
        subset = [row for row in results if row["distance_bin"] == label]
        if not subset:
            continue
        by_bin[label] = {
            "n": len(subset),
            "now_separated": sum(1 for row in subset if row["now_separated"]),
            "stayed_blended": sum(
                1 for row in subset if row["category_stride4"] == "blended_peak"
            ),
            "other": sum(
                1
                for row in subset
                if row["category_stride4"] not in {"now_separated", "blended_peak"}
            ),
        }

    # Visualizations
    viz_rows = pick_viz_rows(results, args.viz_count, args.seed + 1)
    for row in viz_rows:
        stem = str(row["stem"])
        image = image_cache[stem]
        if stem not in coarse_grid_cache:
            # Fallback: generate a coarse ROI if full-image cache is missing.
            detector.reconfigure(stride=args.coarse_stride)
            x0, y0, x1, y1 = int(row["roi_x0"]), int(row["roi_y0"]), int(row["roi_x1"]), int(row["roi_y1"])
            coarse_grid_cache[stem] = raw_patch_score_grid_roi(
                image, detector, args.batch_size, x0, y0, x1, y1
            )
            detector.reconfigure(stride=args.fine_stride)

        grids = {
            "stride8": coarse_grid_cache[stem],
            "stride4": row["_scores_s4"],  # type: ignore[assignment]
        }
        out = viz_dir / (
            f"pair_{int(row['pair_id']):04d}_{stem}_"
            f"s8-blended_s4-{row['category_stride4']}.png"
        )
        side_by_side_viz(row, image, grids, args.window_size, out)
        row["visualization"] = str(out)
        print(f"  viz pair {row['pair_id']}: {out.name}")

    summary = {
        "source_csv": str(diagnostics_csv),
        "sample_size": total,
        "fine_stride": args.fine_stride,
        "coarse_stride": args.coarse_stride,
        "fine_near_radius": fine_near_radius,
        "coarse_near_radius": args.coarse_near_radius,
        "near_radius_scaling": (
            f"{args.coarse_near_radius} * ({args.fine_stride}/{args.coarse_stride}) "
            f"= {fine_near_radius}"
        ),
        "numeric_pinning": numeric_info,
        "category_stride4_counts": dict(cat_counts),
        "now_separated_count": separated,
        "now_separated_percentage": 100.0 * separated / total if total else 0.0,
        "stayed_blended_count": stayed,
        "stayed_blended_percentage": 100.0 * stayed / total if total else 0.0,
        "by_distance_bin": {
            label: {
                **stats,
                "now_separated_percentage": (
                    100.0 * stats["now_separated"] / stats["n"] if stats["n"] else 0.0
                ),
            }
            for label, stats in by_bin.items()
        },
        "viz_pair_ids": [int(row["pair_id"]) for row in viz_rows],
        "comparison_csv": str(csv_path),
        "visualization_dir": str(viz_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"STRIDE TEST SUMMARY  (n={total} blended_peak pairs)")
    print("=" * 64)
    print(
        f"now_separated at stride={args.fine_stride}: "
        f"{separated}/{total} ({100.0 * separated / total:.1f}%)"
    )
    print(
        f"stayed blended_peak:          "
        f"{stayed}/{total} ({100.0 * stayed / total:.1f}%)"
    )
    print("Other stride-4 categories:")
    for category, count in sorted(cat_counts.items()):
        if category in {"now_separated", "blended_peak"}:
            continue
        print(f"  {category:14s}: {count}/{total} ({100.0 * count / total:.1f}%)")

    print("\nBy FN-TP distance bin:")
    for _, _, label in DISTANCE_BINS:
        if label not in by_bin:
            continue
        stats = by_bin[label]
        pct = 100.0 * stats["now_separated"] / stats["n"]
        print(
            f"  {label:8s}: now_separated {stats['now_separated']}/{stats['n']} "
            f"({pct:.1f}%), stayed_blended {stats['stayed_blended']}, "
            f"other {stats['other']}"
        )

    print(f"\nSaved {csv_path}")
    print(f"Saved {output_dir / 'summary.json'}")
    print(f"Saved {len(viz_rows)} visualizations under {viz_dir}")


if __name__ == "__main__":
    main()
