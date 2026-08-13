#!/usr/bin/env python3
"""
Mine close GT walnut pairs from the TRAINING split and preview midpoint patches.

Patch size is fixed at 32 (native training input of the current checkpoint).
Does not build the full fine-tuning set or start training.

Example:
  python preview_train_gap_midpoints.py --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from device_utils import add_device_argument, resolve_device
from diagnose_fn_raw_peaks import (
    PINNED_BATCH_SIZE,
    find_image,
    load_annotation_points,
    pin_numerics,
    resolve_path,
)
from stride_test_blended_peaks import DISTANCE_BINS, raw_patch_score_grid_roi
from walnut_detector import WalnutDetector


@dataclass(frozen=True)
class ClosePair:
    stem: str
    x1: int
    y1: int
    x2: int
    y2: int
    distance_px: float

    @property
    def key(self) -> tuple[object, ...]:
        a = (self.x1, self.y1)
        b = (self.x2, self.y2)
        first, second = sorted((a, b))
        return self.stem, first, second

    @property
    def midpoint(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0


def distance_bin(distance: float) -> str:
    for lo, hi, label in DISTANCE_BINS:
        if lo <= distance < hi:
            return label
    if 0 <= distance < 8:
        return "0-8px"
    return "other"


def mine_close_pairs(
    stems: list[str],
    annotation_dir: Path,
    min_distance: float,
    max_distance: float,
) -> list[ClosePair]:
    pairs: list[ClosePair] = []
    for stem in stems:
        points = sorted(load_annotation_points(annotation_dir / f"{stem}.txt"))
        for i, (x1, y1) in enumerate(points):
            for x2, y2 in points[i + 1 :]:
                distance = math.hypot(x2 - x1, y2 - y1)
                if min_distance <= distance <= max_distance:
                    pairs.append(
                        ClosePair(stem, x1, y1, x2, y2, float(distance))
                    )
    # Deduplicate exact duplicate keys (should already be unique).
    unique: dict[tuple[object, ...], ClosePair] = {}
    for pair in pairs:
        unique[pair.key] = pair
    return sorted(
        unique.values(),
        key=lambda pair: (pair.stem, pair.distance_px, pair.x1, pair.y1),
    )


def centered_crop(
    image: np.ndarray, center_x: float, center_y: float, size: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    if width < size or height < size:
        raise ValueError(f"Image too small for {size}px crop: {width}x{height}")
    x0 = int(round(center_x - size / 2))
    y0 = int(round(center_y - size / 2))
    x0 = max(0, min(x0, width - size))
    y0 = max(0, min(y0, height - size))
    return image[y0 : y0 + size, x0 : x0 + size].copy(), (x0, y0, x0 + size, y0 + size)


def select_preview_pairs(
    pairs: list[ClosePair], count: int, seed: int
) -> list[ClosePair]:
    """Distance-stratified sample, prefer spreading across stems."""
    rng = random.Random(seed)
    by_bin: dict[str, list[ClosePair]] = defaultdict(list)
    for pair in pairs:
        by_bin[distance_bin(pair.distance_px)].append(pair)

    preferred = [label for _, _, label in DISTANCE_BINS if by_bin[label]]
    if not preferred:
        preferred = [label for label in by_bin if by_bin[label]]

    quotas = {label: 0 for label in preferred}
    remaining = min(count, len(pairs))
    while remaining > 0:
        progressed = False
        for label in preferred:
            if remaining == 0:
                break
            if quotas[label] < len(by_bin[label]):
                quotas[label] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    selected: list[ClosePair] = []
    used_stems: set[str] = set()
    for label in preferred:
        pool = list(by_bin[label])
        rng.shuffle(pool)
        pool.sort(key=lambda pair: pair.stem in used_stems)
        take = pool[: quotas[label]]
        selected.extend(take)
        used_stems.update(pair.stem for pair in take)

    selected.sort(key=lambda pair: (pair.distance_px, pair.stem, pair.x1))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview train-split midpoint hard examples for ranking fine-tune"
    )
    parser.add_argument(
        "--split_file", default="output/dataset_quad_R/split.json"
    )
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument(
        "--annotation_dir", default=r"C:\Users\ksharma12\Desktop\quad\annotations"
    )
    parser.add_argument(
        "--model_path", default="models/R/walnut_classifier_best_precision.pth"
    )
    parser.add_argument(
        "--output_dir", default="Results/gap_finetune_preview_train"
    )
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--context_size", type=int, default=96)
    parser.add_argument("--min_distance", type=float, default=8.0)
    parser.add_argument("--max_distance", type=float, default=28.0)
    parser.add_argument("--preview_count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heatmap_stride", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=PINNED_BATCH_SIZE)
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    pin_numerics()
    split = json.loads(resolve_path(args.split_file).read_text(encoding="utf-8"))
    train_stems = list(split["train"])
    image_dir = resolve_path(args.image_dir)
    annotation_dir = resolve_path(args.annotation_dir)
    output_dir = resolve_path(args.output_dir)
    patch_dir = output_dir / "midpoint_patches_32px"
    output_dir.mkdir(parents=True, exist_ok=True)
    patch_dir.mkdir(parents=True, exist_ok=True)

    pairs = mine_close_pairs(
        train_stems, annotation_dir, args.min_distance, args.max_distance
    )
    bin_counts = Counter(distance_bin(pair.distance_px) for pair in pairs)
    stems_with_pairs = len({pair.stem for pair in pairs})

    print("=" * 64)
    print("TRAIN-SPLIT CLOSE PAIR MINING")
    print("=" * 64)
    print(f"Train images:     {len(train_stems)}")
    print(f"Distance range:   {args.min_distance:g}-{args.max_distance:g}px")
    print(f"Patch size:       {args.patch_size} (native training input)")
    print(f"Close pairs:      {len(pairs)} unique undirected pairs")
    print(f"Images with pair: {stems_with_pairs}/{len(train_stems)}")
    print("By distance bin:")
    for label in [lab for _, _, lab in DISTANCE_BINS] + ["0-8px", "other"]:
        if label in bin_counts:
            print(f"  {label:8s}: {bin_counts[label]:5d}")

    # Adequacy gate: report clearly; still produce preview if any pairs exist.
    min_reasonable = 200
    adequacy = "ok" if len(pairs) >= min_reasonable else "too_low"
    if adequacy == "too_low":
        print(
            f"\nFLAG: only {len(pairs)} train pairs — below a reasonable "
            f"fine-tuning floor of ~{min_reasonable}. Preview still generated; "
            "do not start training without approving a revised plan."
        )
    else:
        print(
            f"\nCount looks adequate for a ranking fine-tune "
            f"(>={min_reasonable} unique pairs)."
        )

    selected = select_preview_pairs(pairs, args.preview_count, args.seed)
    print(f"\nPreviewing {len(selected)} pairs (distance-stratified)")

    device = resolve_device(args.device)
    detector = WalnutDetector(
        model_path=str(resolve_path(args.model_path)),
        patch_size=args.patch_size,
        stride=args.heatmap_stride,
        confidence_threshold=0.4,
        device=device,
        cluster_eps=10,
        nms_radius=6,
    )

    # Layout: up to 4 rows x 3 cols of (context|heatmap|patch) would be huge;
    # use 4 rows x 3 examples, each example = context+heatmap+patch => too wide.
    # Contact sheet: n rows, 3 columns (context, heatmap, 32x32 patch).
    n = len(selected)
    figure, axes = plt.subplots(n, 3, figsize=(12, 3.2 * n), constrained_layout=True)
    if n == 1:
        axes = np.array([axes])

    manifest: list[dict[str, object]] = []
    image_cache: dict[str, np.ndarray] = {}

    for row_index, pair in enumerate(selected):
        if pair.stem not in image_cache:
            image = cv2.imread(str(find_image(image_dir, pair.stem)))
            if image is None:
                raise ValueError(f"Could not load image for {pair.stem}")
            image_cache[pair.stem] = image
        image = image_cache[pair.stem]
        mid_x, mid_y = pair.midpoint

        context, (cx0, cy0, cx1, cy1) = centered_crop(
            image, mid_x, mid_y, args.context_size
        )
        patch, patch_bounds = centered_crop(
            image, mid_x, mid_y, args.patch_size
        )
        patch_path = patch_dir / (
            f"train_preview_{row_index:02d}_"
            f"{pair.stem}_d{pair.distance_px:.1f}_midpoint.png"
        )
        cv2.imwrite(str(patch_path), patch)

        # Local raw confidence grid for heatmap overlay.
        x_centers, y_centers, scores = raw_patch_score_grid_roi(
            image,
            detector,
            args.batch_size,
            cx0,
            cy0,
            cx1,
            cy1,
        )
        x_mask = (x_centers >= cx0) & (x_centers < cx1)
        y_mask = (y_centers >= cy0) & (y_centers < cy1)
        crop_scores = scores[np.ix_(y_mask, x_mask)]
        extent = [0, cx1 - cx0, cy1 - cy0, 0]
        rgb = cv2.cvtColor(context, cv2.COLOR_BGR2RGB)

        ax_ctx, ax_heat, ax_patch = axes[row_index]
        ax_ctx.imshow(rgb)
        ax_ctx.set_title(
            f"{pair.stem[-18:]} | d={pair.distance_px:.1f}px | context"
        )
        ax_heat.imshow(rgb)
        heat = ax_heat.imshow(
            crop_scores,
            cmap="turbo",
            alpha=0.62,
            vmin=0.0,
            vmax=1.0,
            extent=extent,
            interpolation="bilinear",
        )
        ax_heat.set_title("raw confidence overlay")
        figure.colorbar(heat, ax=ax_heat, fraction=0.046, pad=0.02)
        ax_patch.imshow(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
        ax_patch.set_title(f"proposed {args.patch_size}x{args.patch_size} midpoint")

        for axis in (ax_ctx, ax_heat):
            axis.scatter(
                [pair.x1 - cx0, pair.x2 - cx0],
                [pair.y1 - cy0, pair.y2 - cy0],
                marker="o",
                s=90,
                facecolors="none",
                edgecolors="lime",
                linewidths=2.2,
                zorder=10,
            )
            axis.scatter(
                mid_x - cx0,
                mid_y - cy0,
                marker="+",
                s=140,
                c="magenta",
                linewidths=2.5,
                zorder=11,
            )
            half = args.patch_size / 2
            axis.add_patch(
                plt.Rectangle(
                    (mid_x - cx0 - half, mid_y - cy0 - half),
                    args.patch_size,
                    args.patch_size,
                    fill=False,
                    edgecolor="yellow",
                    linewidth=1.4,
                    zorder=9,
                )
            )
            axis.set_xlim(0, cx1 - cx0)
            axis.set_ylim(cy1 - cy0, 0)
            axis.set_axis_off()
        ax_patch.set_axis_off()

        # Score at nearest grid cell to each center / midpoint for the manifest.
        def nearest_score(x: float, y: float) -> float:
            column = int(np.argmin(np.abs(x_centers - x)))
            row = int(np.argmin(np.abs(y_centers - y)))
            return float(scores[row, column])

        manifest.append(
            {
                **asdict(pair),
                "midpoint": [mid_x, mid_y],
                "distance_bin": distance_bin(pair.distance_px),
                "patch_bounds": list(patch_bounds),
                "patch_path": str(patch_path),
                "score_walnut_1": round(nearest_score(pair.x1, pair.y1), 4),
                "score_walnut_2": round(nearest_score(pair.x2, pair.y2), 4),
                "score_midpoint": round(nearest_score(mid_x, mid_y), 4),
            }
        )

    figure.suptitle(
        "Train-split midpoint preview for ranking fine-tune (32x32)\n"
        "green = GT walnut centers | magenta + = midpoint | yellow = 32x32 crop",
        fontsize=13,
    )
    contact_sheet = output_dir / "train_midpoint_preview.png"
    figure.savefig(contact_sheet, dpi=140, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "patch_size_decision": {
            "chosen": args.patch_size,
            "reason": (
                "Native training input of walnut_classifier_best_precision.pth. "
                "The earlier 24x24 suggestion was inconsistent with that and is "
                "reverted. Detector inference may still run at patch=24 (resized "
                "into the model), but ranking fine-tuning should teach the "
                "classifier on its native 32x32 crop geometry."
            ),
        },
        "split": "train",
        "train_image_count": len(train_stems),
        "min_distance_px": args.min_distance,
        "max_distance_px": args.max_distance,
        "unique_close_pairs": len(pairs),
        "images_with_at_least_one_pair": stems_with_pairs,
        "distance_bin_counts": dict(bin_counts),
        "adequacy": adequacy,
        "adequacy_threshold": min_reasonable,
        "preview_count": len(selected),
        "contact_sheet": str(contact_sheet),
        "preview_examples": manifest,
        "stopped_before_finetune": True,
    }
    (output_dir / "train_pair_mining_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"\nSaved {contact_sheet}")
    print(f"Saved {output_dir / 'train_pair_mining_summary.json'}")
    print("Stopped before full triplet build / fine-tuning (awaiting approval).")


if __name__ == "__main__":
    main()
