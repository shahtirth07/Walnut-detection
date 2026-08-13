#!/usr/bin/env python3
"""Create a small visual preview of proposed midpoint hard negatives.

This intentionally does not build the full fine-tuning dataset. It selects a
handful of final truly-blended pairs across distance ranges and shows:
  - a 96x96 context crop with both GT centers and the midpoint
  - the raw 32x32 patch proposed as a hard negative
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from diagnose_fn_raw_peaks import find_image, resolve_path


TARGET_DISTANCES = (8.0, 9.5, 11.0, 12.5, 14.0, 16.5, 20.0, 26.0)


def load_final_truly_blended(
    corrected_csv: Path, residual_csv: Path
) -> list[dict[str, str]]:
    with corrected_csv.open(newline="", encoding="utf-8") as handle:
        corrected = list(csv.DictReader(handle))
    with residual_csv.open(newline="", encoding="utf-8") as handle:
        residual = list(csv.DictReader(handle))

    residual_blended_ids = {
        int(row["pair_id"])
        for row in residual
        if row["resolved_category"] == "blended_peak"
    }
    return [
        row
        for row in corrected
        if row["corrected_category"] == "blended_peak"
        or int(row["pair_id"]) in residual_blended_ids
    ]


def pair_key(row: dict[str, str]) -> tuple[object, ...]:
    centers = sorted(
        (
            (int(row["fn_x"]), int(row["fn_y"])),
            (int(row["gt_tp_x"]), int(row["gt_tp_y"])),
        )
    )
    return row["stem"], centers[0], centers[1]


def select_examples(
    rows: list[dict[str, str]], minimum_distance: float
) -> list[dict[str, str]]:
    eligible = [
        row
        for row in rows
        if float(row["corrected_distance_px"]) >= minimum_distance
    ]
    selected: list[dict[str, str]] = []
    used_pairs: set[tuple[object, ...]] = set()
    used_stems: set[str] = set()

    for target in TARGET_DISTANCES:
        ranked = sorted(
            eligible,
            key=lambda row: (
                row["stem"] in used_stems,
                abs(float(row["corrected_distance_px"]) - target),
                int(row["pair_id"]),
            ),
        )
        choice = next(
            (row for row in ranked if pair_key(row) not in used_pairs), None
        )
        if choice is None:
            continue
        selected.append(choice)
        used_pairs.add(pair_key(choice))
        used_stems.add(choice["stem"])
    return selected


def centered_crop(
    image: np.ndarray, center_x: float, center_y: float, size: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    x0 = int(round(center_x - size / 2))
    y0 = int(round(center_y - size / 2))
    x0 = max(0, min(x0, width - size))
    y0 = max(0, min(y0, height - size))
    x1, y1 = x0 + size, y0 + size
    return image[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview midpoint hard negatives")
    parser.add_argument(
        "--corrected_csv",
        default="Results/blended_peak_corrected/corrected_reclassification.csv",
    )
    parser.add_argument(
        "--residual_csv",
        default="Results/blended_peak_corrected/residual_no_peak_resolved.csv",
    )
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument(
        "--output_dir", default="Results/gap_finetune_preview"
    )
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--context_size", type=int, default=96)
    parser.add_argument("--minimum_distance", type=float, default=8.0)
    args = parser.parse_args()

    corrected_csv = resolve_path(args.corrected_csv)
    residual_csv = resolve_path(args.residual_csv)
    image_dir = resolve_path(args.image_dir)
    output_dir = resolve_path(args.output_dir)
    patch_dir = output_dir / "midpoint_patches_32px"
    output_dir.mkdir(parents=True, exist_ok=True)
    patch_dir.mkdir(parents=True, exist_ok=True)

    rows = load_final_truly_blended(corrected_csv, residual_csv)
    unique_rows: list[dict[str, str]] = []
    seen: set[tuple[object, ...]] = set()
    for row in rows:
        key = pair_key(row)
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    excluded = [
        row
        for row in unique_rows
        if float(row["corrected_distance_px"]) < args.minimum_distance
    ]
    selected = select_examples(unique_rows, args.minimum_distance)

    figure, axes = plt.subplots(4, 4, figsize=(16, 15), constrained_layout=True)
    manifest: list[dict[str, object]] = []

    for index, row in enumerate(selected):
        image_path = find_image(image_dir, row["stem"])
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load {image_path}")

        first = (int(row["fn_x"]), int(row["fn_y"]))
        second = (int(row["gt_tp_x"]), int(row["gt_tp_y"]))
        midpoint = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
        distance = math.hypot(second[0] - first[0], second[1] - first[1])

        context, (cx0, cy0, _, _) = centered_crop(
            image, midpoint[0], midpoint[1], args.context_size
        )
        patch, bounds = centered_crop(
            image, midpoint[0], midpoint[1], args.patch_size
        )

        patch_path = patch_dir / (
            f"preview_pair_{int(row['pair_id']):04d}_d{distance:.1f}_midpoint.png"
        )
        cv2.imwrite(str(patch_path), patch)

        panel_row = index // 2
        panel_col = (index % 2) * 2
        context_axis = axes[panel_row, panel_col]
        patch_axis = axes[panel_row, panel_col + 1]

        context_axis.imshow(to_rgb(context))
        context_axis.scatter(
            first[0] - cx0,
            first[1] - cy0,
            marker="o",
            s=90,
            facecolors="none",
            edgecolors="lime",
            linewidths=2,
            label="GT walnut centers",
        )
        context_axis.scatter(
            second[0] - cx0,
            second[1] - cy0,
            marker="o",
            s=90,
            facecolors="none",
            edgecolors="lime",
            linewidths=2,
        )
        context_axis.scatter(
            midpoint[0] - cx0,
            midpoint[1] - cy0,
            marker="+",
            s=120,
            c="magenta",
            linewidths=2.5,
            label="proposed negative center",
        )
        half = args.patch_size / 2
        context_axis.add_patch(
            plt.Rectangle(
                (midpoint[0] - cx0 - half, midpoint[1] - cy0 - half),
                args.patch_size,
                args.patch_size,
                fill=False,
                edgecolor="yellow",
                linewidth=1.5,
            )
        )
        context_axis.set_title(
            f"pair {row['pair_id']} context | distance={distance:.1f}px"
        )
        context_axis.set_axis_off()

        patch_axis.imshow(to_rgb(patch))
        patch_axis.set_title(f"proposed 32×32 negative | d={distance:.1f}px")
        patch_axis.set_axis_off()

        manifest.append(
            {
                "pair_id": int(row["pair_id"]),
                "stem": row["stem"],
                "first_gt": first,
                "second_gt": second,
                "distance_px": round(distance, 2),
                "midpoint": midpoint,
                "patch_bounds": bounds,
                "patch_path": str(patch_path),
            }
        )

    figure.suptitle(
        "Midpoint hard-negative preview\n"
        "green circles = GT walnut centers; magenta + = proposed negative center; "
        "yellow box = 32×32 patch",
        fontsize=14,
    )
    contact_sheet = output_dir / "midpoint_patch_preview.png"
    figure.savefig(contact_sheet, dpi=160, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "final_truly_blended_rows": len(rows),
        "unique_ground_truth_pairs": len(unique_rows),
        "duplicate_rows_removed": len(rows) - len(unique_rows),
        "minimum_distance_preview_cutoff_px": args.minimum_distance,
        "excluded_below_cutoff": len(excluded),
        "eligible_at_or_above_cutoff": len(unique_rows) - len(excluded),
        "patch_size": args.patch_size,
        "selected_examples": manifest,
        "contact_sheet": str(contact_sheet),
        "note": "Preview only; no full fine-tuning dataset was generated.",
    }
    (output_dir / "preview_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Final truly blended rows: {len(rows)}")
    print(f"Unique GT pairs:          {len(unique_rows)}")
    print(
        f"Below {args.minimum_distance:g}px:              "
        f"{len(excluded)} excluded from proposed dataset"
    )
    print(
        f"At/above {args.minimum_distance:g}px:           "
        f"{len(unique_rows) - len(excluded)} eligible unique pairs"
    )
    print(f"Preview examples:         {len(selected)}")
    print(f"Saved {contact_sheet}")


if __name__ == "__main__":
    main()
