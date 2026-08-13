#!/usr/bin/env python3
"""
run_glenn_threshold_sweep.py — Glenn test sweep with confusion matrices + match overlays.

Sweeps confidence thresholds (default 0.40–0.50 step 0.01). For each threshold saves a
folder named by the threshold value (e.g. 0.41/, 0.42/, ... 0.50/) containing:
  - match_overlays/               blue=TP, red=FP, yellow=FN
  - match_coordinates/
  - confusion_matrix.png
  - threshold_result.json

Also writes a combined confusion-matrix grid and summary table at the output root.

Usage (one command):
  cd Walnut-detection
  python run_glenn_threshold_sweep.py

  python run_glenn_threshold_sweep.py --output_dir Results/Glenn_thr_0.40_0.50 --device auto
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from device_utils import add_device_argument, resolve_device
from evaluate_walnut_annotations import evaluate_dataset
from sweep_glenn_threshold_confusion import (
    format_orchard_table,
    metrics_row,
    plot_combined_grid,
    plot_confusion_matrix,
    print_orchard_summary,
    resolve_path,
)
from walnut_detector import WalnutDetector

WORKSPACE = Path(__file__).resolve().parent

DEFAULT_MODEL = "walnut_classifier_best_precision.pth"
GLENN = {
    "name": "Glenn",
    "image_dir": "InputData/GlennDormancyRootstock/cropped_images",
    "annotation_dir": "InputData/GlennDormancyRootstock/annotated_images",
    "split_file": "InputData/GlennDormancyRootstock/dataset/split.json",
}


def build_thresholds(thr_min: float, thr_max: float, step: float) -> list[float]:
    values = np.arange(thr_min, thr_max + step / 2, step)
    return [round(float(t), 2) for t in values]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Glenn threshold sweep with confusion matrices and TP/FP/FN match overlays"
    )
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--thr_min", type=float, default=0.40, help="Minimum confidence threshold")
    parser.add_argument("--thr_max", type=float, default=0.50, help="Maximum confidence threshold")
    parser.add_argument("--thr_step", type=float, default=0.01, help="Threshold step size")
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--cluster_eps", type=float, default=26.0)
    parser.add_argument("--nms_radius", type=float, default=16.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    parser.add_argument("--match_radius", type=float, default=48.0)
    parser.add_argument("--box_size", type=int, default=48)
    parser.add_argument(
        "--output_dir",
        default="Results/Glenn_thr_0.40_0.50",
        help="Root output folder; each threshold gets a subfolder named 0.41, 0.42, ...",
    )
    add_device_argument(parser, default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    thresholds = build_thresholds(args.thr_min, args.thr_max, args.thr_step)
    out_dir = WORKSPACE / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_path(args.model_path)
    orchard = {
        **GLENN,
        "image_dir": resolve_path(GLENN["image_dir"]),
        "annotation_dir": resolve_path(GLENN["annotation_dir"]),
        "split_file": resolve_path(GLENN["split_file"]),
    }

    fixed: dict[str, Any] = {
        "patch_size": args.patch_size,
        "stride": args.stride,
        "cluster_eps": args.cluster_eps,
        "nms_radius": args.nms_radius,
        "local_max_size": args.local_max_size,
        "match_radius": args.match_radius,
        "cluster": True,
    }

    print("Glenn threshold sweep — confusion matrices + match overlays")
    print(f"Model:      {model_path}")
    print(f"Device:     {args.device}")
    print(f"Thresholds: {thresholds[0]:.2f} to {thresholds[-1]:.2f} step {args.thr_step:.2f} "
          f"({len(thresholds)} values)")
    print(f"Fixed:      patch_size={fixed['patch_size']} stride={fixed['stride']} "
          f"cluster_eps={fixed['cluster_eps']} nms={fixed['nms_radius']} "
          f"local_max_size={fixed['local_max_size']} match_radius={fixed['match_radius']}")
    print(f"Output:     {out_dir}")
    print("Overlays:   blue=TP  red=FP  yellow=FN")
    print("=" * 70)

    detector = WalnutDetector(
        model_path=model_path,
        patch_size=fixed["patch_size"],
        stride=fixed["stride"],
        confidence_threshold=thresholds[0],
        device=args.device,
        cluster_eps=fixed["cluster_eps"],
        local_max_size=fixed["local_max_size"],
        nms_radius=fixed["nms_radius"],
    )

    sweep_results: list[dict] = []

    for i, threshold in enumerate(thresholds, start=1):
        thr_label = f"{threshold:.2f}"
        thr_dir = out_dir / thr_label
        thr_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{i}/{len(thresholds)}] threshold={thr_label}")
        print(f"  Output folder: {thr_dir}")

        metrics = evaluate_dataset(
            model_path=model_path,
            image_dir=orchard["image_dir"],
            annotation_dir=orchard["annotation_dir"],
            split_file=orchard["split_file"],
            split=args.split,
            threshold=threshold,
            device=args.device,
            verbose=False,
            visualize_dir=None,
            match_overlay_dir=str(thr_dir),
            box_size=args.box_size,
            detector=detector,
            **fixed,
        )
        if metrics is None:
            print("  FAILED")
            continue

        row = metrics_row(threshold, metrics)
        row["output_dir"] = str(thr_dir)
        row["match_overlay_dir"] = str(thr_dir / "match_overlays")
        sweep_results.append(row)

        print_orchard_summary(orchard["name"], row)

        plot_confusion_matrix(row, orchard["name"], thr_dir / "confusion_matrix.png")
        (thr_dir / "threshold_result.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )
        print(f"  Saved {thr_dir / 'confusion_matrix.png'}")
        print(f"  Saved {thr_dir / 'match_overlays'}/")

    if not sweep_results:
        raise SystemExit("No successful threshold runs.")

    cm_combined = out_dir / "confusion_matrices_all_thresholds.png"
    plot_combined_grid(sweep_results, orchard["name"], cm_combined)

    summary = {
        "orchard": orchard["name"],
        "split": args.split,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "image_dir": orchard["image_dir"],
        "annotation_dir": orchard["annotation_dir"],
        "split_file": orchard["split_file"],
        "detector": {**fixed, "thresholds_swept": thresholds},
        "results": sweep_results,
    }
    (out_dir / "threshold_sweep_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    txt_lines = [
        f"{orchard['name']} test — threshold sweep {thresholds[0]:.2f} to {thresholds[-1]:.2f}",
        "=" * 90,
        f"Model: {model_path}",
        f"Output root: {out_dir}",
        f"Per-threshold folders: 0.40/, 0.41/, ... (match_overlays/ + confusion_matrix.png)",
        "",
        *format_orchard_table(sweep_results),
        "",
    ]
    for row in sweep_results:
        txt_lines.append(f"threshold={row['threshold']:.2f}  ->  {row['output_dir']}")
    (out_dir / "threshold_sweep_summary.txt").write_text(
        "\n".join(txt_lines) + "\n", encoding="utf-8"
    )

    print(f"\nSaved combined confusion grid: {cm_combined}")
    print(f"Saved summary JSON:          {out_dir / 'threshold_sweep_summary.json'}")
    print(f"Saved summary TXT:           {out_dir / 'threshold_sweep_summary.txt'}")


if __name__ == "__main__":
    main()
