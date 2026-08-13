#!/usr/bin/env python3
"""
run_nickles_threshold_sweep.py — Nickles test sweep with confusion matrices.

Sweeps confidence thresholds (default 0.1–0.8 step 0.1) on Nickles test set using
walnut_classifier_best_precision_nickles.pth. Saves per-threshold confusion_matrix.png
and one combined comparison image: confusion_matrices_all_thresholds.png

Usage:
  cd Walnut-detection
  python run_nickles_threshold_sweep.py

  python run_nickles_threshold_sweep.py --device auto --no_match_overlays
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

DEFAULT_MODEL = "walnut_classifier_best_precision_nickles.pth"
NICKLES = {
    "name": "Nickles",
    "image_dir": "InputData/Nickles/cropped",
    "annotation_dir": "InputData/Nickles/cropped/annotations",
    "split_file": "InputData/Nickles/dataset/split.json",
}


def build_thresholds(thr_min: float, thr_max: float, step: float) -> list[float]:
    values = np.arange(thr_min, thr_max + step / 2, step)
    return [round(float(t), 1) if step >= 0.1 else round(float(t), 2) for t in values]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nickles threshold sweep with combined confusion-matrix comparison image"
    )
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--thr_min", type=float, default=0.1)
    parser.add_argument("--thr_max", type=float, default=0.8)
    parser.add_argument("--thr_step", type=float, default=0.1)
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--cluster_eps", type=float, default=26.0)
    parser.add_argument("--nms_radius", type=float, default=16.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    parser.add_argument("--match_radius", type=float, default=48.0)
    parser.add_argument("--box_size", type=int, default=48)
    parser.add_argument(
        "--output_dir",
        default="Results/Nickles_thr_0.1_0.8",
    )
    parser.add_argument(
        "--no_match_overlays",
        action="store_true",
        help="Skip TP/FP/FN match overlay images (faster; confusion matrices only)",
    )
    add_device_argument(parser, default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    thresholds = build_thresholds(args.thr_min, args.thr_max, args.thr_step)
    out_dir = WORKSPACE / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_path(args.model_path)
    if not Path(model_path).is_file():
        raise SystemExit(f"Model not found: {model_path}")

    orchard = {
        **NICKLES,
        "image_dir": resolve_path(NICKLES["image_dir"]),
        "annotation_dir": resolve_path(NICKLES["annotation_dir"]),
        "split_file": resolve_path(NICKLES["split_file"]),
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

    print("Nickles threshold sweep — combined confusion matrix comparison")
    print(f"Model:      {model_path}")
    print(f"Device:     {args.device}")
    print(f"Thresholds: {thresholds[0]:.1f} to {thresholds[-1]:.1f} step {args.thr_step:.1f} "
          f"({len(thresholds)} values)")
    print(f"Output:     {out_dir}")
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
        thr_label = f"{threshold:.1f}"
        thr_dir = out_dir / thr_label
        thr_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{i}/{len(thresholds)}] threshold={thr_label}")

        match_dir = None if args.no_match_overlays else str(thr_dir)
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
            match_overlay_dir=match_dir,
            box_size=args.box_size,
            detector=detector,
            **fixed,
        )
        if metrics is None:
            print("  FAILED")
            continue

        row = metrics_row(threshold, metrics)
        row["output_dir"] = str(thr_dir)
        sweep_results.append(row)
        print_orchard_summary(orchard["name"], row)

        plot_confusion_matrix(row, orchard["name"], thr_dir / "confusion_matrix.png")
        (thr_dir / "threshold_result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    if not sweep_results:
        raise SystemExit("No successful threshold runs.")

    cm_combined = out_dir / "confusion_matrices_all_thresholds.png"
    plot_combined_grid(sweep_results, orchard["name"], cm_combined)

    summary = {
        "orchard": orchard["name"],
        "split": args.split,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "detector": {**fixed, "thresholds_swept": thresholds},
        "results": sweep_results,
    }
    (out_dir / "threshold_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "threshold_sweep_summary.txt").write_text(
        "\n".join([
            f"{orchard['name']} test — threshold sweep {thresholds[0]:.1f} to {thresholds[-1]:.1f}",
            f"Model: {model_path}",
            f"Combined comparison image: {cm_combined}",
            "",
            *format_orchard_table(sweep_results),
        ]) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved combined comparison image: {cm_combined}")
    print(f"Saved summary: {out_dir / 'threshold_sweep_summary.json'}")


if __name__ == "__main__":
    main()
