#!/usr/bin/env python3
"""
run_quad_R_threshold_sweep.py — R-band (quad) test sweep with confusion matrices + match overlays.

Uses best detector hyperparameters from binary_parameter_sweep_results.json (best_by_mae:
patch_size=16, stride=12) and sweeps confidence thresholds like Nickles.

Per threshold folder (e.g. 0.1/, 0.2/, ...):
  - match_overlays/     blue=TP, red=FP, yellow=FN
  - match_coordinates/
  - confusion_matrix.png
  - threshold_result.json

Usage:
  python run_quad_R_threshold_sweep.py --device auto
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

DEFAULT_MODEL = "models/R/walnut_classifier_best_precision.pth"
QUAD_R = {
    "name": "quad_R",
    "image_dir": r"C:\Users\ksharma12\Desktop\quad",
    "annotation_dir": r"C:\Users\ksharma12\Desktop\quad\annotations",
    "split_file": "output/dataset_quad_R/split.json",
}


def build_thresholds(thr_min: float, thr_max: float, step: float) -> list[float]:
    values = np.arange(thr_min, thr_max + step / 2, step)
    return [round(float(t), 1) if step >= 0.1 else round(float(t), 2) for t in values]


def load_best_hyperparams(metric: str) -> dict[str, Any]:
    sweep_path = WORKSPACE / "binary_parameter_sweep_results.json"
    if not sweep_path.is_file():
        raise SystemExit(f"Sweep results not found: {sweep_path}")
    data = json.loads(sweep_path.read_text(encoding="utf-8"))
    key = "best_by_mae" if metric == "mae" else "best_by_f1"
    best = data.get(key)
    if not best:
        raise SystemExit(f"Missing {key} in {sweep_path}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="quad_R threshold sweep with confusion matrices and TP/FP/FN overlays"
    )
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--thr_min", type=float, default=0.1)
    parser.add_argument("--thr_max", type=float, default=0.8)
    parser.add_argument("--thr_step", type=float, default=0.1)
    parser.add_argument(
        "--sweep_metric",
        choices=["mae", "f1"],
        default="mae",
        help="Which binary sweep winner to use for patch_size/stride (default: mae)",
    )
    parser.add_argument("--patch_size", type=int, default=None, help="Override patch_size")
    parser.add_argument("--stride", type=int, default=None, help="Override stride")
    parser.add_argument("--cluster_eps", type=float, default=28.0)
    parser.add_argument("--nms_radius", type=float, default=14.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    parser.add_argument("--match_radius", type=float, default=48.0)
    parser.add_argument("--box_size", type=int, default=48)
    parser.add_argument(
        "--output_dir",
        default="Results/quad_R_thr_0.1_0.8",
    )
    parser.add_argument(
        "--no_match_overlays",
        action="store_true",
        help="Skip TP/FP/FN match overlay images (faster; confusion matrices only)",
    )
    add_device_argument(parser, default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    best = load_best_hyperparams(args.sweep_metric)
    patch_size = args.patch_size if args.patch_size is not None else int(best["patch_size"])
    stride = args.stride if args.stride is not None else int(best["stride"])

    thresholds = build_thresholds(args.thr_min, args.thr_max, args.thr_step)
    out_dir = WORKSPACE / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_path(args.model_path)
    if not Path(model_path).is_file():
        raise SystemExit(f"Model not found: {model_path}")

    orchard = {
        **QUAD_R,
        "image_dir": resolve_path(QUAD_R["image_dir"]),
        "annotation_dir": resolve_path(QUAD_R["annotation_dir"]),
        "split_file": resolve_path(QUAD_R["split_file"]),
    }

    fixed: dict[str, Any] = {
        "patch_size": patch_size,
        "stride": stride,
        "cluster_eps": args.cluster_eps,
        "nms_radius": args.nms_radius,
        "local_max_size": args.local_max_size,
        "match_radius": args.match_radius,
        "cluster": True,
    }

    print("quad_R threshold sweep — confusion matrices + match overlays")
    print(f"Model:      {model_path}")
    print(f"Device:     {args.device}")
    print(f"Best from:  binary_parameter_sweep_results.json ({args.sweep_metric})")
    print(f"Fixed:      patch_size={patch_size} stride={stride} "
          f"cluster_eps={fixed['cluster_eps']} nms={fixed['nms_radius']}")
    print(f"Thresholds: {thresholds[0]} to {thresholds[-1]} step {args.thr_step} "
          f"({len(thresholds)} values)")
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
        thr_label = f"{threshold:.1f}" if args.thr_step >= 0.1 else f"{threshold:.2f}"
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
        row["match_overlay_dir"] = str(thr_dir / "match_overlays")
        sweep_results.append(row)
        print_orchard_summary(orchard["name"], row)

        plot_confusion_matrix(row, orchard["name"], thr_dir / "confusion_matrix.png")
        (thr_dir / "threshold_result.json").write_text(
            json.dumps(row, indent=2), encoding="utf-8"
        )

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
        "sweep_metric": args.sweep_metric,
        "best_hyperparams_from_sweep": best,
        "detector": {**fixed, "thresholds_swept": thresholds},
        "results": sweep_results,
    }
    (out_dir / "threshold_sweep_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "threshold_sweep_summary.txt").write_text(
        "\n".join([
            f"{orchard['name']} test — threshold sweep {thresholds[0]} to {thresholds[-1]}",
            f"Model: {model_path}",
            f"Best hyperparams ({args.sweep_metric}): patch_size={patch_size} stride={stride}",
            f"Combined comparison image: {cm_combined}",
            "Overlays: blue=TP  red=FP  yellow=FN",
            "",
            *format_orchard_table(sweep_results),
        ]) + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved combined comparison image: {cm_combined}")
    print(f"Saved summary: {out_dir / 'threshold_sweep_summary.json'}")


if __name__ == "__main__":
    main()
