#!/usr/bin/env python3
"""
visualize_detection_matches.py — Run detector and save TP/FP/FN bounding-box overlays.

Colors (BGR):
  Blue   = true positive  (correct detection)
  Red    = false positive (incorrect detection)
  Yellow = false negative (missed ground-truth walnut)

Usage:
  cd Walnut-detection
  python visualize_detection_matches.py \\
    --model_path walnut_classifier_best_precision.pth \\
    --image_dir InputData/GlennDormancyRootstock/cropped_images \\
    --annotation_dir InputData/GlennDormancyRootstock/annotated_images \\
    --split_file InputData/GlennDormancyRootstock/dataset/split.json \\
    --split test \\
    --match_overlay_dir Results/Glenn_match_overlays \\
    --threshold 0.48 --stride 8 --cluster_eps 26 --nms_radius 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

from device_utils import add_device_argument, resolve_device
from evaluate_walnut_annotations import evaluate_dataset, load_sweep_detector_params

WORKSPACE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Save TP/FP/FN match overlays (blue/red/yellow boxes)"
    )
    parser.add_argument("--model_path", required=True, help="Path to .pth model")
    parser.add_argument("--image_dir", required=True, help="Cropped images directory")
    parser.add_argument("--annotation_dir", required=True, help="Annotation .txt directory")
    parser.add_argument("--split_file", required=True, help="Path to split.json")
    parser.add_argument(
        "--split", default="test", choices=["train", "val", "test"],
        help="Which split to evaluate",
    )
    parser.add_argument(
        "--match_overlay_dir",
        default="Results/detection_match_overlays",
        help="Output folder for match_overlays/ and match_coordinates/",
    )
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.48)
    parser.add_argument("--cluster_eps", type=float, default=26.0)
    parser.add_argument("--nms_radius", type=float, default=16.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    parser.add_argument("--match_radius", type=float, default=48.0)
    parser.add_argument("--box_size", type=int, default=48)
    parser.add_argument(
        "--sweep_results",
        type=str,
        default=None,
        help="Optional sweep JSON to override patch_size/stride/threshold",
    )
    parser.add_argument(
        "--sweep_metric",
        default="mae",
        choices=["mae", "f1"],
    )
    add_device_argument(parser, default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    if args.sweep_results:
        sweep = load_sweep_detector_params(args.sweep_results, args.sweep_metric)
        args.patch_size = int(sweep["patch_size"])
        args.stride = int(sweep["stride"])
        args.threshold = float(sweep["threshold"])

    overlay_dir = Path(args.match_overlay_dir)
    if not overlay_dir.is_absolute():
        overlay_dir = WORKSPACE / overlay_dir

    print("Detection match visualization")
    print(f"Model:    {args.model_path}")
    print(f"Device:   {args.device}")
    print(f"Output:   {overlay_dir}")
    print("Colors:   blue=TP  red=FP  yellow=FN (missed)")
    print(
        f"Detector: patch={args.patch_size} stride={args.stride} "
        f"thr={args.threshold} eps={args.cluster_eps} nms={args.nms_radius}"
    )
    print("=" * 50)

    metrics = evaluate_dataset(
        model_path=args.model_path,
        image_dir=args.image_dir,
        annotation_dir=args.annotation_dir,
        split_file=args.split_file,
        split=args.split,
        patch_size=args.patch_size,
        stride=args.stride,
        threshold=args.threshold,
        cluster=True,
        cluster_eps=args.cluster_eps,
        local_max_size=args.local_max_size,
        nms_radius=args.nms_radius,
        match_radius=args.match_radius,
        device=args.device,
        verbose=True,
        visualize_dir=None,
        match_overlay_dir=str(overlay_dir),
        box_size=args.box_size,
    )

    if metrics is None:
        raise SystemExit("Evaluation failed.")

    print(f"\nSummary ({args.split}):")
    print(f"  GT={metrics['total_gt']}  Det={metrics['total_det']}")
    print(f"  TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}")
    print(f"  Precision={metrics['precision']:.3f}  Recall={metrics['recall']:.3f}  F1={metrics['f1']:.3f}")
    print(f"\nOverlays: {overlay_dir / 'match_overlays'}")
    print(f"Coords:   {overlay_dir / 'match_coordinates'}")


if __name__ == "__main__":
    main()
