#!/usr/bin/env python3
"""
sweep_glenn_threshold_confusion.py — Sweep confidence thresholds per orchard (test set).

Runs walnut_classifier_best_precision.pth at each threshold separately on Glenn and
Nickles. Reports detection metrics and count error per orchard (never averaged together).

Usage (one command):
  cd Walnut-detection
  python sweep_glenn_threshold_confusion.py

  python sweep_glenn_threshold_confusion.py --device auto --output_dir Results/my_custom_folder
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from device_utils import add_device_argument, resolve_device
from evaluate_walnut_annotations import evaluate_dataset
from walnut_detector import WalnutDetector

WORKSPACE = Path(__file__).resolve().parent

DEFAULT_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

DEFAULT_MODEL = "walnut_classifier_best_precision.pth"

ORCHARDS = [
    {
        "name": "Glenn",
        "image_dir": "InputData/GlennDormancyRootstock/cropped_images",
        "annotation_dir": "InputData/GlennDormancyRootstock/annotated_images",
        "split_file": "InputData/GlennDormancyRootstock/dataset/split.json",
    },
    {
        "name": "Nickles",
        "image_dir": "InputData/Nickles/cropped",
        "annotation_dir": "InputData/Nickles/cropped/annotations",
        "split_file": "InputData/Nickles/dataset/split.json",
    },
]


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(WORKSPACE / p)


def metrics_row(threshold: float, metrics: dict[str, Any]) -> dict[str, Any]:
    gt = metrics["total_gt"]
    det = metrics["total_det"]
    return {
        "threshold": threshold,
        "ground_truth_count": gt,
        "detection_count": det,
        "count_bias": det - gt,
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "count_error_mae": metrics["mae"],
        "per_image": metrics["per_image"],
    }


def print_orchard_summary(orchard_name: str, row: dict[str, Any]) -> None:
    bias = row["count_bias"]
    bias_label = "overcounted" if bias > 0 else "undercounted" if bias < 0 else "exact"
    print(
        f"  [{orchard_name}] GT={row['ground_truth_count']}  Det={row['detection_count']}  "
        f"bias={bias:+d} ({bias_label})\n"
        f"           TP={row['tp']}  FP={row['fp']}  FN={row['fn']}\n"
        f"           Precision={row['precision']:.3f}  Recall={row['recall']:.3f}  "
        f"F1={row['f1']:.3f}  Count error MAE={row['count_error_mae']:.2f}"
    )


def _bias_label(bias: int) -> str:
    if bias > 0:
        return "overcounted"
    if bias < 0:
        return "undercounted"
    return "exact"


def _format_metrics_text(row: dict[str, Any], compact: bool = False) -> str:
    bias = row["count_bias"]
    direction = _bias_label(bias)
    if compact:
        return (
            f"GT={row['ground_truth_count']}  Det={row['detection_count']}  "
            f"bias={bias:+d} ({direction})\n"
            f"TP={row['tp']}  FP={row['fp']}  FN={row['fn']}\n"
            f"P={row['precision']:.3f}  R={row['recall']:.3f}  "
            f"F1={row['f1']:.3f}  MAE={row['count_error_mae']:.2f}"
        )
    return (
        f"Ground truth:       {row['ground_truth_count']}\n"
        f"Detections:         {row['detection_count']}\n"
        f"Count bias:         {bias:+d}  ({direction})\n"
        f"\n"
        f"True positives:     {row['tp']}\n"
        f"False positives:    {row['fp']}\n"
        f"False negatives:    {row['fn']}\n"
        f"\n"
        f"Precision:          {row['precision']:.3f}\n"
        f"Recall:             {row['recall']:.3f}\n"
        f"F1-score:           {row['f1']:.3f}\n"
        f"Count error (MAE):  {row['count_error_mae']:.2f}"
    )


def _draw_matrix_on_ax(ax, tp: int, fp: int, fn: int, vmax: int | None = None) -> None:
    cm = np.array([[tp, fn], [fp, 0]])
    if vmax is None:
        vmax = max(tp + fn, fp, 1)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks([0, 1], labels=["Pred: walnut", "Pred: none"])
    ax.set_yticks([0, 1], labels=["GT: walnut", "GT: none"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)
    return im


def plot_confusion_matrix(row: dict[str, Any], orchard_name: str, out_path: Path) -> None:
    """Single-threshold figure: confusion matrix + full metrics panel."""
    fig = plt.figure(figsize=(9.5, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.35)
    ax_cm = fig.add_subplot(gs[0, 0])
    ax_txt = fig.add_subplot(gs[0, 1])
    ax_txt.axis("off")

    thr = row["threshold"]
    im = _draw_matrix_on_ax(ax_cm, row["tp"], row["fp"], row["fn"])
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    ax_txt.text(
        0.0, 1.0, _format_metrics_text(row, compact=False),
        va="top", ha="left", fontsize=11, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", edgecolor="#cccccc"),
    )

    fig.suptitle(f"{orchard_name} test  —  confidence threshold = {thr:.2f}", fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_combined_grid(results: list[dict], orchard_name: str, out_path: Path) -> None:
    n = len(results)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 5.0 * rows))
    axes = np.atleast_1d(axes).flatten()

    vmax = max(r["tp"] + r["fn"] for r in results) or 1
    for ax, row in zip(axes, results):
        _draw_matrix_on_ax(ax, row["tp"], row["fp"], row["fn"], vmax=vmax)
        ax.set_xticklabels(["P:wal", "P:none"], fontsize=7)
        ax.set_yticklabels(["GT:wal", "GT:none"], fontsize=7)
        ax.set_title(f"threshold = {row['threshold']:.2f}", fontsize=10, pad=8)
        ax.text(
            0.5, -0.42, _format_metrics_text(row, compact=True),
            transform=ax.transAxes, ha="center", va="top", fontsize=7, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", edgecolor="#cccccc"),
        )

    for ax in axes[len(results) :]:
        ax.axis("off")

    fig.suptitle(f"{orchard_name} test — confidence threshold sweep", fontsize=13, y=1.0)
    fig.tight_layout(h_pad=3.0, w_pad=1.5)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def format_orchard_table(results: list[dict]) -> list[str]:
    lines = [
        f"{'thr':>6}  {'GT':>5}  {'Det':>5}  {'Bias':>5}  {'TP':>5}  {'FP':>5}  {'FN':>5}  "
        f"{'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'MAE':>6}",
        "-" * 90,
    ]
    for row in results:
        lines.append(
            f"{row['threshold']:6.2f}  "
            f"{row['ground_truth_count']:5d}  {row['detection_count']:5d}  "
            f"{row['count_bias']:+5d}  "
            f"{row['tp']:5d}  {row['fp']:5d}  {row['fn']:5d}  "
            f"{row['precision']:6.3f}  {row['recall']:6.3f}  "
            f"{row['f1']:6.3f}  {row['count_error_mae']:6.2f}"
        )
    return lines


def write_orchard_summary(
    orchard: dict[str, str],
    results: list[dict],
    out_dir: Path,
    model_path: str,
    split: str,
    fixed: dict[str, Any],
    thresholds: list[float],
) -> None:
    orchard_dir = out_dir / orchard["name"]
    cm_dir = orchard_dir / "confusion_matrices"
    orchard_dir.mkdir(parents=True, exist_ok=True)

    for row in results:
        thr = row["threshold"]
        plot_confusion_matrix(
            row,
            orchard["name"],
            cm_dir / f"confusion_matrix_thr_{thr:.2f}.png",
        )

    plot_combined_grid(results, orchard["name"], orchard_dir / "confusion_matrices_all_thresholds.png")

    summary = {
        "orchard": orchard["name"],
        "split": split,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "image_dir": orchard["image_dir"],
        "annotation_dir": orchard["annotation_dir"],
        "split_file": orchard["split_file"],
        "detector": {**fixed, "thresholds_swept": thresholds},
        "results": results,
    }
    (orchard_dir / "threshold_sweep_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    txt_lines = [
        f"{orchard['name']} test — confidence threshold sweep",
        "=" * 90,
        f"Model: {model_path}",
        f"Images: {orchard['image_dir']}",
        f"Fixed detector: patch_size={fixed['patch_size']} stride={fixed['stride']} "
        f"cluster_eps={fixed['cluster_eps']} nms={fixed['nms_radius']} "
        f"local_max_size={fixed['local_max_size']} match_radius={fixed['match_radius']}",
        "",
        "Count bias = total detections - total ground truth (+ overcount, - undercount).",
        "Count error MAE = mean |detections - ground_truth| per image within this orchard.",
        "",
        *format_orchard_table(results),
        "",
    ]
    for row in results:
        txt_lines.append(f"Per-image breakdown (threshold={row['threshold']:.2f}):")
        for img in row["per_image"]:
            count_err = abs(img["det_count"] - img["gt_count"])
            txt_lines.append(
                f"  {img['stem']}: GT={img['gt_count']} Det={img['det_count']} "
                f"TP={img['tp']} FP={img['fp']} FN={img['fn']} |Det-GT|={count_err}"
            )
        txt_lines.append("")

    (orchard_dir / "threshold_sweep_summary.txt").write_text(
        "\n".join(txt_lines) + "\n", encoding="utf-8"
    )


def write_comparison_report(
    all_results: dict[str, list[dict]],
    out_dir: Path,
    model_path: str,
    fixed: dict[str, Any],
) -> None:
    orchard_names = list(all_results.keys())
    lines = [
        "Per-orchard threshold comparison (NOT averaged across orchards)",
        "=" * 100,
        f"Model: {model_path}",
        f"Fixed detector: patch_size={fixed['patch_size']} stride={fixed['stride']} "
        f"cluster_eps={fixed['cluster_eps']} nms={fixed['nms_radius']} "
        f"local_max_size={fixed['local_max_size']} match_radius={fixed['match_radius']}",
        "",
        "Count bias = Det - GT  (+ overcount, - undercount)",
        "Count error MAE = mean |Det-GT| per image within each orchard",
        "",
    ]

    thresholds = [r["threshold"] for r in all_results[orchard_names[0]]]
    for thr in thresholds:
        lines.append(f"threshold = {thr:.2f}")
        lines.append("-" * 100)
        for name in orchard_names:
            row = next(r for r in all_results[name] if r["threshold"] == thr)
            bias = row["count_bias"]
            direction = "overcounted" if bias > 0 else "undercounted" if bias < 0 else "exact"
            lines.append(
                f"  {name:8s}  GT={row['ground_truth_count']:3d}  Det={row['detection_count']:3d}  "
                f"bias={bias:+4d} ({direction})  "
                f"TP={row['tp']:3d}  FP={row['fp']:3d}  FN={row['fn']:3d}  "
                f"P={row['precision']:.3f}  R={row['recall']:.3f}  F1={row['f1']:.3f}  "
                f"MAE={row['count_error_mae']:.2f}"
            )
        lines.append("")

    (out_dir / "comparison_by_threshold.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    combined_json = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "detector": fixed,
        "orchards": {
            name: {"results": rows} for name, rows in all_results.items()
        },
        "note": "Metrics reported separately per orchard; no cross-orchard averaging.",
    }
    (out_dir / "threshold_sweep_all_orchards.json").write_text(
        json.dumps(combined_json, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep confidence thresholds on Glenn and Nickles test sets separately"
    )
    parser.add_argument("--model_path", default=DEFAULT_MODEL)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_THRESHOLDS,
        help="Confidence thresholds to evaluate",
    )
    parser.add_argument("--patch_size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--cluster_eps", type=float, default=26.0)
    parser.add_argument("--nms_radius", type=float, default=16.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    parser.add_argument("--match_radius", type=float, default=48.0)
    parser.add_argument(
        "--output_dir",
        default="Results/threshold_sweep_by_orchard",
        help="Root directory; each orchard gets its own subfolder",
    )
    add_device_argument(parser, default="auto")
    args = parser.parse_args()
    args.device = resolve_device(args.device)

    out_dir = WORKSPACE / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = resolve_path(args.model_path)
    fixed: dict[str, Any] = {
        "patch_size": args.patch_size,
        "stride": args.stride,
        "cluster_eps": args.cluster_eps,
        "nms_radius": args.nms_radius,
        "local_max_size": args.local_max_size,
        "match_radius": args.match_radius,
        "cluster": True,
    }

    orchards = []
    for cfg in ORCHARDS:
        orchards.append({
            **cfg,
            "image_dir": resolve_path(cfg["image_dir"]),
            "annotation_dir": resolve_path(cfg["annotation_dir"]),
            "split_file": resolve_path(cfg["split_file"]),
        })

    print("Confidence threshold sweep — per orchard (no cross-orchard averaging)")
    print(f"Model:      {model_path}")
    print(f"Device:     {args.device}")
    print(f"Orchards:   {', '.join(o['name'] for o in orchards)}")
    print(f"Fixed:      patch_size={fixed['patch_size']} stride={fixed['stride']} "
          f"cluster_eps={fixed['cluster_eps']} nms={fixed['nms_radius']} "
          f"local_max_size={fixed['local_max_size']} match_radius={fixed['match_radius']}")
    print(f"Thresholds: {args.thresholds}")
    print(f"Output:     {out_dir}")
    print("=" * 70)

    detector = WalnutDetector(
        model_path=model_path,
        patch_size=fixed["patch_size"],
        stride=fixed["stride"],
        confidence_threshold=args.thresholds[0],
        device=args.device,
        cluster_eps=fixed["cluster_eps"],
        local_max_size=fixed["local_max_size"],
        nms_radius=fixed["nms_radius"],
    )

    all_results: dict[str, list[dict]] = {o["name"]: [] for o in orchards}

    for i, threshold in enumerate(args.thresholds, start=1):
        print(f"\n[{i}/{len(args.thresholds)}] threshold={threshold:.2f}")
        print("-" * 70)

        for orchard in orchards:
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
                detector=detector,
                **fixed,
            )
            if metrics is None:
                print(f"  [{orchard['name']}] FAILED")
                continue

            row = metrics_row(threshold, metrics)
            all_results[orchard["name"]].append(row)
            print_orchard_summary(orchard["name"], row)

    for orchard in orchards:
        name = orchard["name"]
        if not all_results[name]:
            raise SystemExit(f"No successful runs for orchard {name}.")
        write_orchard_summary(
            orchard, all_results[name], out_dir, model_path, args.split, fixed, args.thresholds
        )
        print(f"\nSaved {name} results -> {out_dir / name}/")

    write_comparison_report(all_results, out_dir, model_path, fixed)
    print(f"Saved cross-orchard comparison -> {out_dir / 'comparison_by_threshold.txt'}")
    print(f"Saved combined JSON          -> {out_dir / 'threshold_sweep_all_orchards.json'}")


if __name__ == "__main__":
    main()
