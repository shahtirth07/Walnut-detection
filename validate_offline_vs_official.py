#!/usr/bin/env python3
"""Part 1: validate offline dense-map detections vs official WalnutDetector at thr=0.5.

Compares raw detection coordinates (not just aggregate P/R/F1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from diagnose_fn_raw_peaks import resolve_path
from device_utils import add_device_argument, resolve_device
from evaluate_walnut_annotations import _find_image
from offline_gap_threshold_sweep import detections_from_map, rebuild_confidence_map
from walnut_detector import WalnutDetector


def greedy_match(
    offline: np.ndarray,
    official: np.ndarray,
    tol: float,
) -> tuple[int, int, int]:
    """Return (matched, offline_only, official_only) with greedy nearest within tol."""
    if len(offline) == 0 and len(official) == 0:
        return 0, 0, 0
    if len(offline) == 0:
        return 0, 0, len(official)
    if len(official) == 0:
        return 0, len(offline), 0

    tree = cKDTree(official)
    dists, idxs = tree.query(offline, k=1)
    order = np.argsort(dists)
    used_official: set[int] = set()
    matched = 0
    for oi in order:
        if dists[oi] > tol:
            continue
        j = int(idxs[oi])
        if j in used_official:
            continue
        used_official.add(j)
        matched += 1
    return matched, len(offline) - matched, len(official) - matched


def save_coords(path: Path, centers: list[tuple[int, int]], confs: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{x}\t{y}\t{c:.6f}" for (x, y), c in zip(centers, confs)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="Results/gap_finetune/raw_score_cache")
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument("--split_file", default="output/dataset_quad_R/split.json")
    parser.add_argument(
        "--model_path", default="models/R/walnut_classifier_gapfinetune_v1.pth"
    )
    parser.add_argument(
        "--output_dir",
        default="Results/gap_finetune/offline_vs_official_thr0.5",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tol_px", type=float, default=5.0)
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--cluster_eps", type=float, default=10.0)
    parser.add_argument("--nms_radius", type=float, default=6.0)
    parser.add_argument("--local_max_size", type=int, default=7)
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    cache_dir = resolve_path(args.cache_dir)
    image_dir = resolve_path(args.image_dir)
    output_dir = resolve_path(args.output_dir)
    offline_dir = output_dir / "offline_detections"
    official_dir = output_dir / "official_detections"
    offline_dir.mkdir(parents=True, exist_ok=True)
    official_dir.mkdir(parents=True, exist_ok=True)

    stems = json.loads(resolve_path(args.split_file).read_text(encoding="utf-8"))["test"]
    device = resolve_device(args.device)
    detector = WalnutDetector(
        model_path=str(resolve_path(args.model_path)),
        patch_size=args.patch_size,
        stride=args.stride,
        confidence_threshold=args.threshold,
        device=device,
        cluster_eps=args.cluster_eps,
        local_max_size=args.local_max_size,
        nms_radius=args.nms_radius,
    )

    per_image: list[dict] = []
    total_matched = total_offline = total_official = 0
    total_offline_only = total_official_only = 0

    print(
        f"Validating offline vs official at thr={args.threshold}, "
        f"tol={args.tol_px}px, device={device}"
    )
    print(
        f"{'stem':42s} {'off':>5} {'offl':>5} {'match':>5} "
        f"{'o-only':>6} {'f-only':>6} {'rate':>7}"
    )

    for i, stem in enumerate(stems, start=1):
        cache_path = cache_dir / (
            f"{stem}_p{args.patch_size}_s{args.stride}_b{args.batch_size}_notf32.npz"
        )
        if not cache_path.is_file():
            raise SystemExit(f"Missing cache: {cache_path}")
        cached = np.load(cache_path)
        conf_map = rebuild_confidence_map(
            cached["x_centers"],
            cached["y_centers"],
            cached["scores"],
            args.patch_size,
        )
        off_c, off_s = detections_from_map(
            conf_map,
            threshold=args.threshold,
            local_max_size=args.local_max_size,
            nms_radius=args.nms_radius,
            cluster_eps=args.cluster_eps,
        )
        save_coords(offline_dir / f"{stem}.txt", off_c, off_s)

        img_path = _find_image(Path(image_dir), stem)
        if img_path is None:
            raise SystemExit(f"Missing image for {stem}")
        results = detector.process_image(str(img_path), output_dir=None, cluster=True)
        offi_c = [(int(x), int(y)) for x, y in results["centers"]]
        offi_s = [float(c) for c in results["confidences"]]
        save_coords(official_dir / f"{stem}.txt", offi_c, offi_s)

        matched, o_only, f_only = greedy_match(
            np.asarray(off_c, dtype=np.float64).reshape(-1, 2)
            if off_c
            else np.zeros((0, 2)),
            np.asarray(offi_c, dtype=np.float64).reshape(-1, 2)
            if offi_c
            else np.zeros((0, 2)),
            args.tol_px,
        )
        denom = max(len(off_c), len(offi_c), 1)
        rate = matched / denom
        row = {
            "stem": stem,
            "offline_count": len(off_c),
            "official_count": len(offi_c),
            "matched": matched,
            "offline_only": o_only,
            "official_only": f_only,
            "match_rate_vs_max": rate,
        }
        per_image.append(row)
        total_matched += matched
        total_offline += len(off_c)
        total_official += len(offi_c)
        total_offline_only += o_only
        total_official_only += f_only
        print(
            f"[{i:02d}/{len(stems)}] {stem:42s} {len(offi_c):5d} {len(off_c):5d} "
            f"{matched:5d} {o_only:6d} {f_only:6d} {rate:7.3f}",
            flush=True,
        )

    # Exact match rate definitions:
    # - vs official: matched / official_count  (coverage of official by offline)
    # - vs offline:  matched / offline_count
    # - vs union max: matched / max(offline, official) per-image aggregated via totals
    rate_vs_official = total_matched / total_official if total_official else 0.0
    rate_vs_offline = total_matched / total_offline if total_offline else 0.0
    rate_vs_max = total_matched / max(total_offline, total_official, 1)
    # Jaccard-style: matched / (matched + offline_only + official_only)
    union = total_matched + total_offline_only + total_official_only
    jaccard = total_matched / union if union else 0.0

    validated = jaccard >= 0.95 and rate_vs_official >= 0.95 and rate_vs_offline >= 0.95

    summary = {
        "threshold": args.threshold,
        "tol_px": args.tol_px,
        "detector": {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "cluster_eps": args.cluster_eps,
            "nms_radius": args.nms_radius,
            "local_max_size": args.local_max_size,
        },
        "totals": {
            "offline_detections": total_offline,
            "official_detections": total_official,
            "matched_within_tol": total_matched,
            "offline_only": total_offline_only,
            "official_only": total_official_only,
        },
        "match_rates": {
            "matched_over_official": rate_vs_official,
            "matched_over_offline": rate_vs_offline,
            "matched_over_max_count": rate_vs_max,
            "jaccard": jaccard,
        },
        "validated_gt_95pct": validated,
        "per_image": per_image,
    }
    out_json = output_dir / "validation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        f"Offline vs official detection validation @ thr={args.threshold}, tol={args.tol_px}px",
        "",
        f"offline_detections:  {total_offline}",
        f"official_detections: {total_official}",
        f"matched_within_tol:  {total_matched}",
        f"offline_only:        {total_offline_only}",
        f"official_only:       {total_official_only}",
        "",
        f"matched/official:    {rate_vs_official:.4f}",
        f"matched/offline:     {rate_vs_offline:.4f}",
        f"matched/max(count):  {rate_vs_max:.4f}",
        f"jaccard:             {jaccard:.4f}",
        "",
        f"VALIDATED (>95%):    {validated}",
        "",
        "If VALIDATED is False, do NOT use offline sweep for decisions — "
        "directional guidance only.",
    ]
    (output_dir / "validation_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    main()
