#!/usr/bin/env python3
"""
Diagnose false negatives near true-positive detections using raw patch scores.

Full-scale workflow:
  1. Categorize ALL eligible FN-TP pairs (weak_peak / no_peak / blended_peak).
  2. Draw a stratified sample for PNG visualizations only.
  3. Pin batch_size and disable TF32 for reproducible scores.

Default input:
  Results/quad_R_f1_lowmerge_thr_0.4_0.6/0.4

Example:
  python diagnose_fn_raw_peaks.py --output_dir Results/fn_peak_diagnosis_full --device auto
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from tqdm import tqdm

from device_utils import add_device_argument, resolve_device
from walnut_detector import WalnutDetector


WORKSPACE = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = (".TIF", ".tif", ".TIFF", ".tiff", ".JPG", ".jpg", ".PNG", ".png")
PINNED_BATCH_SIZE = 128


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Pair:
    stem: str
    fn: Point
    tp: Point
    distance: float


@dataclass
class Diagnosis:
    pair_id: int
    stem: str
    fn_x: int
    fn_y: int
    tp_x: int
    tp_y: int
    distance_px: float
    category: str
    reason: str
    fn_nearest_score: float
    fn_peak_score: float | None
    tp_peak_score: float | None
    shared_peak_score: float | None
    shared_peak_x: float | None
    shared_peak_y: float | None
    fn_peak_above_threshold: bool
    plateau_case: bool
    visualization: str


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE / path


def pin_numerics() -> dict[str, object]:
    """Disable TF32 / allow TF32 matmul flags that make scores batch-sensitive."""
    info: dict[str, object] = {
        "batch_size": PINNED_BATCH_SIZE,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    }
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        before = bool(torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        info["cuda_matmul_allow_tf32_before"] = before
        info["cuda_matmul_allow_tf32_after"] = False
    if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
        before = bool(torch.backends.cudnn.allow_tf32)
        torch.backends.cudnn.allow_tf32 = False
        info["cudnn_allow_tf32_before"] = before
        info["cudnn_allow_tf32_after"] = False
    return info


def find_image(image_dir: Path, stem: str) -> Path:
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No image found for '{stem}' under {image_dir}")


def load_annotation_points(path: Path) -> set[tuple[int, int]]:
    points: set[tuple[int, int]] = set()
    if not path.is_file():
        return points
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                points.add((int(float(parts[0])), int(float(parts[1]))))
            except ValueError:
                continue
    return points


def parse_match_coordinates(path: Path) -> tuple[list[Point], list[Point]]:
    false_negatives: list[Point] = []
    true_positives: list[Point] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            point = Point(int(parts[1]), int(parts[2]))
        except ValueError:
            continue
        if parts[0] == "FN":
            false_negatives.append(point)
        elif parts[0] == "TP":
            true_positives.append(point)
    return false_negatives, true_positives


def build_close_pairs(
    coordinate_dir: Path,
    annotation_dir: Path,
    max_distance: float,
) -> tuple[list[Pair], list[str]]:
    pairs: list[Pair] = []
    warnings: list[str] = []
    for coordinate_path in sorted(coordinate_dir.glob("*.txt")):
        stem = coordinate_path.stem
        false_negatives, true_positives = parse_match_coordinates(coordinate_path)
        if not true_positives:
            continue

        annotation_points = load_annotation_points(annotation_dir / f"{stem}.txt")
        for fn in false_negatives:
            if annotation_points and (fn.x, fn.y) not in annotation_points:
                warnings.append(
                    f"{stem}: FN ({fn.x}, {fn.y}) not found in source annotation"
                )

            nearest_tp = min(
                true_positives,
                key=lambda tp: math.hypot(fn.x - tp.x, fn.y - tp.y),
            )
            distance = math.hypot(fn.x - nearest_tp.x, fn.y - nearest_tp.y)
            if distance <= max_distance:
                pairs.append(Pair(stem, fn, nearest_tp, distance))
    return pairs, warnings


def raw_patch_score_grid(
    image: np.ndarray,
    detector: WalnutDetector,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]
    patch_size = detector.patch_size
    stride = detector.stride

    x_starts = np.arange(0, width - patch_size + 1, stride, dtype=np.int32)
    y_starts = np.arange(0, height - patch_size + 1, stride, dtype=np.int32)
    x_centers = x_starts + patch_size // 2
    y_centers = y_starts + patch_size // 2
    scores = np.empty((len(y_starts), len(x_starts)), dtype=np.float32)

    indexed_patches: list[tuple[int, int, np.ndarray]] = []
    for row, y in enumerate(y_starts):
        for column, x in enumerate(x_starts):
            indexed_patches.append(
                (row, column, image_rgb[y : y + patch_size, x : x + patch_size])
            )

    for start in tqdm(
        range(0, len(indexed_patches), batch_size),
        desc="Raw patch scores",
        leave=False,
    ):
        batch = indexed_patches[start : start + batch_size]
        tensors = torch.stack([detector.transform(item[2]) for item in batch]).to(
            detector.device
        )
        with torch.inference_mode():
            probabilities = torch.softmax(detector.model(tensors), dim=1)[:, 1]
        batch_scores = probabilities.detach().cpu().numpy()
        for (row, column, _), score in zip(batch, batch_scores):
            scores[row, column] = float(score)

    return x_centers, y_centers, scores


def load_or_generate_scores(
    stem: str,
    image_dir: Path,
    cache_dir: Path,
    detector: WalnutDetector,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    image_path = find_image(image_dir, stem)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV could not load {image_path}")

    cache_path = cache_dir / (
        f"{stem}_p{detector.patch_size}_s{detector.stride}_b{batch_size}_notf32.npz"
    )
    if cache_path.is_file():
        cached = np.load(cache_path)
        return image, cached["x_centers"], cached["y_centers"], cached["scores"]

    x_centers, y_centers, scores = raw_patch_score_grid(image, detector, batch_size)
    np.savez_compressed(
        cache_path,
        x_centers=x_centers,
        y_centers=y_centers,
        scores=scores,
    )
    return image, x_centers, y_centers, scores


def local_maxima(scores: np.ndarray) -> np.ndarray:
    return scores == maximum_filter(scores, size=3, mode="nearest")


def plateau_mask(scores: np.ndarray, peak_mask: np.ndarray) -> np.ndarray:
    """
    True for peak cells that share an exact equal score with an adjacent peak cell.
    This is the float-equality plateau edge case of local_maxima.
    """
    rows, columns = np.where(peak_mask)
    flagged = np.zeros_like(peak_mask, dtype=bool)
    height, width = scores.shape
    for row, column in zip(rows, columns):
        value = scores[row, column]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = row + dr, column + dc
                if 0 <= rr < height and 0 <= cc < width:
                    if peak_mask[rr, cc] and scores[rr, cc] == value:
                        flagged[row, column] = True
                        flagged[rr, cc] = True
    return flagged


def points_near(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    mask: np.ndarray,
    point: Point,
    radius: float,
) -> list[tuple[int, int]]:
    yy, xx = np.meshgrid(y_centers, x_centers, indexing="ij")
    near = ((xx - point.x) ** 2 + (yy - point.y) ** 2) <= radius**2
    rows, columns = np.where(mask & near)
    return list(zip(rows.tolist(), columns.tolist()))


def corridor_peaks(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    peak_mask: np.ndarray,
    pair: Pair,
    perpendicular_radius: float,
    minimum_score: float,
    scores: np.ndarray,
) -> list[tuple[int, int]]:
    fn = np.array([pair.fn.x, pair.fn.y], dtype=np.float64)
    tp = np.array([pair.tp.x, pair.tp.y], dtype=np.float64)
    vector = tp - fn
    length_squared = float(np.dot(vector, vector))
    if length_squared == 0:
        return []

    rows, columns = np.where(peak_mask & (scores >= minimum_score))
    result: list[tuple[int, int]] = []
    for row, column in zip(rows, columns):
        candidate = np.array([x_centers[column], y_centers[row]], dtype=np.float64)
        fraction = float(np.dot(candidate - fn, vector) / length_squared)
        projected = fn + np.clip(fraction, 0.0, 1.0) * vector
        perpendicular_distance = float(np.linalg.norm(candidate - projected))
        if 0.15 <= fraction <= 0.85 and perpendicular_distance <= perpendicular_radius:
            result.append((int(row), int(column)))
    return result


def highest(
    candidates: Iterable[tuple[int, int]],
    scores: np.ndarray,
) -> tuple[int, int] | None:
    candidates = list(candidates)
    return max(candidates, key=lambda rc: float(scores[rc])) if candidates else None


def nearest_grid_score(
    point: Point,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
) -> float:
    column = int(np.argmin(np.abs(x_centers - point.x)))
    row = int(np.argmin(np.abs(y_centers - point.y)))
    return float(scores[row, column])


def pair_hits_plateau(
    pair: Pair,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    plateau: np.ndarray,
    near_radius: float,
) -> bool:
    """True if any float-equality plateau peak lies near FN, TP, or their corridor."""
    near_fn = points_near(x_centers, y_centers, plateau, pair.fn, near_radius)
    near_tp = points_near(x_centers, y_centers, plateau, pair.tp, near_radius)
    if near_fn or near_tp:
        return True

    # Also check corridor / midpoint neighborhood for merged plateaus.
    mid = Point(
        int(round((pair.fn.x + pair.tp.x) / 2)),
        int(round((pair.fn.y + pair.tp.y) / 2)),
    )
    return bool(points_near(x_centers, y_centers, plateau, mid, near_radius))


def classify_pair(
    pair: Pair,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    no_peak_threshold: float,
    near_radius: float,
) -> tuple[str, str, dict[str, object]]:
    peak_mask = local_maxima(scores)
    plateau = plateau_mask(scores, peak_mask)
    fn_nearest_score = nearest_grid_score(pair.fn, x_centers, y_centers, scores)
    fn_candidates = points_near(
        x_centers, y_centers, peak_mask, pair.fn, near_radius
    )
    tp_candidates = points_near(
        x_centers, y_centers, peak_mask, pair.tp, near_radius
    )
    fn_peak = highest(fn_candidates, scores)
    tp_peak = highest(tp_candidates, scores)
    shared_candidates = corridor_peaks(
        x_centers,
        y_centers,
        peak_mask,
        pair,
        perpendicular_radius=near_radius,
        minimum_score=no_peak_threshold,
        scores=scores,
    )
    shared_peak = highest(shared_candidates, scores)

    fn_peak_score = float(scores[fn_peak]) if fn_peak is not None else None
    tp_peak_score = float(scores[tp_peak]) if tp_peak is not None else None
    shared_peak_score = float(scores[shared_peak]) if shared_peak is not None else None

    distinct_peaks = (
        fn_peak is not None
        and tp_peak is not None
        and fn_peak != tp_peak
    )
    if fn_peak_score is not None and fn_peak_score >= no_peak_threshold and distinct_peaks:
        category = "weak_peak"
        if fn_peak_score < threshold:
            reason = "distinct FN-local maximum exists below the detector threshold"
        else:
            reason = (
                "distinct FN-local raw maximum is above threshold but did not survive "
                "confidence-map averaging/post-processing"
            )
    elif (
        not distinct_peaks
        and (
            shared_peak is not None
            or (
                tp_peak is not None
                and fn_nearest_score >= no_peak_threshold
            )
        )
    ):
        category = "blended_peak"
        reason = (
            "the FN and TP share one meaningful response lobe without two "
            "distinct raw-grid maxima"
        )
    else:
        category = "no_peak"
        reason = "no meaningful raw-grid local maximum exists near the FN"

    details: dict[str, object] = {
        "peak_mask": peak_mask,
        "plateau": plateau,
        "fn_peak": fn_peak,
        "tp_peak": tp_peak,
        "shared_peak": shared_peak,
        "fn_peak_score": fn_peak_score,
        "tp_peak_score": tp_peak_score,
        "shared_peak_score": shared_peak_score,
        "fn_nearest_score": fn_nearest_score,
        "plateau_case": pair_hits_plateau(
            pair, x_centers, y_centers, plateau, near_radius
        ),
    }
    return category, reason, details


def crop_bounds(
    pair: Pair, image_shape: tuple[int, ...], window_size: int
) -> tuple[int, int, int, int]:
    center_x = (pair.fn.x + pair.tp.x) / 2
    center_y = (pair.fn.y + pair.tp.y) / 2
    half = window_size // 2
    height, width = image_shape[:2]
    x0 = max(0, min(int(round(center_x)) - half, max(0, width - window_size)))
    y0 = max(0, min(int(round(center_y)) - half, max(0, height - window_size)))
    return x0, y0, min(width, x0 + window_size), min(height, y0 + window_size)


def visualize_pair(
    pair_id: int,
    pair: Pair,
    category: str,
    reason: str,
    details: dict[str, object],
    image: np.ndarray,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    scores: np.ndarray,
    window_size: int,
    output_dir: Path,
) -> Path:
    x0, y0, x1, y1 = crop_bounds(pair, image.shape, window_size)
    rgb_crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

    x_mask = (x_centers >= x0) & (x_centers < x1)
    y_mask = (y_centers >= y0) & (y_centers < y1)
    crop_scores = scores[np.ix_(y_mask, x_mask)]
    crop_x = x_centers[x_mask] - x0
    crop_y = y_centers[y_mask] - y0
    extent = [0, x1 - x0, y1 - y0, 0]

    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    axes[0].imshow(rgb_crop)
    axes[0].set_title("Raw image crop")

    axes[1].imshow(rgb_crop)
    heat = axes[1].imshow(
        crop_scores,
        cmap="turbo",
        alpha=0.62,
        vmin=0.0,
        vmax=1.0,
        extent=extent,
        interpolation="bilinear",
    )
    axes[1].set_title("Raw per-patch confidence overlay")
    figure.colorbar(heat, ax=axes[1], fraction=0.046, pad=0.04)

    grid = axes[2].imshow(
        crop_scores,
        cmap="turbo",
        vmin=0.0,
        vmax=1.0,
        extent=extent,
        interpolation="nearest",
    )
    axes[2].set_title("Raw score grid (patch centers)")
    figure.colorbar(grid, ax=axes[2], fraction=0.046, pad=0.04)
    for x in crop_x:
        axes[2].axvline(x, color="white", alpha=0.12, linewidth=0.5)
    for y in crop_y:
        axes[2].axhline(y, color="white", alpha=0.12, linewidth=0.5)

    for axis in axes:
        axis.scatter(
            pair.fn.x - x0,
            pair.fn.y - y0,
            marker="x",
            s=130,
            linewidths=3,
            c="yellow",
            label="FN (GT)",
            zorder=10,
        )
        axis.scatter(
            pair.tp.x - x0,
            pair.tp.y - y0,
            marker="o",
            s=110,
            facecolors="none",
            edgecolors="cyan",
            linewidths=3,
            label="TP detection",
            zorder=10,
        )
        axis.set_xlim(0, x1 - x0)
        axis.set_ylim(y1 - y0, 0)
        axis.set_axis_off()

    peak_mask = details["peak_mask"]
    assert isinstance(peak_mask, np.ndarray)
    peak_rows, peak_columns = np.where(peak_mask & np.outer(y_mask, x_mask))
    if len(peak_rows):
        axes[2].scatter(
            x_centers[peak_columns] - x0,
            y_centers[peak_rows] - y0,
            marker="+",
            c="white",
            s=55,
            linewidths=1.5,
            label="raw local maximum",
        )

    fn_score = details["fn_peak_score"]
    tp_score = details["tp_peak_score"]
    figure.suptitle(
        f"{category} | FN-TP distance={pair.distance:.1f}px | "
        f"FN peak={format_score(fn_score)} | TP peak={format_score(tp_score)}\n{reason}",
        fontsize=11,
    )
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3)

    output_path = output_dir / f"pair_{pair_id:02d}_{pair.stem}_{category}.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def format_score(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def write_csv(path: Path, diagnoses: list[Diagnosis]) -> None:
    rows = [asdict(item) for item in diagnoses]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stratified_sample(
    diagnoses: list[Diagnosis],
    sample_size: int,
    seed: int,
    min_per_category: int = 2,
) -> list[Diagnosis]:
    """Sample proportionally across categories, keeping a minimum per non-empty class."""
    rng = random.Random(seed)
    by_cat: dict[str, list[Diagnosis]] = defaultdict(list)
    for item in diagnoses:
        by_cat[item.category].append(item)

    categories = [c for c in ("weak_peak", "no_peak", "blended_peak") if by_cat[c]]
    if not categories:
        return []

    total = len(diagnoses)
    target = min(sample_size, total)
    quotas: dict[str, int] = {}
    remaining = target

    # First pass: proportional with floor of min_per_category when possible.
    for category in categories:
        share = len(by_cat[category]) / total
        quotas[category] = min(
            len(by_cat[category]),
            max(min_per_category, int(round(share * target))),
        )
    # Cap if oversubscribed.
    while sum(quotas.values()) > target:
        largest = max(quotas, key=lambda c: quotas[c])
        if quotas[largest] <= min_per_category and len(categories) > 1:
            # Prefer reducing categories above the minimum.
            candidates = [c for c in categories if quotas[c] > min_per_category]
            if not candidates:
                break
            largest = max(candidates, key=lambda c: quotas[c])
        quotas[largest] -= 1

    # Distribute leftover slots by remaining pool size.
    remaining = target - sum(quotas.values())
    while remaining > 0:
        candidates = [c for c in categories if quotas[c] < len(by_cat[c])]
        if not candidates:
            break
        category = max(candidates, key=lambda c: len(by_cat[c]) - quotas[c])
        quotas[category] += 1
        remaining -= 1

    sampled: list[Diagnosis] = []
    for category in categories:
        pool = list(by_cat[category])
        rng.shuffle(pool)
        sampled.extend(pool[: quotas[category]])
    sampled.sort(key=lambda item: item.pair_id)
    return sampled


def diagnosis_from_details(
    pair_id: int,
    pair: Pair,
    category: str,
    reason: str,
    details: dict[str, object],
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    threshold: float,
    visualization: str = "",
) -> Diagnosis:
    fn_peak_score = details["fn_peak_score"]
    tp_peak_score = details["tp_peak_score"]
    shared_peak_score = details["shared_peak_score"]
    shared_peak = details["shared_peak"]
    assert shared_peak is None or isinstance(shared_peak, tuple)
    return Diagnosis(
        pair_id=pair_id,
        stem=pair.stem,
        fn_x=pair.fn.x,
        fn_y=pair.fn.y,
        tp_x=pair.tp.x,
        tp_y=pair.tp.y,
        distance_px=pair.distance,
        category=category,
        reason=reason,
        fn_nearest_score=float(details["fn_nearest_score"]),
        fn_peak_score=float(fn_peak_score) if fn_peak_score is not None else None,
        tp_peak_score=float(tp_peak_score) if tp_peak_score is not None else None,
        shared_peak_score=(
            float(shared_peak_score) if shared_peak_score is not None else None
        ),
        shared_peak_x=(
            float(x_centers[shared_peak[1]]) if shared_peak is not None else None
        ),
        shared_peak_y=(
            float(y_centers[shared_peak[0]]) if shared_peak is not None else None
        ),
        fn_peak_above_threshold=(
            fn_peak_score is not None and float(fn_peak_score) >= threshold
        ),
        plateau_case=bool(details["plateau_case"]),
        visualization=visualization,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose raw classifier peaks for close FN-TP pairs"
    )
    parser.add_argument(
        "--run_dir",
        default="Results/quad_R_f1_lowmerge_thr_0.4_0.6/0.4",
        help="Threshold result folder containing match_coordinates/",
    )
    parser.add_argument(
        "--image_dir",
        default=r"C:\Users\ksharma12\Desktop\quad",
        help="Full source images",
    )
    parser.add_argument(
        "--annotation_dir",
        default=r"C:\Users\ksharma12\Desktop\quad\annotations",
        help="Source ground-truth center annotations",
    )
    parser.add_argument(
        "--model_path",
        default="models/R/walnut_classifier_best_precision.pth",
    )
    parser.add_argument("--output_dir", default="Results/fn_peak_diagnosis_full")
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.40)
    parser.add_argument("--no_peak_threshold", type=float, default=0.10)
    parser.add_argument("--max_pair_distance", type=float, default=28.0)
    parser.add_argument(
        "--near_radius",
        type=float,
        default=12.0,
        help="Radius around FN/TP used to associate a raw-grid peak",
    )
    parser.add_argument("--window_size", type=int, default=96)
    parser.add_argument(
        "--viz_sample_size",
        type=int,
        default=20,
        help="Number of stratified PNG visualizations to generate",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=PINNED_BATCH_SIZE,
        help=f"Pinned batch size for reproducible scores (default {PINNED_BATCH_SIZE})",
    )
    parser.add_argument(
        "--no_viz",
        action="store_true",
        help="Skip PNG visualization pass",
    )
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    if args.batch_size != PINNED_BATCH_SIZE:
        print(
            f"Warning: batch_size={args.batch_size} differs from pinned "
            f"{PINNED_BATCH_SIZE}; comparisons across runs may not match."
        )

    numeric_info = pin_numerics()

    run_dir = resolve_path(args.run_dir)
    coordinate_dir = run_dir / "match_coordinates"
    image_dir = resolve_path(args.image_dir)
    annotation_dir = resolve_path(args.annotation_dir)
    model_path = resolve_path(args.model_path)
    output_dir = resolve_path(args.output_dir)
    viz_dir = output_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "raw_score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not coordinate_dir.is_dir():
        raise SystemExit(f"match_coordinates folder not found: {coordinate_dir}")
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    pairs, warnings = build_close_pairs(
        coordinate_dir, annotation_dir, args.max_pair_distance
    )
    if not pairs:
        raise SystemExit(
            f"No FN-nearest-TP pairs within {args.max_pair_distance}px in {coordinate_dir}"
        )
    pairs.sort(key=lambda pair: (pair.stem, pair.fn.x, pair.fn.y))

    device = resolve_device(args.device)
    detector = WalnutDetector(
        model_path=str(model_path),
        patch_size=args.patch_size,
        stride=args.stride,
        confidence_threshold=args.threshold,
        device=device,
        cluster_eps=10,
        nms_radius=6,
    )

    print("FN raw-peak diagnosis (full categorization)")
    print(f"Run:          {run_dir}")
    print(f"Coordinates:  {coordinate_dir}")
    print(f"Images:       {image_dir}")
    print(f"Model:        {model_path}")
    print(
        f"Grid:         patch={args.patch_size}, stride={args.stride}, "
        f"batch_size={args.batch_size}, TF32 disabled"
    )
    print(f"Pairs:        {len(pairs)} eligible (<= {args.max_pair_distance}px) — ALL categorized")
    print(f"Viz sample:   {args.viz_sample_size} stratified (after categorization)")
    print(f"Output:       {output_dir}")
    print(f"Numeric pin:  {numeric_info}")

    # ------------------------------------------------------------------
    # Pass A: categorize every eligible pair
    # ------------------------------------------------------------------
    diagnoses: list[Diagnosis] = []
    by_stem: dict[str, list[tuple[int, Pair]]] = defaultdict(list)
    for pair_id, pair in enumerate(pairs, start=1):
        by_stem[pair.stem].append((pair_id, pair))

    score_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    details_cache: dict[int, dict[str, object]] = {}

    for image_index, (stem, stem_pairs) in enumerate(by_stem.items(), start=1):
        print(f"\n[categorize {image_index}/{len(by_stem)}] {stem}: {len(stem_pairs)} pair(s)")
        image, x_centers, y_centers, scores = load_or_generate_scores(
            stem, image_dir, cache_dir, detector, args.batch_size
        )
        score_cache[stem] = (image, x_centers, y_centers, scores)

        for pair_id, pair in stem_pairs:
            category, reason, details = classify_pair(
                pair,
                x_centers,
                y_centers,
                scores,
                args.threshold,
                args.no_peak_threshold,
                args.near_radius,
            )
            details_cache[pair_id] = details
            diagnoses.append(
                diagnosis_from_details(
                    pair_id,
                    pair,
                    category,
                    reason,
                    details,
                    x_centers,
                    y_centers,
                    args.threshold,
                )
            )

    diagnoses.sort(key=lambda item: item.pair_id)
    write_csv(output_dir / "pair_diagnostics_all.csv", diagnoses)

    counts = Counter(item.category for item in diagnoses)
    total = len(diagnoses)
    category_summary = {
        category: {
            "count": counts.get(category, 0),
            "percentage": 100.0 * counts.get(category, 0) / total,
        }
        for category in ("weak_peak", "no_peak", "blended_peak")
    }
    plateau_count = sum(item.plateau_case for item in diagnoses)
    above_threshold = sum(item.fn_peak_above_threshold for item in diagnoses)

    # ------------------------------------------------------------------
    # Pass B: stratified visualization sample
    # ------------------------------------------------------------------
    viz_selected: list[Diagnosis] = []
    if not args.no_viz:
        viz_selected = stratified_sample(
            diagnoses, args.viz_sample_size, args.seed, min_per_category=2
        )
        print(f"\nGenerating {len(viz_selected)} stratified visualizations...")
        for item in viz_selected:
            image, x_centers, y_centers, scores = score_cache[item.stem]
            details = details_cache[item.pair_id]
            pair = Pair(
                item.stem,
                Point(item.fn_x, item.fn_y),
                Point(item.tp_x, item.tp_y),
                item.distance_px,
            )
            path = visualize_pair(
                item.pair_id,
                pair,
                item.category,
                item.reason,
                details,
                image,
                x_centers,
                y_centers,
                scores,
                args.window_size,
                viz_dir,
            )
            item.visualization = str(path)
            # Mirror visualization path back onto the full table entry.
            for full in diagnoses:
                if full.pair_id == item.pair_id:
                    full.visualization = str(path)
                    break
            print(
                f"  viz pair {item.pair_id:04d}: {item.category} "
                f"d={item.distance_px:.1f}px -> {path.name}"
            )
        write_csv(output_dir / "pair_diagnostics_viz_sample.csv", viz_selected)

    # Rewrite full CSV after optional viz path updates.
    write_csv(output_dir / "pair_diagnostics_all.csv", diagnoses)

    summary = {
        "inputs": {
            "run_dir": str(run_dir),
            "coordinate_dir": str(coordinate_dir),
            "image_dir": str(image_dir),
            "annotation_dir": str(annotation_dir),
            "model_path": str(model_path),
        },
        "configuration": {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "batch_size": args.batch_size,
            "threshold": args.threshold,
            "no_peak_threshold": args.no_peak_threshold,
            "max_pair_distance": args.max_pair_distance,
            "near_radius": args.near_radius,
            "window_size": args.window_size,
            "viz_sample_size": len(viz_selected),
            "seed": args.seed,
            "numeric_pinning": numeric_info,
            "raw_score_stage": (
                "softmax walnut probability before map averaging, threshold, NMS, or DBSCAN"
            ),
            "tp_coordinate_semantics": "final matched detection center from match_coordinates",
            "fn_coordinate_semantics": "unmatched ground-truth center from match_coordinates",
            "categorization_scope": "all eligible pairs",
            "visualization_scope": "stratified sample after full categorization",
        },
        "eligible_pair_count": len(pairs),
        "categorized_pair_count": total,
        "categories": category_summary,
        "plateau_case": {
            "count": plateau_count,
            "percentage": 100.0 * plateau_count / total if total else 0.0,
            "definition": (
                "pair has at least one local_maxima cell near FN/TP/midpoint that "
                "shares exact float equality with an adjacent peak cell"
            ),
        },
        "fn_peak_above_threshold": {
            "count": above_threshold,
            "percentage": 100.0 * above_threshold / total if total else 0.0,
        },
        "viz_sample_pair_ids": [item.pair_id for item in viz_selected],
        "viz_sample_category_counts": dict(Counter(item.category for item in viz_selected)),
        "annotation_validation_warnings": warnings,
        "pairs": [asdict(item) for item in diagnoses],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print(f"FINAL CATEGORY PERCENTAGES  (n={total} eligible pairs)")
    print("=" * 60)
    for category in ("weak_peak", "no_peak", "blended_peak"):
        entry = category_summary[category]
        print(
            f"{category:13s}: {entry['count']:4d}/{total} "
            f"({entry['percentage']:.1f}%)"
        )
    print(
        f"plateau_case : {plateau_count:4d}/{total} "
        f"({100.0 * plateau_count / total:.1f}%)"
    )
    print(
        f"FN peaks >= {args.threshold:.2f}: {above_threshold}/{total} "
        f"({100.0 * above_threshold / total:.1f}%)"
    )
    if viz_selected:
        print(
            f"\nViz sample ({len(viz_selected)}): "
            f"{dict(Counter(item.category for item in viz_selected))}"
        )
        print(f"Viz folder: {viz_dir}")
    print(f"\nSaved {output_dir / 'summary.json'}")
    print(f"Saved {output_dir / 'pair_diagnostics_all.csv'}")


if __name__ == "__main__":
    main()
