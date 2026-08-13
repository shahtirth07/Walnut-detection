#!/usr/bin/env python3
"""Build clean close-pair triplets and fine-tune with a ranking objective.

The deployed detector uses 24x24 input tensors (WalnutDetector resizes to its
patch_size, not to 32). Triplet patches therefore use 24x24. To avoid false
ranking constraints, a pair is excluded if any third GT center falls inside
the stricter 32x32 neighborhood centered at the pair midpoint.

Each optimization step mixes:
  - 64 original classification samples (focal loss)
  - 16 clean triplets (hinge ranking loss)

Ranking:
  max(0, midpoint_log_odds - min(endpoint_log_odds) + margin)
where margin=1.0 logit by default and total loss is:
  classification_loss + 0.5 * ranking_loss
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from binary_classifier import (
    AugmentationTransform,
    BinaryWalnutDataset,
    FocalLoss,
    WalnutClassifier,
    calculate_class_weights,
)
from device_utils import add_device_argument, resolve_device
from diagnose_fn_raw_peaks import find_image, load_annotation_points, pin_numerics, resolve_path


SEED = 42


@dataclass(frozen=True)
class TripletRecord:
    triplet_id: int
    stem: str
    walnut_1_x: int
    walnut_1_y: int
    walnut_2_x: int
    walnut_2_y: int
    midpoint_x: float
    midpoint_y: float
    distance_px: float
    distance_bin: str
    walnut_1_path: str
    walnut_2_path: str
    midpoint_path: str


class TripletPatchDataset(Dataset):
    def __init__(self, records: list[TripletRecord], patch_size: int) -> None:
        self.records = records
        self.transform = AugmentationTransform(patch_size, training=False)

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, path: str) -> torch.Tensor:
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Could not load triplet patch: {path}")
        return self.transform(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[index]
        return (
            self._load(record.walnut_1_path),
            self._load(record.walnut_2_path),
            self._load(record.midpoint_path),
        )


def distance_bin(distance: float) -> str:
    if 8 <= distance < 14:
        return "8-14px"
    if 14 <= distance < 21:
        return "14-21px"
    if 21 <= distance <= 28:
        return "21-28px"
    return "other"


def crop_bounds(center_x: float, center_y: float, size: int) -> tuple[int, int, int, int]:
    x0 = int(round(center_x - size / 2))
    y0 = int(round(center_y - size / 2))
    return x0, y0, x0 + size, y0 + size


def centered_crop(
    image: np.ndarray, center_x: float, center_y: float, size: int
) -> np.ndarray | None:
    x0, y0, x1, y1 = crop_bounds(center_x, center_y, size)
    height, width = image.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None
    return image[y0:y1, x0:x1].copy()


def third_center_in_midpoint_neighborhood(
    points: list[tuple[int, int]],
    first: tuple[int, int],
    second: tuple[int, int],
    midpoint_x: float,
    midpoint_y: float,
    exclusion_size: int,
) -> bool:
    x0, y0, x1, y1 = crop_bounds(midpoint_x, midpoint_y, exclusion_size)
    return any(
        point not in (first, second) and x0 <= point[0] < x1 and y0 <= point[1] < y1
        for point in points
    )


def build_triplets(
    train_stems: list[str],
    image_dir: Path,
    annotation_dir: Path,
    output_dir: Path,
    patch_size: int,
    exclusion_size: int,
    min_distance: float,
    max_distance: float,
) -> tuple[list[TripletRecord], dict[str, object]]:
    roots = {
        "walnut_1": output_dir / "hard_examples" / "walnut_1",
        "walnut_2": output_dir / "hard_examples" / "walnut_2",
        "midpoint": output_dir / "hard_examples" / "midpoint",
    }
    for directory in roots.values():
        directory.mkdir(parents=True, exist_ok=True)

    records: list[TripletRecord] = []
    rejection_counts: Counter[str] = Counter()
    candidate_bins: Counter[str] = Counter()
    accepted_bins: Counter[str] = Counter()

    for stem in tqdm(train_stems, desc="Building clean triplets", unit="image"):
        points = sorted(load_annotation_points(annotation_dir / f"{stem}.txt"))
        image = cv2.imread(str(find_image(image_dir, stem)))
        if image is None:
            raise ValueError(f"Could not load image for {stem}")

        for index, first in enumerate(points):
            for second in points[index + 1 :]:
                distance = math.hypot(second[0] - first[0], second[1] - first[1])
                if not min_distance <= distance <= max_distance:
                    continue

                label = distance_bin(distance)
                candidate_bins[label] += 1
                midpoint_x = (first[0] + second[0]) / 2
                midpoint_y = (first[1] + second[1]) / 2

                if third_center_in_midpoint_neighborhood(
                    points,
                    first,
                    second,
                    midpoint_x,
                    midpoint_y,
                    exclusion_size,
                ):
                    rejection_counts["third_gt_in_32px_midpoint_neighborhood"] += 1
                    continue

                patches = {
                    "walnut_1": centered_crop(image, first[0], first[1], patch_size),
                    "walnut_2": centered_crop(image, second[0], second[1], patch_size),
                    "midpoint": centered_crop(image, midpoint_x, midpoint_y, patch_size),
                }
                if any(patch is None for patch in patches.values()):
                    rejection_counts["patch_crosses_image_boundary"] += 1
                    continue

                triplet_id = len(records) + 1
                basename = f"triplet_{triplet_id:05d}_{stem}_d{distance:.1f}"
                paths = {
                    key: roots[key] / f"{basename}_{key}.png"
                    for key in roots
                }
                for key, patch in patches.items():
                    assert patch is not None
                    if not cv2.imwrite(str(paths[key]), patch):
                        raise IOError(f"Failed to write {paths[key]}")

                records.append(
                    TripletRecord(
                        triplet_id=triplet_id,
                        stem=stem,
                        walnut_1_x=first[0],
                        walnut_1_y=first[1],
                        walnut_2_x=second[0],
                        walnut_2_y=second[1],
                        midpoint_x=midpoint_x,
                        midpoint_y=midpoint_y,
                        distance_px=distance,
                        distance_bin=label,
                        walnut_1_path=str(paths["walnut_1"]),
                        walnut_2_path=str(paths["walnut_2"]),
                        midpoint_path=str(paths["midpoint"]),
                    )
                )
                accepted_bins[label] += 1

    manifest_path = output_dir / "triplet_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)

    summary: dict[str, object] = {
        "train_images": len(train_stems),
        "patch_size": patch_size,
        "third_center_exclusion_size": exclusion_size,
        "distance_range_px": [min_distance, max_distance],
        "candidate_count": sum(candidate_bins.values()),
        "accepted_count": len(records),
        "candidate_distance_bins": dict(candidate_bins),
        "accepted_distance_bins": dict(accepted_bins),
        "rejections": dict(rejection_counts),
        "manifest": str(manifest_path),
    }
    (output_dir / "triplet_build_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return records, summary


def load_existing_manifest(path: Path) -> list[TripletRecord]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result: list[TripletRecord] = []
    for row in rows:
        result.append(
            TripletRecord(
                triplet_id=int(row["triplet_id"]),
                stem=row["stem"],
                walnut_1_x=int(row["walnut_1_x"]),
                walnut_1_y=int(row["walnut_1_y"]),
                walnut_2_x=int(row["walnut_2_x"]),
                walnut_2_y=int(row["walnut_2_y"]),
                midpoint_x=float(row["midpoint_x"]),
                midpoint_y=float(row["midpoint_y"]),
                distance_px=float(row["distance_px"]),
                distance_bin=row["distance_bin"],
                walnut_1_path=row["walnut_1_path"],
                walnut_2_path=row["walnut_2_path"],
                midpoint_path=row["midpoint_path"],
            )
        )
    return result


@torch.inference_mode()
def validate_classifier(
    model: WalnutClassifier,
    loader: DataLoader,
    criterion: FocalLoss,
    device: str,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    labels_all: list[int] = []
    predictions_all: list[int] = []
    probabilities_all: list[float] = []
    for images, labels in tqdm(loader, desc="Validating", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        losses.append(float(criterion(logits, labels).item()))
        probabilities = torch.softmax(logits, dim=1)[:, 1]
        predictions = torch.argmax(logits, dim=1)
        labels_all.extend(labels.cpu().tolist())
        predictions_all.extend(predictions.cpu().tolist())
        probabilities_all.extend(probabilities.cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(labels_all, predictions_all)),
        "precision": float(precision_score(labels_all, predictions_all, zero_division=0)),
        "recall": float(recall_score(labels_all, predictions_all, zero_division=0)),
        "f1": float(f1_score(labels_all, predictions_all, zero_division=0)),
        "auc": float(roc_auc_score(labels_all, probabilities_all)),
    }


@torch.inference_mode()
def evaluate_ranking(
    model: WalnutClassifier,
    loader: DataLoader,
    device: str,
    margin: float,
) -> dict[str, float]:
    model.eval()
    ordering_ok = 0
    margin_ok = 0
    count = 0
    gaps: list[float] = []
    for first, second, midpoint in tqdm(loader, desc="Ranking check", leave=False):
        batch = torch.cat((first, second, midpoint), dim=0).to(device)
        logits = model(batch)
        batch_size = first.shape[0]
        log_odds = logits[:, 1] - logits[:, 0]
        first_score, second_score, midpoint_score = torch.split(
            log_odds, batch_size
        )
        endpoint_min = torch.minimum(first_score, second_score)
        gap = endpoint_min - midpoint_score
        ordering_ok += int((gap > 0).sum().item())
        margin_ok += int((gap >= margin).sum().item())
        count += batch_size
        gaps.extend(gap.cpu().tolist())
    return {
        "count": count,
        "ordering_satisfied_percentage": 100.0 * ordering_ok / count,
        "margin_satisfied_percentage": 100.0 * margin_ok / count,
        "mean_logit_gap": float(np.mean(gaps)),
        "median_logit_gap": float(np.median(gaps)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gap-ranking fine-tuning")
    parser.add_argument("--dataset_dir", default="output/dataset_quad_R")
    parser.add_argument("--split_file", default="output/dataset_quad_R/split.json")
    parser.add_argument("--image_dir", default=r"C:\Users\ksharma12\Desktop\quad")
    parser.add_argument(
        "--annotation_dir", default=r"C:\Users\ksharma12\Desktop\quad\annotations"
    )
    parser.add_argument(
        "--pretrained", default="models/R/walnut_classifier_best_precision.pth"
    )
    parser.add_argument(
        "--output_model", default="models/R/walnut_classifier_gapfinetune_v1.pth"
    )
    parser.add_argument("--output_dir", default="Results/gap_finetune")
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--third_center_exclusion_size", type=int, default=32)
    parser.add_argument("--min_distance", type=float, default=8.0)
    parser.add_argument("--max_distance", type=float, default=28.0)
    parser.add_argument("--classification_batch_size", type=int, default=64)
    parser.add_argument("--triplet_batch_size", type=int, default=16)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--ranking_weight", type=float, default=0.5)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--reuse_triplets", action="store_true")
    add_device_argument(parser, default="auto")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    pin_numerics()

    dataset_dir = resolve_path(args.dataset_dir)
    split_file = resolve_path(args.split_file)
    image_dir = resolve_path(args.image_dir)
    annotation_dir = resolve_path(args.annotation_dir)
    pretrained = resolve_path(args.pretrained)
    output_model = resolve_path(args.output_model)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    split = json.loads(split_file.read_text(encoding="utf-8"))

    manifest_path = output_dir / "triplet_manifest.csv"
    if args.reuse_triplets and manifest_path.is_file():
        records = load_existing_manifest(manifest_path)
        build_summary = json.loads(
            (output_dir / "triplet_build_summary.json").read_text(encoding="utf-8")
        )
    else:
        records, build_summary = build_triplets(
            split["train"],
            image_dir,
            annotation_dir,
            output_dir,
            args.patch_size,
            args.third_center_exclusion_size,
            args.min_distance,
            args.max_distance,
        )
    if len(records) < 200:
        raise SystemExit(f"Only {len(records)} clean triplets; refusing to fine-tune")

    train_positive = dataset_dir / "train" / "positive"
    train_negative = dataset_dir / "train" / "negative"
    val_positive = dataset_dir / "val" / "positive"
    val_negative = dataset_dir / "val" / "negative"

    train_dataset = BinaryWalnutDataset(
        str(train_positive),
        str(train_negative),
        transform=AugmentationTransform(args.patch_size, training=True),
        augment=True,
    )
    val_dataset = BinaryWalnutDataset(
        str(val_positive),
        str(val_negative),
        transform=AugmentationTransform(args.patch_size, training=False),
        augment=False,
    )
    triplet_dataset = TripletPatchDataset(records, args.patch_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.classification_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.classification_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    triplet_loader = DataLoader(
        triplet_dataset,
        batch_size=args.triplet_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    ranking_eval_loader = DataLoader(
        triplet_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    device = resolve_device(args.device)
    model = WalnutClassifier(input_size=args.patch_size, num_classes=2, dropout_rate=0.5)
    checkpoint = torch.load(pretrained, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    model.load_state_dict(state)
    model.to(device)

    class_weights = calculate_class_weights(
        len(train_dataset.positive_files),
        len(train_dataset.negative_files),
        device,
    )
    classification_criterion = FocalLoss(gamma=2.0, alpha=class_weights)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )

    baseline_validation = validate_classifier(
        model, val_loader, classification_criterion, device
    )
    baseline_ranking = evaluate_ranking(
        model, ranking_eval_loader, device, args.margin
    )

    print("=" * 70)
    print("GAP RANKING FINE-TUNE")
    print("=" * 70)
    print(f"Clean triplets:       {len(records)}")
    print(
        f"Mixed batch per step: {args.classification_batch_size} original samples + "
        f"{args.triplet_batch_size} triplets"
    )
    print(
        f"Loss: focal_classification + {args.ranking_weight} * "
        f"hinge_ranking(margin={args.margin} logit)"
    )
    print(f"Epochs / LR:          {args.epochs} / {args.learning_rate}")
    print(f"Starting checkpoint:  {pretrained}")
    print(f"Output checkpoint:    {output_model}")
    print(f"Baseline val:         {baseline_validation}")
    print(f"Baseline ranking:     {baseline_ranking}")

    history: list[dict[str, object]] = []
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        triplet_iterator = iter(triplet_loader)
        total_losses: list[float] = []
        classification_losses: list[float] = []
        ranking_losses: list[float] = []
        ordering_satisfied = 0
        margin_satisfied = 0
        triplet_count = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="step")
        for classification_images, classification_labels in progress:
            try:
                first, second, midpoint = next(triplet_iterator)
            except StopIteration:
                triplet_iterator = iter(triplet_loader)
                first, second, midpoint = next(triplet_iterator)

            classification_images = classification_images.to(device)
            classification_labels = classification_labels.to(device)
            first = first.to(device)
            second = second.to(device)
            midpoint = midpoint.to(device)

            optimizer.zero_grad(set_to_none=True)
            classification_logits = model(classification_images)
            classification_loss = classification_criterion(
                classification_logits, classification_labels
            )

            triplet_batch = torch.cat((first, second, midpoint), dim=0)
            triplet_logits = model(triplet_batch)
            batch_size = first.shape[0]
            log_odds = triplet_logits[:, 1] - triplet_logits[:, 0]
            first_score, second_score, midpoint_score = torch.split(
                log_odds, batch_size
            )
            endpoint_min = torch.minimum(first_score, second_score)
            gaps = endpoint_min - midpoint_score
            ranking_loss = torch.relu(args.margin - gaps).mean()
            loss = classification_loss + args.ranking_weight * ranking_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_losses.append(float(loss.item()))
            classification_losses.append(float(classification_loss.item()))
            ranking_losses.append(float(ranking_loss.item()))
            ordering_satisfied += int((gaps > 0).sum().item())
            margin_satisfied += int((gaps >= args.margin).sum().item())
            triplet_count += batch_size
            progress.set_postfix(
                loss=f"{np.mean(total_losses[-20:]):.4f}",
                rank=f"{np.mean(ranking_losses[-20:]):.4f}",
            )

        validation = validate_classifier(
            model, val_loader, classification_criterion, device
        )
        ranking = evaluate_ranking(
            model, ranking_eval_loader, device, args.margin
        )
        epoch_record: dict[str, object] = {
            "epoch": epoch,
            "train_total_loss": float(np.mean(total_losses)),
            "train_classification_loss": float(np.mean(classification_losses)),
            "train_ranking_loss": float(np.mean(ranking_losses)),
            "train_ordering_satisfied_percentage": (
                100.0 * ordering_satisfied / triplet_count
            ),
            "train_margin_satisfied_percentage": (
                100.0 * margin_satisfied / triplet_count
            ),
            "validation": validation,
            "ranking": ranking,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, indent=2))

        if float(validation["f1"]) > best_f1:
            best_f1 = float(validation["f1"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_acc": validation["accuracy"] * 100.0,
                    "precision": validation["precision"],
                    "recall": validation["recall"],
                    "f1": validation["f1"],
                    "metrics": validation,
                    "gap_ranking_config": {
                        "patch_size": args.patch_size,
                        "third_center_exclusion_size": args.third_center_exclusion_size,
                        "classification_batch_size": args.classification_batch_size,
                        "triplet_batch_size": args.triplet_batch_size,
                        "margin_logit": args.margin,
                        "ranking_weight": args.ranking_weight,
                        "learning_rate": args.learning_rate,
                        "triplet_count": len(records),
                    },
                    "source_checkpoint": str(pretrained),
                },
                output_model,
            )
            print(f"Saved best validation-F1 checkpoint: {output_model}")

    run_summary = {
        "triplet_build": build_summary,
        "configuration": {
            "patch_size": args.patch_size,
            "third_center_exclusion_size": args.third_center_exclusion_size,
            "classification_batch_size": args.classification_batch_size,
            "triplet_batch_size": args.triplet_batch_size,
            "margin_logit": args.margin,
            "margin_odds_ratio": math.exp(args.margin),
            "ranking_weight": args.ranking_weight,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "checkpoint_selection": "highest original-validation F1",
        },
        "baseline_validation": baseline_validation,
        "baseline_ranking": baseline_ranking,
        "history": history,
        "best_validation_f1": best_f1,
        "output_model": str(output_model),
    }
    (output_dir / "fine_tune_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    print(f"Saved fine-tune summary: {output_dir / 'fine_tune_summary.json'}")


if __name__ == "__main__":
    main()
