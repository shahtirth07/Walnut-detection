#!/usr/bin/env python3
"""Compare raw confidence distributions: original vs gapfinetune_v1.

Uses whole-image sliding-window score grids already cached for the 32 test
stems (every patch center, not just the 778 target pairs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from diagnose_fn_raw_peaks import resolve_path


PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def load_all_scores(cache_dir: Path, patch_size: int, stride: int, batch_size: int) -> np.ndarray:
    pattern = f"*_p{patch_size}_s{stride}_b{batch_size}_notf32.npz"
    files = sorted(cache_dir.glob(pattern))
    if not files:
        raise SystemExit(f"No score caches matching {pattern} under {cache_dir}")
    chunks = [np.load(path)["scores"].ravel().astype(np.float64) for path in files]
    return np.concatenate(chunks), [path.name for path in files]


def summarize(scores: np.ndarray) -> dict[str, float]:
    return {
        "n": int(scores.size),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "fraction_ge_0.4": float((scores >= 0.4).mean()),
        "fraction_ge_0.5": float((scores >= 0.5).mean()),
        "fraction_ge_0.6": float((scores >= 0.6).mean()),
        "fraction_ge_0.7": float((scores >= 0.7).mean()),
        **{f"p{p}": float(np.percentile(scores, p)) for p in PERCENTILES},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original_cache",
        default="Results/fn_peak_diagnosis_full/raw_score_cache",
    )
    parser.add_argument(
        "--finetuned_cache",
        default="Results/gap_finetune/raw_score_cache",
    )
    parser.add_argument(
        "--output",
        default="Results/gap_finetune/score_distribution_comparison.json",
    )
    parser.add_argument("--patch_size", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    original_cache = resolve_path(args.original_cache)
    finetuned_cache = resolve_path(args.finetuned_cache)
    output = resolve_path(args.output)

    original_scores, original_files = load_all_scores(
        original_cache, args.patch_size, args.stride, args.batch_size
    )
    finetuned_scores, finetuned_files = load_all_scores(
        finetuned_cache, args.patch_size, args.stride, args.batch_size
    )

    shared = sorted(set(original_files) & set(finetuned_files))
    if not shared:
        raise SystemExit("No overlapping cached stems between original and fine-tuned")

    # Pairwise deltas on shared stems only (same patch grid geometry).
    paired_deltas: list[np.ndarray] = []
    for name in shared:
        o = np.load(original_cache / name)["scores"].ravel().astype(np.float64)
        f = np.load(finetuned_cache / name)["scores"].ravel().astype(np.float64)
        if o.shape != f.shape:
            continue
        paired_deltas.append(f - o)
    deltas = np.concatenate(paired_deltas) if paired_deltas else np.array([])

    original_summary = summarize(original_scores)
    finetuned_summary = summarize(finetuned_scores)
    delta_summary: dict[str, object] = {
        "shared_stems": len(shared),
        "paired_patch_count": int(deltas.size),
        "mean_delta": float(deltas.mean()) if deltas.size else None,
        "median_delta": float(np.median(deltas)) if deltas.size else None,
        "fraction_increased": float((deltas > 0).mean()) if deltas.size else None,
        "fraction_increased_by_0.05": float((deltas >= 0.05).mean()) if deltas.size else None,
        "fraction_increased_by_0.10": float((deltas >= 0.10).mean()) if deltas.size else None,
    }
    if deltas.size:
        for p in PERCENTILES:
            delta_summary[f"delta_p{p}"] = float(np.percentile(deltas, p))

    report = {
        "scope": (
            "All sliding-window patch scores from cached full-image grids "
            f"(patch={args.patch_size}, stride={args.stride}) on the "
            f"{len(shared)} overlapping test stems"
        ),
        "original": original_summary,
        "gapfinetune_v1": finetuned_summary,
        "paired_delta_finetuned_minus_original": delta_summary,
        "mean_shift": finetuned_summary["mean"] - original_summary["mean"],
        "median_shift": finetuned_summary["p50"] - original_summary["p50"],
        "fraction_ge_0.4_shift": (
            finetuned_summary["fraction_ge_0.4"] - original_summary["fraction_ge_0.4"]
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 64)
    print("RAW SCORE DISTRIBUTION COMPARISON (whole-image patch grids)")
    print("=" * 64)
    print(f"Shared stems: {len(shared)}")
    print(f"Original patches:   {original_summary['n']:,}")
    print(f"Fine-tuned patches: {finetuned_summary['n']:,}")
    print()
    print(f"{'metric':22s} {'original':>12s} {'gap_v1':>12s} {'delta':>12s}")
    for key in ("mean", "p50", "p75", "p90", "p95", "p99", "fraction_ge_0.4", "fraction_ge_0.5"):
        o = original_summary[key]
        f = finetuned_summary[key]
        print(f"{key:22s} {o:12.4f} {f:12.4f} {f - o:+12.4f}")
    if deltas.size:
        print()
        print("Paired per-patch deltas (fine - original):")
        print(f"  mean={deltas.mean():+.4f}  median={np.median(deltas):+.4f}")
        print(
            f"  % increased: {100*(deltas>0).mean():.1f}%  "
            f"| >=+0.05: {100*(deltas>=0.05).mean():.1f}%  "
            f"| >=+0.10: {100*(deltas>=0.10).mean():.1f}%"
        )
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
