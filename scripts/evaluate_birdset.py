#!/usr/bin/env python3
"""Evaluate the pretrained BirdCODE checkpoint on a reproducible BirdSet subset.

Run from the repository root (after installing requirements.txt):

    python scripts/evaluate_birdset.py

The first run downloads ~2.5 GB (BirdCODE ~1.1 GB + sampled BirdSet WAVs) and
on an Apple M-series CPU takes roughly 7–10 minutes for the default 2.8k
clips after the download. The resulting JSON/CSV files are written to ``artifacts/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from bird_voice_detect.birdset import (
    DEFAULT_SEED,
    LABELLED_PER_SPLIT,
    NO_CALL_PER_SPLIT,
    SPLITS,
    build_eval_manifest,
    download_manifest_audio,
    save_manifest,
)
from bird_voice_detect.evaluation import evaluate_manifest, save_evaluation
from bird_voice_detect.paths import ARTIFACTS_DIR, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labelled-per-split", type=int, default=LABELLED_PER_SPLIT)
    parser.add_argument("--no-call-per-split", type=int, default=NO_CALL_PER_SPLIT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--full-splits",
        nargs="*",
        default=["NBP"],
        help="BirdSet splits evaluated in full instead of sampled (default: NBP).",
    )
    parser.add_argument("--device", default=None, help="cpu / cuda / mps (default: auto)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--download-only", action="store_true", help="Only prepare the manifest and audio cache.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    full_splits = [s for s in args.full_splits if s in SPLITS]

    print("Собираю детерминированную выборку BirdSet test_5s...")
    manifest, classes = build_eval_manifest(
        labelled_per_split=args.labelled_per_split,
        no_call_per_split=args.no_call_per_split,
        seed=args.seed,
        full_splits=full_splits,
    )
    manifest_path = save_manifest(manifest, out_dir / "birdset_eval_manifest.csv")
    classes_path = out_dir / "birdset_split_classes.json"
    classes_path.write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Манифест: {len(manifest)} клипов, "
        f"размеченных={int((~manifest['is_no_call']).sum())}, "
        f"без разметки={int(manifest['is_no_call'].sum())}; "
        f"классов в полных сплитах={sum(len(v) for v in classes.values())}, "
        f"уникальных={len(set().union(*classes.values()))}"
    )

    manifest = download_manifest_audio(manifest)
    print(f"Аудио готово: {len(manifest)} файлов; манифест: {manifest_path}")
    if args.download_only:
        return

    from bird_voice_detect.recognizer import BirdCodeRecognizer

    recognizer = BirdCodeRecognizer(device=args.device)
    result = evaluate_manifest(
        recognizer,
        manifest,
        classes,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        design={
            "seed": args.seed,
            "labelled_per_split_cap": args.labelled_per_split,
            "no_call_per_split": args.no_call_per_split,
            "full_splits": full_splits,
        },
    )
    save_evaluation(result, output_dir=out_dir)

    overall = result.metrics["overall"]
    print("\n=== BirdSet test_5s summary ===")
    print(
        f"Клипов: {overall['n_clips_total']} (размеченных {overall['n_labelled']}, "
        f"no-call {overall['n_no_call']}); сплитов: {overall['n_splits']}"
    )
    print(
        f"Top-1: {overall['top1_accuracy'] * 100:.2f}% "
        f"(95% CI {overall['top1_ci95_low'] * 100:.1f}–{overall['top1_ci95_high'] * 100:.1f}%), "
        f"Top-3: {overall['top3_accuracy'] * 100:.2f}%, "
        f"Top-5: {overall['top5_accuracy'] * 100:.2f}%"
    )
    print(f"Macro AP (среднее по сплитам): {overall['macro_ap_mean_over_splits']:.3f}")
    print(f"Покрытие классов BirdSet моделью: {overall['gt_coverage'] * 100:.1f}%")
    print(f"Готово за {result.runtime_seconds / 60:.1f} мин. Результаты: {out_dir}")


if __name__ == "__main__":
    main()
