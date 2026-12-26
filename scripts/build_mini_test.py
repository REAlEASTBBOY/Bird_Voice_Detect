#!/usr/bin/env python3
"""Create the small, self-contained BirdSet smoke-test used by the Gradio UI.

It copies 4 labelled test clips per split (32 clips, ~6 MB) from the downloaded
evaluation cache to ``data/mini_birdset/`` and writes a portable manifest.
The clips are part of the public BirdSet test_5s data (CC BY 4.0 / CC0).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from bird_voice_detect.birdset import (
    MANIFEST_PATH,
    SPLITS,
    local_audio_path,
    parse_labels,
    save_manifest,
)

MINI_DIR = PROJECT_ROOT / "data" / "mini_birdset"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--per-split", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    manifest["labels"] = manifest["labels"].map(parse_labels)
    manifest = manifest.loc[~manifest["is_no_call"].astype(bool)]
    parts = []
    for split in SPLITS:
        group = manifest.loc[manifest["split"] == split]
        if group.empty:
            continue
        parts.append(group.sample(n=min(args.per_split, len(group)), random_state=args.seed))
    chosen = (
        pd.concat(parts, ignore_index=True).sort_values(["split", "id"]).reset_index(drop=True)
    )

    mini = chosen[["split", "id", "is_no_call", "labels", "license", "source"]].copy()
    mini["audio_file"] = "audio/" + mini["split"] + "/" + mini["id"] + ".wav"
    audio_dir = MINI_DIR / "audio"
    for _, row in chosen.iterrows():
        source = local_audio_path(row)
        target = audio_dir / row["split"] / f"{row['id']}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)

    save_manifest(mini, MINI_DIR / "manifest.csv")
    print(f"Сохранено {len(mini)} клипов в {MINI_DIR}")
    print(mini.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
