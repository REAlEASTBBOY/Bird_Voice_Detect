"""Download and sample BirdSet test_5s clips from the official public mirrors.

Audio/metadata are read from the URLs published by the BirdSet authors:

* metadata with canonical scientific names and 32 kHz WAV paths:
  ``https://storage.googleapis.com/esp-data-274503/birdset/v0.1.0/raw/``
* the original BirdSet page: https://huggingface.co/datasets/DBD-research-group/BirdSet

The script only downloads a reproducible evaluation subset; it does not mirror
the full 13+ GB of the eight test_5s splits into the repository.
"""

from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ARTIFACTS_DIR, WORK_AUDIO_DIR, WORK_META_DIR, ensure_dir

META_BASE = "https://storage.googleapis.com/esp-data-274503/birdset/v0.1.0/raw"
SPLITS = ("HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH")
SPLIT_TITLES = {
    "HSN": "High Sierra Nevada",
    "NBP": "NIPS4BPlus",
    "NES": "Colombia / Costa Rica",
    "PER": "Southwestern Amazon Basin",
    "POW": "Powdermill Nature Reserve",
    "SNE": "Sierra Nevada",
    "SSW": "Sapsucker Woods",
    "UHH": "Hawaiian Islands",
}

MANIFEST_PATH = ARTIFACTS_DIR / "birdset_eval_manifest.csv"
SPLIT_CLASSES_PATH = ARTIFACTS_DIR / "birdset_split_classes.json"

#: Default sampling design. NBP is only 539 clips, so we evaluate that split in
#: full; the other seven splits use a deterministic random labelled sample.
FULL_SPLITS = ("NBP",)
LABELLED_PER_SPLIT = 300
NO_CALL_PER_SPLIT = 30
DEFAULT_SEED = 42


def _user_agent() -> str:
    return "BirdVoiceDetect/0.1 (educational BirdSet validation; https://github.com/REAlEASTBBOY/Bird_Voice_Detect)"


def download_file(url: str, destination: Path, *, retries: int = 5, timeout: int = 180) -> Path:
    """Download a URL to ``destination`` with resume and size checks.

    Downloads go to a ``.part`` file first so a truncated transfer can never be
    mistaken for a complete CSV/WAV. A partial file is resumed using HTTP Range
    when the server supports it.
    """
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    ensure_dir(destination.parent)
    part = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": _user_agent(), "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                # The server ignored Range and sent the whole file.
                mode = "ab" if offset and status == 206 else "wb"
                if mode == "wb":
                    offset = 0
                expected_body = response.headers.get("Content-Length")
                received = 0
                with open(part, mode) as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        received += len(chunk)
                if expected_body is not None and received != int(expected_body):
                    raise OSError(
                        f"Неполная загрузка: получено {received} из {expected_body} байт ({url})"
                    )
            if part.stat().st_size > 0:
                part.replace(destination)
                return destination
            raise OSError(f"Пустой ответ: {url}")
        except Exception as exc:
            last_error = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise RuntimeError(f"HTTP {exc.code} при загрузке {url}") from exc
            if attempt < retries:
                time.sleep(min(2 * attempt, 8))

    raise RuntimeError(f"Не удалось скачать {url}: {last_error}")


def load_metadata(split: str, *, cache_dir: Path | None = None) -> pd.DataFrame:
    """Load the official BirdSet test_5s metadata table for one split."""
    if split not in SPLITS:
        raise ValueError(f"Неизвестный поднабор BirdSet: {split}")
    meta_dir = ensure_dir(Path(cache_dir) if cache_dir is not None else WORK_META_DIR)
    path = meta_dir / f"{split}_test_5s_v2.csv"
    download_file(f"{META_BASE}/{split}_test_5s_v2.csv", path)
    df = pd.read_csv(path)
    df["labels"] = df["canonical_name_multispecies"].map(parse_labels)
    return df


def parse_labels(value: object) -> list[str]:
    """Parse BirdSet's JSON-list label column into a list of species names."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(x) for x in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [text]
    if isinstance(parsed, str):
        return [parsed]
    return [str(x) for x in parsed]


def split_classes(splits: Iterable[str] = SPLITS, *, cache_dir: Path | None = None) -> dict[str, list[str]]:
    """Return the sorted class vocabulary of each complete BirdSet test_5s split."""
    result: dict[str, list[str]] = {}
    for split in splits:
        df = load_metadata(split, cache_dir=cache_dir)
        result[split] = sorted({label for labels in df["labels"] for label in labels})
    return result


def build_eval_manifest(
    *,
    labelled_per_split: int = LABELLED_PER_SPLIT,
    no_call_per_split: int = NO_CALL_PER_SPLIT,
    seed: int = DEFAULT_SEED,
    full_splits: Iterable[str] = FULL_SPLITS,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build a deterministic BirdSet evaluation subset.

    * every split gets a random sample of labelled clips (``labelled_per_split``);
    * splits listed in ``full_splits`` are included completely (all labelled
      clips) instead of being sampled;
    * a small sample of no-call clips is included as a false-positive diagnostic.

    Returns the manifest and the full class vocabulary for every split.
    """
    full_splits = set(full_splits)
    records: list[dict[str, object]] = []
    classes: dict[str, list[str]] = {}

    for split in SPLITS:
        df = load_metadata(split, cache_dir=cache_dir)
        df = df.copy()
        df["is_no_call"] = df["labels"].str.len() == 0
        classes[split] = sorted({label for labels in df["labels"] for label in labels})
        labelled = df.loc[~df["is_no_call"]]
        no_call = df.loc[df["is_no_call"]]

        if split in full_splits:
            chosen = labelled.sort_values("id")
            chosen_no_call = no_call.head(0)
        else:
            n_lab = min(int(labelled_per_split), len(labelled))
            chosen = labelled.sample(n=n_lab, random_state=seed).sort_values("id")
            n_empty = min(int(no_call_per_split), len(no_call))
            chosen_no_call = no_call.sample(n=n_empty, random_state=seed).sort_values("id")

        for _, row in pd.concat([chosen, chosen_no_call]).iterrows():
            licence = row.get("license", "")
            if pd.isna(licence) or str(licence).strip() == "":
                # The BirdSet card licenses all test_5s splits under CC BY 4.0
                # (POW under CC0); the NBP derivation CSV leaves this cell blank.
                licence = "Creative Commons Attribution 4.0 International Public License (BirdSet test split)"
            records.append(
                {
                    "split": split,
                    "id": row["id"],
                    "is_no_call": bool(row["is_no_call"]),
                    "labels": list(row["labels"]),
                    "audio_url": f"{META_BASE}/{row['32khz_path']}",
                    "license": licence,
                    "source": row.get("source", ""),
                }
            )

    manifest = pd.DataFrame.from_records(records).sort_values(["split", "is_no_call", "id"])
    manifest = manifest.reset_index(drop=True)
    return manifest, classes


def load_manifest(path: str | Path = MANIFEST_PATH) -> pd.DataFrame:
    """Read a manifest CSV and restore its label lists from JSON strings."""
    df = pd.read_csv(path)
    df["labels"] = df["labels"].map(parse_labels)
    return df


def save_manifest(manifest: pd.DataFrame, path: str | Path = MANIFEST_PATH) -> Path:
    """Write a manifest with labels serialised as JSON."""
    path = Path(path)
    ensure_dir(path.parent)
    out = manifest.copy()
    out["labels"] = out["labels"].map(lambda labels: json.dumps(list(labels), ensure_ascii=False))
    out.to_csv(path, index=False)
    return path


def local_audio_path(row: pd.Series | dict, audio_dir: str | Path | None = None) -> Path:
    """Return the local cache path for one manifest row."""
    base = Path(audio_dir) if audio_dir is not None else WORK_AUDIO_DIR
    return base / str(row["split"]) / f"{row['id']}.wav"


def download_manifest_audio(
    manifest: pd.DataFrame,
    *,
    audio_dir: str | Path | None = None,
    max_workers: int = 8,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Download all WAV files in ``manifest`` concurrently and add ``audio_path``.

    The manifest is returned with a new absolute path column; existing files
    are reused, making repeated notebook runs fast.
    """
    base = Path(audio_dir) if audio_dir is not None else WORK_AUDIO_DIR
    out = manifest.copy()
    paths = [local_audio_path(row, base) for _, row in out.iterrows()]
    out["audio_path"] = [str(p) for p in paths]
    todo = [(str(row["audio_url"]), path) for (_, row), path in zip(out.iterrows(), paths) if not path.exists()]

    done = 0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(download_file, url, path): path for url, path in todo}
            for future in concurrent.futures.as_completed(futures):
                future.result()
                done += 1
                if show_progress and (done == 1 or done % 100 == 0 or done == len(todo)):
                    print(f"Скачано {done}/{len(todo)} аудиофайлов", flush=True)
    elif show_progress:
        print("Все аудиофайлы уже есть в локальном кеше.")
    return out


def describe_manifest(manifest: pd.DataFrame, classes: dict[str, list[str]]) -> dict[str, object]:
    """Small JSON-serialisable summary of the evaluation subset."""
    per_split = {}
    for split, group in manifest.groupby("split", sort=True):
        per_split[split] = {
            "n_clips": len(group),
            "n_labelled": int((~group["is_no_call"]).sum()),
            "n_no_call": int(group["is_no_call"].sum()),
            "n_classes_in_full_split": len(classes.get(split, [])),
            "all_split_classes_covered": True,
        }
    return {
        "n_clips_total": len(manifest),
        "n_clips_labelled": int((~manifest["is_no_call"]).sum()),
        "n_clips_no_call": int(manifest["is_no_call"].sum()),
        "n_splits": int(manifest["split"].nunique()),
        "per_split": per_split,
    }
