"""Small audio helpers used by evaluation, the notebook and the UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

SAMPLE_RATE = 32_000
WINDOW_SECONDS = 5.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
#: Half-overlapping windows keep calls that straddle a 5-second boundary.
HOP_SECONDS = WINDOW_SECONDS / 2


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a recording as mono float32 and resample it to ``sr``.

    ``librosa`` delegates decoding to soundfile/audioread, so WAV, FLAC, OGG
    and MP3 files work without calling an external ffmpeg binary.
    """
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return np.ascontiguousarray(audio, dtype=np.float32)


def pad_to_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Pad (or trim) a mono waveform to exactly ``length`` samples."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) >= length:
        return np.ascontiguousarray(audio[:length])
    return np.ascontiguousarray(np.pad(audio, (0, length - len(audio))), dtype=np.float32)


def make_windows(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    window_seconds: float = WINDOW_SECONDS,
    hop_seconds: float = HOP_SECONDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut a waveform into fixed-length windows.

    Returns an array of shape ``(n_windows, window_samples)`` and the start of
    every window in seconds. A recording shorter than one window is zero-padded
    and yields one window. Long recordings get overlapping windows and a final
    window aligned to the end so that no tail is lost.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Пустое аудио: нечего анализировать.")
    window = int(round(window_seconds * sample_rate))
    hop = max(1, int(round(hop_seconds * sample_rate)))

    if len(audio) <= window:
        return pad_to_length(audio, window)[None, :], np.zeros(1, dtype=np.float32)

    starts = list(range(0, len(audio) - window + 1, hop))
    if not starts:
        starts = [0]
    if starts[-1] + window < len(audio):
        starts.append(len(audio) - window)

    windows = np.stack([audio[start : start + window] for start in starts]).astype(np.float32)
    return np.ascontiguousarray(windows), np.asarray(starts, dtype=np.float32) / sample_rate


def coerce_audio_input(value: Any, *, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Accept a Gradio path/tuple, a numpy waveform or an array-like.

    Gradio normally hands us a filepath because the UI uses
    ``gr.Audio(type="filepath")``. The tuple branch makes the helper useful in
    notebooks and tests as well.
    """
    if value is None:
        raise ValueError("Аудио не передано.")
    if isinstance(value, (str, Path)):
        return load_audio(value, sr=sr)
    if isinstance(value, tuple) and len(value) == 2:
        input_sr, array = value
        audio = np.asarray(array, dtype=np.float32).reshape(-1)
        if int(input_sr) != sr:
            audio = librosa.resample(audio, orig_sr=int(input_sr), target_sr=sr)
        return np.ascontiguousarray(audio, dtype=np.float32)
    audio = np.asarray(value, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Пустое аудио: нечего анализировать.")
    return np.ascontiguousarray(audio, dtype=np.float32)
