"""Wrapper around the pretrained BirdCODE detector.

The model is loaded from the Hugging Face Hub:
``EarthSpeciesProject/sed-birdcode``. The checkpoint revision is pinned so
that scores in the report can be reproduced.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, WINDOW_SECONDS, load_audio, make_windows
from .paths import configure_cache

configure_cache()

MODEL_ID = "EarthSpeciesProject/sed-birdcode"
#: Hugging Face commit of the evaluated checkpoint (December 2026).
MODEL_REVISION = "fd16e12a98360db51b4b6e9c23e29309a804661d"
MODEL_PAPER_URL = "https://doi.org/10.64898/2026.07.31.742086"


@dataclass(frozen=True)
class WindowPrediction:
    """One species prediction for a recording."""

    rank: int
    label: str
    score: float
    window_start: float
    window_end: float

    @property
    def percent(self) -> float:
        """The model score in percent (not a calibrated probability)."""
        return 100.0 * self.score


class BirdCodeRecognizer:
    """Lazy-loading BirdCODE wrapper.

    Examples
    --------
    >>> recognizer = BirdCodeRecognizer()
    >>> waveform = load_audio("examples/20230730.wav")
    >>> result = recognizer.predict_recording(waveform)
    >>> result["predictions"][0].label
    """

    def __init__(
        self,
        device: str | None = None,
        *,
        revision: str = MODEL_REVISION,
        quiet: bool = False,
    ) -> None:
        configure_cache()
        import torch

        if device is None:
            device = os.environ.get("BIRDCODE_DEVICE")
        if not device:
            # CUDA is used on Linux GPU machines. On Apple silicon the CPU path
            # was faster than MPS for this prototype-heavy model (measured in
            # this project), so MPS is opt-in via BIRDCODE_DEVICE=mps.
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)

        # Import here so importing this module for type checks does not load
        # the heavy framework dependencies.
        from sound_event_detection.models import FrameDetector

        started = time.time()
        self.model = FrameDetector.from_hf_hub(MODEL_ID, revision=revision).eval().to(self.device)
        self.labels = list(self.model.labels)
        self.revision = revision
        self.load_seconds = float(time.time() - started)
        if not quiet:
            print(
                f"BirdCODE готов: {len(self.labels):,} классов, "
                f"устройство={self.device}, загрузка={self.load_seconds:.1f} с"
            )

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def window_seconds(self) -> float:
        return WINDOW_SECONDS

    def score_windows(
        self,
        windows: np.ndarray,
        *,
        batch_size: int = 4,
    ) -> np.ndarray:
        """Return ``(n_windows, n_classes)`` scores for 5-second windows.

        BirdCODE is a multi-label frame detector. ``run_as_classifier`` averages
        the per-frame sigmoid scores over time, which is exactly the clip-level
        scoring used by the BirdSet evaluation path upstream.
        """
        windows = np.ascontiguousarray(windows, dtype=np.float32)
        if windows.ndim != 2:
            raise ValueError(f"Ожидались окна (n, samples), получено {windows.shape}")
        result = self.model.run_as_classifier(
            windows,
            batch_size=int(batch_size),
            device=self.device,
        )
        return np.asarray(result.predictions, dtype=np.float32)

    def score_recording(
        self,
        waveform: np.ndarray,
        *,
        batch_size: int = 4,
        max_seconds: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Score a recording split into 5 s windows.

        Returns ``(scores, starts_seconds, truncated)`` where ``scores`` has one
        row per window. For recordings longer than ``max_seconds`` the tail is
        omitted and ``truncated`` is True.
        """
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        truncated = False
        if max_seconds is not None:
            limit = int(round(max_seconds * SAMPLE_RATE))
            if len(waveform) > limit:
                waveform = waveform[:limit]
                truncated = True
        windows, starts = make_windows(waveform)
        scores = self.score_windows(windows, batch_size=batch_size)
        return scores, starts, truncated

    def predict_recording(
        self,
        waveform: np.ndarray,
        *,
        top_k: int = 5,
        batch_size: int = 4,
        max_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Identify the top species in a recording.

        For uploads longer than 5 s the species score is the **maximum** over
        the 5-second windows (presence-oriented). The best window of the top-1
        species is returned as well, so the UI can point to where the call was
        found. For a typical 5-second clip this is identical to the clip score.
        """
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        scores, starts, truncated = self.score_recording(
            waveform, batch_size=batch_size, max_seconds=max_seconds
        )
        aggregate = scores.max(axis=0)
        top_k = min(int(top_k), len(self.labels))
        top_indices = np.argsort(-aggregate)[:top_k]

        predictions: list[WindowPrediction] = []
        for rank, class_index in enumerate(top_indices, start=1):
            window_index = int(np.argmax(scores[:, class_index]))
            start = float(starts[window_index])
            end = min(start + WINDOW_SECONDS, len(waveform) / SAMPLE_RATE)
            predictions.append(
                WindowPrediction(
                    rank=rank,
                    label=self.labels[int(class_index)],
                    score=float(aggregate[class_index]),
                    window_start=start,
                    window_end=end,
                )
            )

        return {
            "predictions": predictions,
            "duration_sec": len(waveform) / SAMPLE_RATE,
            "n_windows": int(scores.shape[0]),
            "truncated": truncated,
            "all_scores": scores,
            "starts": starts,
        }

    def predict_file(
        self,
        path: str,
        *,
        top_k: int = 5,
        max_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Convenience wrapper around :meth:`predict_recording` for a file."""
        return self.predict_recording(
            load_audio(path, sr=SAMPLE_RATE),
            top_k=top_k,
            max_seconds=max_seconds,
        )
