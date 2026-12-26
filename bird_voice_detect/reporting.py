"""Matplotlib figures used in the notebook, README and Gradio UI."""

from __future__ import annotations

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audio import SAMPLE_RATE

INK = "#163a2e"
ACCENT = "#4fae7f"
ACCENT_2 = "#b9df5c"
MUTED = "#61756c"
PAPER = "#fbfdf9"


def _envelope(audio: np.ndarray, points: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a waveform to a min/max envelope for fast plotting."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) <= points:
        return np.arange(len(audio)), audio
    usable = (len(audio) // points) * points
    chunks = audio[:usable].reshape(points, -1)
    low, high = chunks.min(axis=1), chunks.max(axis=1)
    centres = (np.arange(points) + 0.5) * (usable / points)
    return np.repeat(centres, 2), np.column_stack([low, high]).reshape(-1)


def make_spectrogram_figure(
    audio: np.ndarray,
    *,
    sr: int = SAMPLE_RATE,
    predictions: list | None = None,
    max_plot_seconds: float = 30.0,
    title: str = "Спектрограмма записи",
) -> plt.Figure:
    """Draw a waveform and a log-mel spectrogram, highlighting the best window.

    ``predictions`` may contain :class:`WindowPrediction` objects; the first
    one is the top-1 species and is highlighted with its best 5-second window.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("Пустое аудио")

    # For long uploads show a 30 s context around the best top-1 window.
    start_sec = 0.0
    end_sec = len(audio) / sr
    if predictions and (end_sec - start_sec) > max_plot_seconds:
        best = predictions[0]
        centre = 0.5 * (float(best.window_start) + float(best.window_end))
        start_sec = max(0.0, centre - max_plot_seconds / 2)
        end_sec = min(len(audio) / sr, start_sec + max_plot_seconds)
        start_sec = max(0.0, end_sec - max_plot_seconds)
    i0, i1 = int(round(start_sec * sr)), int(round(end_sec * sr))
    shown = audio[i0:i1]

    fig, (ax_wave, ax_spec) = plt.subplots(
        2,
        1,
        figsize=(10, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 3.8]},
        constrained_layout=True,
    )
    for ax in (ax_wave, ax_spec):
        ax.set_facecolor(PAPER)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)

    ex, ey = _envelope(shown)
    ax_wave.fill_between(ex / sr + start_sec, ey, color=ACCENT, alpha=0.85, linewidth=0)
    ax_wave.set_ylabel("Амплитуда", fontsize=9)
    ax_wave.set_ylim(-1.05 * max(0.01, np.abs(shown).max()), 1.05 * max(0.01, np.abs(shown).max()))
    ax_wave.set_title(title, loc="left", color=INK, fontsize=16, fontweight="bold", pad=12)

    n_fft = 2048
    hop = 512
    mel = librosa.feature.melspectrogram(
        y=shown,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop,
        n_mels=128,
        fmin=50,
        fmax=16_000,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    image = librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=hop,
        x_axis="time",
        y_axis="mel",
        fmin=50,
        fmax=16_000,
        ax=ax_spec,
        cmap="magma",
        shading="auto",
    )
    # specshow computes times relative to the shown slice; shift the x-axis to
    # absolute seconds of the original upload.
    ax_spec.set_xticks(ax_spec.get_xticks())
    ax_spec.set_xticklabels(
        [f"{start_sec + float(tick):.1f}" for tick in ax_spec.get_xticks()],
        color=MUTED,
        fontsize=9,
    )
    ax_spec.set_xlabel("Время, с")
    ax_spec.set_ylabel("Частота (мел)", fontsize=9)
    cbar = fig.colorbar(image, ax=ax_spec, pad=0.01, fraction=0.025)
    cbar.set_label("дБ", color=MUTED, fontsize=9)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)

    if predictions:
        top = predictions[0]
        ax_spec.axvspan(top.window_start, top.window_end, color=ACCENT_2, alpha=0.20)
        label = f"{top.label} · {top.percent:.1f}%"
        ax_spec.text(
            0.012,
            0.965,
            label,
            transform=ax_spec.transAxes,
            va="top",
            ha="left",
            color="#ffffff",
            fontsize=11,
            fontweight="bold",
            bbox={"facecolor": INK, "edgecolor": "none", "alpha": 0.88, "pad": 7, "boxstyle": "round,pad=0.45"},
        )
        if len(predictions) > 1:
            others = "   ".join(
                f"{p.rank}. {p.label} {p.percent:.1f}%" for p in predictions[1:4] if p.rank <= 4
            )
            ax_spec.text(
                0.012,
                0.045,
                others,
                transform=ax_spec.transAxes,
                color="#ffffff",
                fontsize=8.5,
                bbox={"facecolor": INK, "edgecolor": "none", "alpha": 0.75, "pad": 5, "boxstyle": "round,pad=0.35"},
            )
    return fig


def make_metrics_figure(metrics: dict) -> plt.Figure:
    """Grouped horizontal bar chart of Top-k accuracy by BirdSet split."""
    per_split = metrics["per_split"]
    splits = sorted(per_split)
    labels = [f"{s} · {per_split[s]['split_title']}" for s in splits]
    top1 = np.array([per_split[s]["top1_accuracy"] for s in splits]) * 100
    top3 = np.array([per_split[s]["top3_accuracy"] for s in splits]) * 100
    top5 = np.array([per_split[s]["top5_accuracy"] for s in splits]) * 100

    fig, ax = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    y = np.arange(len(splits))
    height = 0.25
    bars1 = ax.barh(y + height, top1, height=height, color=ACCENT, label="Top-1")
    bars3 = ax.barh(y, top3, height=height, color=ACCENT_2, label="Top-3")
    bars5 = ax.barh(y - height, top5, height=height, color="#c9d8d0", label="Top-5")
    for bars in (bars1, bars3, bars5):
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 1.2, bar.get_y() + bar.get_height() / 2, f"{width:.0f}%", va="center", fontsize=8.5, color=INK)
    overall = metrics["overall"]["top1_accuracy"] * 100
    ax.axvline(overall, color=INK, linestyle=(0, (4, 3)), linewidth=1.3, alpha=0.8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 113)
    ax.set_xlabel("Точность, %", color=MUTED)
    ax.set_title(
        f"BirdCODE × BirdSet test_5s · общий Top-1 = {overall:.1f}% (пунктир)",
        loc="left",
        color=INK,
        fontsize=14,
        fontweight="bold",
    )
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#ccd9d1")
    ax.grid(axis="x", color="#e4eee8", linewidth=0.8, zorder=0)
    ax.legend(
        ncol=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        fontsize=9,
    )
    return fig


def make_confidence_figure(predictions: pd.DataFrame) -> plt.Figure:
    """Histogram of Top-1 scores for correct and incorrect labelled clips."""
    labelled = predictions.loc[~predictions["is_no_call"].astype(bool)].copy()
    correct = labelled["correct_at_1"].astype(bool)
    fig, ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    bins = np.linspace(0, 1, 21)
    ax.hist(labelled.loc[correct, "top1_score"] * 100, bins=bins * 100, color=ACCENT, alpha=0.85, label="Верный Top-1")
    ax.hist(
        labelled.loc[~correct, "top1_score"] * 100,
        bins=bins * 100,
        color="#e0a26e",
        alpha=0.75,
        label="Неверный Top-1",
    )
    ax.axvline(50, color=INK, linestyle="--", linewidth=1.1)
    ax.text(51, ax.get_ylim()[1] * 0.95, "порог 50%", color=INK, fontsize=9, va="top")
    ax.set_xlabel("Оценка модели для Top-1, %", color=MUTED)
    ax.set_ylabel("Число клипов", color=MUTED)
    ax.set_title("Оценка Top-1 и правильность ответа", loc="left", color=INK, fontsize=15, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color="#e4eee8", linewidth=0.8)
    return fig
