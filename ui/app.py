#!/usr/bin/env python3
"""Gradio interface for the BirdCODE bird-sound prototype.

Run from the repository root:

    python ui/app.py

The page has two jobs:
1. identify the most likely bird species in an uploaded or recorded audio clip;
2. show the BirdSet accuracy and let the visitor re-run the check on a small
   bundled set of real BirdSet test clips.
"""

from __future__ import annotations

import html
import json
import os
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# IMPORTANT: set the cache before importing Gradio/huggingface_hub. Gradio can
# import huggingface_hub transitively; if that happens first, a later HF_HOME
# assignment is ignored and the model cache lands in ~/.cache instead.
from bird_voice_detect.paths import WORK_HF_HOME

os.environ.setdefault("HF_HOME", str(WORK_HF_HOME))

import matplotlib

matplotlib.use("Agg")

import gradio as gr
import pandas as pd

from bird_voice_detect.audio import SAMPLE_RATE, coerce_audio_input
from bird_voice_detect.birdset import parse_labels
from bird_voice_detect.evaluation import evaluate_manifest
from bird_voice_detect.recognizer import BirdCodeRecognizer, WindowPrediction
from bird_voice_detect.reporting import (
    make_metrics_figure,
    make_spectrogram_figure,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
MINI_TEST_DIR = PROJECT_ROOT / "data" / "mini_birdset"
MAX_UI_SECONDS = 120.0

_MODEL: BirdCodeRecognizer | None = None
_MODEL_LOCK = threading.Lock()


def get_recognizer() -> BirdCodeRecognizer:
    """Load BirdCODE once per server process (lazy: the first click pays the download)."""
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = BirdCodeRecognizer()
    return _MODEL


def load_json(path: Path) -> dict:
    """Read a small JSON artifact, returning an empty dict if it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


METRICS = load_json(ARTIFACTS_DIR / "birdset_metrics.json")
SPLIT_CLASSES = load_json(ARTIFACTS_DIR / "birdset_split_classes.json")


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: float, digits: int = 1) -> str:
    return f"{100.0 * float(value):.{digits}f}%"


def _metric_cards(metrics: dict) -> str:
    """Render the headline numbers of the saved BirdSet evaluation."""
    if not metrics:
        return (
            '<div class="notice"><b>Метрики ещё не рассчитаны.</b> '
            'Запустите <code>python scripts/evaluate_birdset.py</code>.</div>'
        )
    o = metrics["overall"]
    nbp = metrics["per_split"].get("NBP", {})
    cards = [
        (
            "Точность Top-1",
            _pct(o["top1_accuracy"]),
            f'{o["top1_correct"]:,} из {o["n_labelled"]:,} размеченных клипов'.replace(",", " "),
            "main",
        ),
        ("Точность Top-3", _pct(o["top3_accuracy"]), "правильный вид в тройке лучших", ""),
        ("Точность Top-5", _pct(o["top5_accuracy"]), "правильный вид в пятёрке лучших", ""),
        (
            "NBP целиком",
            _pct(nbp.get("top1_accuracy", float("nan"))),
            f'{nbp.get("n_labelled", 0)} клипов · {nbp.get("n_classes_in_full_split", "—")} видов',
            "",
        ),
        (
            "Видов BirdSet в BirdCODE",
            _pct(o["gt_coverage"], 0),
            f'{o["n_classes_union"]} из {o["n_classes_union"]} видов',
            "",
        ),
        (
            "Ложные срабатывания",
            _pct(o["no_call_fpr_at_0.5"]),
            f'{round(o["no_call_fpr_at_0.5"] * o["n_no_call"])} из {o["n_no_call"]} клипов без меток',
            "",
        ),
    ]
    body = "".join(
        f'<div class="metric-card {cls}"><div class="metric-label">{_esc(label)}</div>'
        f'<div class="metric-value">{_esc(value)}</div>'
        f'<div class="metric-caption">{_esc(caption)}</div></div>'
        for label, value, caption, cls in cards
    )
    return f'<div class="metric-grid">{body}</div>'


def _per_split_frame(metrics: dict) -> pd.DataFrame:
    """Tidy per-split table for the accuracy tab."""
    if not metrics:
        return pd.DataFrame()
    rows = []
    for split in ("HSN", "NBP", "NES", "PER", "POW", "SNE", "SSW", "UHH"):
        m = metrics["per_split"].get(split)
        if not m:
            continue
        rows.append(
            {
                "Поднабор": f"{split} · {m.get('split_title', '')}",
                "Клипов (с метками)": f'{m["n_clips"]} ({m["n_labelled"]})',
                "Видов": m.get("n_classes_in_full_split", m["n_classes"]),
                "Top-1": _pct(m["top1_accuracy"]),
                "Top-3": _pct(m["top3_accuracy"]),
                "Top-5": _pct(m["top5_accuracy"]),
            }
        )
    return pd.DataFrame(rows)


def _protocol_html(metrics: dict) -> str:
    if not metrics:
        return ""
    o = metrics["overall"]
    e = metrics["evaluation"]
    n_total = f"{o['n_clips_total']:,}".replace(",", " ")
    n_labelled = f"{o['n_labelled']:,}".replace(",", " ")
    return f"""
    <div class="protocol">
      <div class="protocol-title">Как считалась точность</div>
      <p>
        Проверка шла на <b>BirdSet test_5s</b>: 5-секундные клипы, 32 кГц. Полностью взят поднабор
        <b>NBP</b> (539 клипов, 51 вид), из остальных семи — по {e.get("labelled_per_split_cap", 300)}
        клипов с метками и по {e.get("no_call_per_split", 30)} без меток. Всего <b>{n_total}</b> клипов,
        из них <b>{n_labelled}</b> с метками. Это не полный официальный тест BirdSet.
      </p>
      <p>
        Top-1 — правильный вид оказался первым в списке, Top-3 — среди первых трёх. При проверке модель
        выбирала среди видов проверяемого поднабора. В интерфейсе она выбирает среди всех 9 422 видов,
        поэтому результат на произвольной записи может быть ниже.
      </p>
    </div>
    """


def _accuracy_summary(metrics: dict) -> str:
    if not metrics:
        return ""
    o = metrics["overall"]
    no_call_n = o["n_no_call"]
    fpr = o["no_call_fpr_at_0.5"]
    fpr_text = (
        f"{100 * fpr:.1f}% ({round(fpr * no_call_n)} из {no_call_n}) — оценка ≥ 0.5 у какого-либо вида"
        if no_call_n
        else "—"
    )
    return f"""
    <div class="accuracy-note">
      <span><b>95% доверительный интервал Top-1:</b>
      {_pct(o["top1_ci95_low"])}–{_pct(o["top1_ci95_high"])}</span>
      <span><b>Клипы без меток:</b> {fpr_text}</span>
      <span><b>Вход:</b> 5 с, 32 кГц, моно</span>
    </div>
    """


def _result_html(
    top: WindowPrediction,
    *,
    duration: float,
    n_windows: int,
    truncated: bool,
) -> str:
    """Large accessible answer card: species + confidence in percent."""
    pct = max(0.0, min(100.0, top.percent))
    caution = (
        '<div class="result-caution">Низкая уверенность модели — проверьте запись вручную.</div>'
        if top.score < 0.25
        else ""
    )
    truncated_note = " · проанализированы первые 120 с" if truncated else ""
    return f"""
    <div class="result-card">
      <div class="result-head">
        <div>
          <div class="eyebrow">Наиболее вероятный вид</div>
          <div class="result-species">{_esc(top.label)}</div>
        </div>
        <div class="result-conf">{pct:.1f}<span>%</span></div>
      </div>
      <div class="conf-track" role="img" aria-label="Уверенность модели {pct:.1f} процента">
        <span style="width: {max(2.0, pct):.1f}%"></span>
      </div>
      <div class="conf-caption">уверенность модели · это не вероятность</div>
      {caution}
      <div class="result-foot">
        Лучшее окно: {top.window_start:.1f}–{top.window_end:.1f} с ·
        запись {duration:.1f} с · окон: {n_windows}{truncated_note}
      </div>
    </div>
    """


EMPTY_RESULT_HTML = """
<div class="result-empty">
  <div class="result-empty-mark">♪</div>
  <div>
    <b>Здесь появится ответ модели</b>
    <span>Загрузите запись или включите микрофон и нажмите «Определить вид».</span>
  </div>
</div>
"""


def _predictions_frame(predictions: list[WindowPrediction]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "№": p.rank,
                "Вид (научное название)": p.label,
                "Уверенность, %": f"{p.percent:.1f}",
                "Лучшее окно, с": f"{p.window_start:.1f}–{p.window_end:.1f}",
            }
            for p in predictions
        ]
    )


def identify_bird(audio_value):
    """Gradio callback: score an upload/recording and return answer, table and plot."""
    if audio_value is None:
        gr.Warning("Сначала загрузите аудио или запишите голос.")
        return EMPTY_RESULT_HTML, pd.DataFrame(), None
    try:
        waveform = coerce_audio_input(audio_value, sr=SAMPLE_RATE)
        if len(waveform) < int(0.2 * SAMPLE_RATE):
            gr.Warning("Слишком короткая запись (меньше 0,2 с).")
            return EMPTY_RESULT_HTML, pd.DataFrame(), None
        recognizer = get_recognizer()
        picked = waveform[: int(MAX_UI_SECONDS * SAMPLE_RATE)]
        result = recognizer.predict_recording(
            picked,
            top_k=5,
            max_seconds=MAX_UI_SECONDS,
        )
        predictions: list[WindowPrediction] = result["predictions"]
        top = predictions[0]
        result_html = _result_html(
            top,
            duration=result["duration_sec"],
            n_windows=result["n_windows"],
            truncated=result["truncated"],
        )
        table = _predictions_frame(predictions)
        figure = make_spectrogram_figure(
            picked,
            sr=SAMPLE_RATE,
            predictions=predictions,
            title=f"Bird Voice Detect · {top.label} ({top.percent:.1f}%)",
        )
        return result_html, table, figure
    except Exception as exc:  # noqa: BLE001 - show a friendly error in the UI
        gr.Warning(f"Не удалось проанализировать аудио: {exc}")
        return f'<div class="notice error">Ошибка: {_esc(exc)}</div>', pd.DataFrame(), None


def _load_mini_manifest() -> tuple[pd.DataFrame, dict]:
    manifest_path = MINI_TEST_DIR / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest["labels"] = manifest["labels"].map(parse_labels)
    manifest["audio_path"] = (
        MINI_TEST_DIR / manifest["audio_file"].astype(str)
    ).map(lambda p: str(p))
    return manifest, SPLIT_CLASSES


def run_mini_check():
    """Evaluate the model live on the 32 bundled BirdSet clips."""
    manifest_path = MINI_TEST_DIR / "manifest.csv"
    if not manifest_path.exists() or not SPLIT_CLASSES:
        message = "Мини-набор не найден. Запустите `python scripts/build_mini_test.py`."
        return f'<div class="notice error">{message}</div>', pd.DataFrame()
    try:
        manifest, classes = _load_mini_manifest()
        recognizer = get_recognizer()
        result = evaluate_manifest(
            recognizer,
            manifest,
            classes,
            batch_size=4,
            verbose=False,
        )
        o = result.metrics["overall"]
        summary = f"""
        <div class="mini-result">
          <div class="mini-title">Проверка на {o["n_labelled"]} контрольных клипах BirdSet</div>
          <div class="mini-grid">
            <div><span>Top-1</span><b>{_pct(o["top1_accuracy"])}</b></div>
            <div><span>Top-3</span><b>{_pct(o["top3_accuracy"])}</b></div>
            <div><span>Верных Top-1</span><b>{o["top1_correct"]} / {o["n_labelled"]}</b></div>
          </div>
          <div class="mini-caption">32 клипа — быстрая проверка на небольшом наборе, а не замена результатам выше.</div>
        </div>
        """
        rows = []
        for _, prediction in result.predictions.iterrows():
            gt = json.loads(prediction["ground_truth"])
            rows.append(
                {
                    "Поднабор": prediction["split"],
                    "Истина": ", ".join(gt) or "—",
                    "Top-1 BirdCODE": prediction["top1"],
                    "Оценка, %": f'{100 * prediction["top1_score"]:.1f}',
                    "Верно?": "✓" if prediction["correct_at_1"] else "✗",
                }
            )
        return summary, pd.DataFrame(rows)
    except Exception as exc:  # noqa: BLE001
        return f'<div class="notice error">Ошибка проверки: {_esc(exc)}</div>', pd.DataFrame()


def _about_markdown() -> str:
    return """
### Что делает проект

Учебный проект по теме **«Мониторинг экосистемы»**. Птицы — заметная часть экосистемы: по их голосам
можно оценивать видовой состав территории. Bird Voice Detect помогает определить птицу по записи.
Загрузите файл или запишите звук с микрофона — модель **BirdCODE** покажет наиболее вероятный вид и
уверенность в процентах. На отдельной вкладке можно посмотреть точность модели на публичном наборе **BirdSet**.

### Из чего состоит

1. **Модель.** [BirdCODE](https://huggingface.co/EarthSpeciesProject/sed-birdcode) — 9 422 вида, окно 5 секунд, 32 кГц.
2. **Данные.** [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) — записи птиц с разметкой видов.
3. **Проверка.** `scripts/evaluate_birdset.py` считает Top-1, Top-3 и Top-5 на выборке BirdSet.
4. **Интерфейс.** `ui/app.py` — загрузка записи, ответ, топ-5, спектрограмма и вкладка с точностью.
5. **Ноутбук.** `Bird_Voice_Detect.ipynb` — те же шаги с кодом и примерами.

### Кому полезно

Бёрдвотчерам и орнитологам-любителям, волонтёрам акустического мониторинга, студентам и преподавателям,
небольшим заповедникам.

### Что важно понимать

- Проверка сделана на 2 849 клипах BirdSet: NBP целиком, остальные поднаборы — на части клипов.
  Это не полный официальный результат.
- В проверке BirdSet модель выбирала среди видов этого набора; в интерфейсе — среди всех 9 422 видов.
  На своих записях точность может быть ниже.
- Проценты — оценка модели, а не вероятность. Модель может ошибаться, особенно при шуме.
- BirdCODE — MIT, BirdSet — CC BY-NC 4.0.
"""


CSS = """
:root {
  --ink: #163a2e;
  --muted: #63766c;
  --paper: #f4f7ee;
  --card: #ffffff;
  --line: #d7e4da;
  --accent: #4fae7f;
  --lime: #b9df5c;
}
body, .gradio-container { font-family: "Manrope", ui-sans-serif, system-ui, sans-serif !important; }
body { background: #e9f0e8 !important; }
.gradio-container { max-width: 1210px !important; margin: 0 auto !important; padding: 18px 22px 32px !important; background: transparent !important; }
.hero {
  position: relative; overflow: hidden; display: flex; justify-content: space-between; gap: 28px;
  padding: 34px 38px; border-radius: 28px; margin-bottom: 14px; color: #f8fff7;
  background: radial-gradient(1100px 320px at 95% -20%, #42966f 0%, transparent 60%), linear-gradient(135deg, #102e26 0%, #1c4e3d 65%, #286b53 100%);
  box-shadow: 0 18px 40px rgba(22, 58, 46, .14);
}
.hero:after { content: ""; position: absolute; width: 300px; height: 300px; right: 6%; top: -190px;
  border: 42px solid rgba(185, 223, 92, .22); border-radius: 50%; }
.hero-copy { max-width: 720px; position: relative; z-index: 1; }
.hero-kicker, .eyebrow { font-size: 11px; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }
.hero-kicker { color: #c5e8a3; margin-bottom: 14px; }
.hero h1 { margin: 0 0 12px; font-size: clamp(34px, 5vw, 60px); line-height: 1.0; letter-spacing: -.045em; font-weight: 800; color: #f8fff7 !important; }
.hero p { margin: 0; color: #d8e9df; font-size: 15px; line-height: 1.55; max-width: 640px; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
.chip { display: inline-block; padding: 6px 11px; border-radius: 999px; font-size: 11px; font-weight: 700;
  background: rgba(255, 255, 255, .10); border: 1px solid rgba(255,255,255,.16); color: #f2fff6; }
.hero-side { min-width: 200px; position: relative; z-index: 1; align-self: center; display: flex; flex-direction: column; gap: 10px; }
.hero-stat { padding: 12px 16px; border-radius: 16px; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.14); }
.hero-stat b { display: block; font-size: 26px; line-height: 1.1; color: #f7ffe3; }
.hero-stat span { font-size: 11px; color: #c9dfd1; }
.metric-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 12px 0 22px; }
.metric-card { background: var(--card); border: 1px solid var(--line); border-radius: 18px; padding: 19px 20px 16px; }
.metric-card.main { background: linear-gradient(140deg, #eefae9, #ffffff 70%); border-color: #b6d8b3; }
.metric-label { color: var(--muted); font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; }
.metric-value { color: var(--ink); font-size: 35px; font-weight: 800; letter-spacing: -.045em; line-height: 1.15; margin-top: 6px; }
.metric-caption { font-size: 11px; color: var(--muted); margin-top: 5px; line-height: 1.45; }
.protocol, .accuracy-note, .notice { background: #f7faf4; border: 1px solid var(--line); border-radius: 15px; padding: 18px 20px; }
.protocol-title { color: var(--ink); font-weight: 800; font-size: 16px; }
.protocol p { color: #42564b; font-size: 13px; line-height: 1.65; margin: 8px 0 0; }
.protocol p:first-of-type { margin-top: 8px; }
.accuracy-note { display: flex; gap: 18px; flex-wrap: wrap; font-size: 12px; color: #4c6256; margin: 12px 0; }
.accuracy-note b { color: var(--ink); }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .9em; }
.notice.error { background: #fff3ef; border-color: #f0c4b5; color: #7c2e16; }
.result-empty { display: flex; align-items: center; gap: 15px; min-height: 177px; padding: 22px 24px;
  border-radius: 20px; border: 1.5px dashed #b9cabc; background: #f9fcf6; }
.result-empty-mark { width: 50px; height: 50px; display: grid; place-items: center; flex: none; font-size: 27px;
  border-radius: 50%; background: #e5f2dd; color: #327c58; }
.result-empty b { display: block; color: var(--ink); font-size: 16px; margin-bottom: 4px; }
.result-empty span { color: var(--muted); font-size: 12px; }
.result-card { background: #f9fdf5; border: 1px solid #b9d7b9; border-radius: 20px; padding: 22px 24px 17px;
  box-shadow: 0 10px 26px rgba(23, 74, 50, .06); }
.result-head { display: flex; gap: 18px; align-items: flex-start; justify-content: space-between; }
.result-card .eyebrow { color: #6a8a74; margin-bottom: 5px; }
.result-species { color: var(--ink); font-size: clamp(26px, 3.3vw, 39px); font-weight: 800; letter-spacing: -.035em; line-height: 1.1; }
.result-conf { color: #2e8c5f; font-size: 46px; font-weight: 800; letter-spacing: -.06em; line-height: 1; white-space: nowrap; }
.result-conf span { font-size: 23px; letter-spacing: -.02em; margin-left: 2px; }
.conf-track { height: 9px; border-radius: 999px; background: #dcecdf; overflow: hidden; margin: 18px 0 8px; }
.conf-track span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #78c291, #b9df5c); }
.conf-caption { color: #667d70; font-size: 11px; line-height: 1.45; }
.result-caution { margin-top: 11px; padding: 8px 11px; border-radius: 9px; font-size: 12px; background: #fff2df; color: #81501a; }
.result-foot { color: #6c8175; font-size: 11px; margin-top: 12px; border-top: 1px solid #e1eddf; padding-top: 10px; }
.mini-result { background: linear-gradient(140deg, #effae9, #ffffff); border: 1px solid #b6d8b3; border-radius: 18px; padding: 20px 22px; }
.mini-title { font-size: 17px; font-weight: 800; color: var(--ink); margin-bottom: 12px; }
.mini-grid { display: flex; flex-wrap: wrap; gap: 28px; }
.mini-grid span { display: block; color: var(--muted); font-size: 11px; }
.mini-grid b { display: block; font-size: 29px; color: #2e8c5f; letter-spacing: -.03em; }
.mini-caption { margin-top: 12px; color: var(--muted); font-size: 11px; }
.section-label { color: var(--muted); font-size: 11px; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; margin: 22px 0 4px; }
.footer { color: #6c8175; font-size: 11px; padding: 22px 4px 4px; text-align: center; }
.tabs { margin-top: 6px; }
button.primary { background: var(--ink) !important; }
@media (max-width: 760px) {
  .hero { flex-direction: column; padding: 28px 24px; }
  .hero-side { flex-direction: row; flex-wrap: wrap; min-width: 0; }
  .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .gradio-container { padding: 10px 12px 24px !important; }
}
"""


def build_demo() -> gr.Blocks:
    """Create the Gradio Blocks app (kept separate for tests/import)."""
    example_files = sorted(EXAMPLES_DIR.glob("*.wav"))
    default_audio = str(example_files[0]) if example_files else None
    metrics = METRICS
    overall = metrics.get("overall", {}) if metrics else {}
    hero_top1 = _pct(overall["top1_accuracy"]) if overall else "—"
    hero_n_labelled = (
        f'{overall["n_labelled"]:,}'.replace(",", " ") if "n_labelled" in overall else "—"
    )

    with gr.Blocks(title="Bird Voice Detect") as demo:
        gr.HTML(
            f"""
            <header class="hero">
              <div class="hero-copy">
                <div class="hero-kicker">Мониторинг экосистемы · BirdCODE × BirdSet</div>
                <h1>Птица по звуку</h1>
                <p>Загрузите запись или включите микрофон — модель BirdCODE назовёт
                   наиболее вероятный вид и покажет уверенность в процентах.</p>
                <div class="hero-chips">
                  <span class="chip">9 422 вида</span>
                  <span class="chip">5-секундное окно</span>
                  <span class="chip">32 кГц</span>
                  <span class="chip">BirdCODE</span>
                </div>
              </div>
              <div class="hero-side">
                <div class="hero-stat"><b>{hero_top1}</b><span>Top-1 на выборке BirdSet</span></div>
                <div class="hero-stat"><b>{hero_n_labelled}</b><span>размеченных тестовых клипов</span></div>
              </div>
            </header>
            """
        )

        with gr.Tabs(selected="identify"):
            with gr.Tab("Определить птицу", id="identify"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=320):
                        audio_input = gr.Audio(
                            value=default_audio,
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Аудио птицы: файл или микрофон",
                            elem_id="bird-audio",
                        )
                        with gr.Row():
                            identify_btn = gr.Button("Определить вид", variant="primary", size="lg")
                            if len(example_files) > 1:
                                example_btn = gr.Button("Пример записи", size="lg")
                        gr.HTML(
                            '<div class="section-label">Как это работает</div>'
                            '<div style="color:#63766c;font-size:12px;line-height:1.6">'
                            'BirdCODE смотрит на запись окнами по 5 секунд (шаг 2,5 секунды) и оценивает '
                            '9 422 вида. Для длинной записи берётся лучшая оценка вида по окнам; '
                            'в интерфейсе анализируются первые 120 секунд. Аудио обрабатывается локально.'
                            '</div>'
                        )
                    with gr.Column(scale=6, min_width=360):
                        result_html = gr.HTML(value=EMPTY_RESULT_HTML, label="Результат")
                        top5_table = gr.Dataframe(
                            value=None,
                            headers=["№", "Вид (научное название)", "Уверенность, %", "Лучшее окно, с"],
                            datatype=["number", "str", "str", "str"],
                            interactive=False,
                            label="Топ-5 гипотез",
                            max_height=290,
                        )
                        spec_plot = gr.Plot(show_label=False)
                identify_btn.click(
                    identify_bird,
                    inputs=[audio_input],
                    outputs=[result_html, top5_table, spec_plot],
                    api_name="identify",
                )
                if len(example_files) > 1 and "example_btn" in locals():
                    example_btn.click(lambda: str(example_files[1]), outputs=audio_input).then(
                        identify_bird,
                        inputs=[audio_input],
                        outputs=[result_html, top5_table, spec_plot],
                        api_name=False,
                    )

            with gr.Tab("Точность на BirdSet", id="accuracy"):
                gr.HTML('<div class="section-label">Проверка модели на BirdSet</div>')
                gr.HTML(_metric_cards(metrics))
                gr.HTML(_protocol_html(metrics))
                if metrics:
                    gr.Plot(value=make_metrics_figure(metrics), show_label=False)
                    gr.Dataframe(
                        value=_per_split_frame(metrics),
                        interactive=False,
                        label="Точность по поднаборам BirdSet test_5s",
                        max_height=430,
                        wrap=True,
                    )
                else:
                    gr.Markdown("Метрики ещё не рассчитаны.")
                gr.HTML(_accuracy_summary(metrics))
                gr.HTML(
                    '<div class="section-label">Проверить модель самому</div>'
                    '<div style="color:#63766c;font-size:12px;line-height:1.55;margin-bottom:4px">'
                    'Нажмите кнопку — BirdCODE прогонит 32 настоящих клипа BirdSet test_5s (по 4 из каждого '
                    'поднабора) и покажет, сколько видов угадано. Первый запуск загружает модель (~1,1 ГБ).'
                    '</div>'
                )
                with gr.Row():
                    mini_btn = gr.Button("Проверить на 32 тестовых клипах BirdSet", variant="secondary")
                mini_stats = gr.HTML(value="")
                mini_table = gr.Dataframe(
                    interactive=False,
                    label="Результат живой проверки",
                    max_height=360,
                    wrap=True,
                    column_widths=["10%", "42%", "26%", "12%", "10%"],
                )
                mini_btn.click(
                    run_mini_check,
                    inputs=None,
                    outputs=[mini_stats, mini_table],
                    api_name="check_birdset_sample",
                )

            with gr.Tab("О проекте", id="about"):
                gr.Markdown(_about_markdown())

        gr.HTML(
            '<div class="footer">Bird Voice Detect · мониторинг экосистемы · BirdCODE (MIT) · '
            'BirdSet (CC BY-NC 4.0) · 2026. Оценка модели — не вероятность.</div>'
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.queue(default_concurrency_limit=1, max_size=8)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        show_error=True,
        footer_links=[],
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.emerald,
            secondary_hue=gr.themes.colors.lime,
            neutral_hue=gr.themes.colors.slate,
            radius_size=gr.themes.sizes.radius_lg,
            font=("ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "Arial", "sans-serif"),
        ),
        css=CSS,
    )
