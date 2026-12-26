"""Fast unit tests for the non-model parts of Bird Voice Detect.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np

from bird_voice_detect.audio import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    make_windows,
    pad_to_length,
)
from bird_voice_detect.birdset import parse_labels
from bird_voice_detect.metrics import compute_clip_metrics, topk_accuracy


class AudioTests(unittest.TestCase):
    def test_short_clip_padded_to_one_window(self) -> None:
        windows, starts = make_windows(np.ones(1000, dtype=np.float32))
        self.assertEqual(windows.shape, (1, WINDOW_SAMPLES))
        self.assertEqual(float(windows.sum()), 1000.0)
        self.assertEqual(starts.tolist(), [0.0])

    def test_long_clip_has_overlap_and_end_window(self) -> None:
        windows, starts = make_windows(np.ones(12 * SAMPLE_RATE, dtype=np.float32))
        self.assertEqual(windows.shape[1], WINDOW_SAMPLES)
        # 0, 2.5, 5, 7 s: the final window is aligned to the end (7–12 s).
        self.assertEqual(starts.tolist(), [0.0, 2.5, 5.0, 7.0])
        self.assertEqual(windows.shape[0], 4)

    def test_pad_trims(self) -> None:
        self.assertEqual(len(pad_to_length(np.ones(10), 100)), 100)
        self.assertEqual(len(pad_to_length(np.ones(200), 100)), 100)


class LabelTests(unittest.TestCase):
    def test_parse_json_and_empty(self) -> None:
        self.assertEqual(parse_labels('["Corvus corax", "Turdus merula"]'), ["Corvus corax", "Turdus merula"])
        self.assertEqual(parse_labels("[]"), [])
        self.assertEqual(parse_labels(float("nan")), [])
        self.assertEqual(parse_labels(["Corvus corax"]), ["Corvus corax"])


class MetricTests(unittest.TestCase):
    def test_topk_multilabel_and_no_call(self) -> None:
        y = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
        s = np.array([[0.5, 0.1, 0.2], [0.1, 0.4, 0.3], [0.1, 0.1, 0.1]])
        self.assertEqual(topk_accuracy(y, s, 1), 1.0)
        self.assertEqual(topk_accuracy(y, s, 3), 1.0)

    def test_metrics_summary(self) -> None:
        y = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
        s = np.array([[0.5, 0.1, 0.2], [0.1, 0.4, 0.3], [0.1, 0.1, 0.1]])
        m = compute_clip_metrics(y, s)
        self.assertEqual(m["n_labelled"], 2)
        self.assertEqual(m["n_no_call"], 1)
        self.assertEqual(m["top1_correct"], 2)
        self.assertAlmostEqual(m["macro_ap"], 1.0)
        self.assertEqual(m["no_call_fpr_at_0.5"], 0.0)


if __name__ == "__main__":
    unittest.main()
