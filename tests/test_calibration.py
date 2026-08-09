"""Tests for calibration measurement.

Two things here would quietly produce a flattering result: reading any stray
number in a reply as a confidence, and letting empty bins count as perfectly
calibrated.
"""

import math

import numpy as np
import pytest

from judgeaudit.calibration import (
    CONFIDENCE_INSTRUCTION,
    bootstrap_overconfidence,
    expected_calibration_error,
    parse_confidence,
    reliability_table,
    summarize,
)


class TestParseConfidence:
    @pytest.mark.parametrize("text,expected", [
        ("A 85", 85.0), ("B 100", 100.0), ("TIE 50", 50.0),
        ("A 76%", 76.0), ("  A   90  ", 90.0),
    ])
    def test_accepts_in_range_values(self, text, expected):
        assert parse_confidence(text) == expected

    def test_rejects_out_of_range_numbers(self):
        # 20 is below the floor the instruction defines, so it is not a
        # confidence for a two-way choice; reading it as one would understate
        # overconfidence.
        assert parse_confidence("A 20") is None
        assert parse_confidence("A 250") is None

    def test_skips_leading_out_of_range_number_and_takes_the_valid_one(self):
        # A reply mentioning a year or an index before its confidence.
        assert parse_confidence("In 2019 studies said A 85") == 85.0

    def test_none_when_absent(self):
        assert parse_confidence("A") is None
        assert parse_confidence("") is None

    def test_instruction_states_the_scale(self):
        # The floor is part of the measurement, not decoration: 50 is "no idea"
        # for a two-way choice.
        assert "50 to 100" in CONFIDENCE_INSTRUCTION


class TestECE:
    def test_perfect_calibration_is_zero(self):
        conf = np.array([90.0] * 10)
        correct = np.array([1.0] * 9 + [0.0])
        assert expected_calibration_error(conf, correct) == pytest.approx(0.0, abs=1e-9)

    def test_pure_overconfidence(self):
        conf = np.array([100.0] * 10)
        correct = np.array([0.0] * 10)
        assert expected_calibration_error(conf, correct) == pytest.approx(1.0)

    def test_empty_bins_do_not_count_as_calibrated(self):
        """All mass in one badly-calibrated bin must not be diluted by empty ones."""
        conf = np.array([95.0] * 20)
        correct = np.array([0.5] * 20)
        # If empty bins contributed zero-gap terms, this would come out smaller.
        assert expected_calibration_error(conf, correct) == pytest.approx(0.45, abs=0.02)

    def test_empty_input_is_nan(self):
        assert math.isnan(expected_calibration_error(np.array([]), np.array([])))


class TestSummarize:
    def test_overconfidence_is_confidence_minus_accuracy(self):
        r = summarize(np.array([80.0, 80.0]), np.array([1.0, 0.0]))
        assert r.accuracy == pytest.approx(0.5)
        assert r.mean_confidence == pytest.approx(0.8)
        assert r.overconfidence == pytest.approx(0.3)

    def test_underconfidence_is_negative(self):
        r = summarize(np.array([60.0] * 10), np.array([1.0] * 9 + [0.0]))
        assert r.overconfidence < 0

    def test_empty_is_nan_not_zero(self):
        r = summarize(np.array([]), np.array([]))
        assert r.n == 0 and math.isnan(r.accuracy)


class TestReliabilityTable:
    def test_bins_partition_the_judgments(self):
        conf = np.array([55.0, 75.0, 85.0, 92.0, 99.0])
        correct = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
        t = reliability_table(conf, correct)
        assert t["n"].sum() == 5

    def test_hundred_percent_lands_in_the_top_bin(self):
        t = reliability_table(np.array([100.0]), np.array([1.0]))
        assert t.iloc[-1]["n"] == 1

    def test_empty_bins_reported_as_nan_not_zero(self):
        t = reliability_table(np.array([95.0]), np.array([1.0]))
        low = t[t["bin_low"] == 50].iloc[0]
        # Zero accuracy would read as "always wrong here" rather than "no data".
        assert low["n"] == 0 and math.isnan(low["accuracy"])


class TestBootstrapOverconfidence:
    def _items(self, n, conf, correct):
        return [{"item_id": f"i{i}", "confidence": list(conf), "correct": list(correct)}
                for i in range(n)]

    def test_detects_systematic_overconfidence(self):
        out = bootstrap_overconfidence(self._items(30, [90.0, 90.0], [1.0, 0.0]),
                                       n_boot=300)
        assert out["overconfidence"] == pytest.approx(0.4)
        assert out["excludes_zero"]

    def test_calibrated_judge_shows_no_effect(self):
        out = bootstrap_overconfidence(self._items(30, [50.0, 50.0], [1.0, 0.0]),
                                       n_boot=300)
        assert out["overconfidence"] == pytest.approx(0.0)
        assert not out["excludes_zero"]

    def test_items_with_mismatched_lengths_are_skipped(self):
        bad = [{"item_id": "x", "confidence": [90.0], "correct": []}]
        assert bootstrap_overconfidence(bad, n_boot=50)["n_items"] == 0

    def test_empty_input_short_circuits(self):
        assert bootstrap_overconfidence([], n_boot=50)["n_items"] == 0
