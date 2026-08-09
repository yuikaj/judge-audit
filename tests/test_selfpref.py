"""Tests for the self-preference analysis.

The failure this guards against is announcing self-preference when the data
cannot separate it from a judge that is simply more decisive than people. The
confound check is therefore tested as carefully as the effect itself.
"""

import pandas as pd
import pytest

from judgeaudit.data import TIE, TIE_INCONSISTENT
from judgeaudit.selfpref import (
    OPENAI_FAMILY,
    paired_units,
    per_model_excess,
    polarization_check,
    self_vs_others,
)


def _frame(rows):
    return pd.DataFrame(rows)


def _judge_row(unit, pair, winner):
    return {"source": "gpt4_pair", "unit": unit, "pair": pair, "winner": winner}


class TestPairedUnits:
    def test_keeps_only_units_decided_by_both(self):
        df = _frame([
            _judge_row((1, 1, ("a", "b")), ("a", "b"), "a"),
            _judge_row((2, 1, ("a", "b")), ("a", "b"), TIE),
            _judge_row((3, 1, ("a", "b")), ("a", "b"), "a"),
        ])
        human = _frame([
            {"unit": (1, 1, ("a", "b")), "human_verdict": "b"},
            {"unit": (2, 1, ("a", "b")), "human_verdict": "a"},
            {"unit": (3, 1, ("a", "b")), "human_verdict": TIE},
        ])
        out = paired_units(df, human)
        # Only unit 1 has a winner on both sides; ties on either side would make
        # the two win rates answer different questions.
        assert list(out["unit"]) == [(1, 1, ("a", "b"))]

    def test_inconsistent_marker_counts_as_undecided(self):
        df = _frame([_judge_row((1, 1, ("a", "b")), ("a", "b"), TIE_INCONSISTENT)])
        human = _frame([{"unit": (1, 1, ("a", "b")), "human_verdict": "a"}])
        assert paired_units(df, human).empty


class TestPerModelExcess:
    def _units(self, rows):
        return pd.DataFrame(rows, columns=["unit", "pair", "judge_verdict", "human_verdict"])

    def test_excess_is_judge_minus_human(self):
        units = self._units([
            (i, ("a", "b"), "a", "a" if i < 5 else "b") for i in range(10)
        ])
        table = per_model_excess(units).set_index("model")
        # Judge always picks a; humans pick it half the time.
        assert table.loc["a", "judge_win_rate"] == pytest.approx(1.0)
        assert table.loc["a", "human_win_rate"] == pytest.approx(0.5)
        assert table.loc["a", "excess"] == pytest.approx(0.5)

    def test_agreement_yields_zero_excess(self):
        units = self._units([(i, ("a", "b"), "a", "a") for i in range(6)])
        assert per_model_excess(units)["excess"].abs().max() == pytest.approx(0.0)

    def test_family_flag_marks_only_relatives(self):
        units = self._units([(1, ("gpt-4", "llama-13b"), "gpt-4", "gpt-4")])
        table = per_model_excess(units).set_index("model")
        assert table.loc["gpt-4", "same_family_as_judge"]
        assert not table.loc["llama-13b", "same_family_as_judge"]
        assert "gpt-3.5-turbo" in OPENAI_FAMILY


class TestPolarizationCheck:
    def test_flags_excess_that_tracks_quality(self):
        table = pd.DataFrame({
            "human_win_rate": [0.1, 0.3, 0.5, 0.7, 0.9],
            "excess": [-0.05, -0.02, 0.0, 0.03, 0.10],
        })
        out = polarization_check(table)
        assert out["spearman_rho"] > 0.9
        # This is the state in which a self-preference claim is not identified.
        assert out["excess_tracks_quality"]

    def test_clears_excess_unrelated_to_quality(self):
        table = pd.DataFrame({
            "human_win_rate": [0.1, 0.3, 0.5, 0.7, 0.9],
            "excess": [0.02, -0.03, 0.01, -0.02, 0.03],
        })
        assert not polarization_check(table)["excess_tracks_quality"]

    def test_too_few_models_returns_no_verdict(self):
        table = pd.DataFrame({"human_win_rate": [0.5, 0.7], "excess": [0.0, 0.1]})
        assert "spearman_rho" not in polarization_check(table)


class TestSelfVsOthers:
    def test_isolates_the_judge_from_its_relatives(self):
        rows = []
        for i in range(20):
            rows.append((i, ("gpt-4", "llama-13b"), "gpt-4",
                         "gpt-4" if i < 10 else "llama-13b"))
            rows.append((100 + i, ("gpt-3.5-turbo", "llama-13b"),
                         "llama-13b", "llama-13b"))
        units = pd.DataFrame(rows, columns=["unit", "pair", "judge_verdict", "human_verdict"])
        out = self_vs_others(units, n_boot=200)
        # gpt-4 gains where the others do not, so the gap must be positive even
        # though a same-family model is among the "others".
        assert out["self_gap"] > 0
        assert out["excludes_zero"]

    def test_empty_input_short_circuits(self):
        empty = pd.DataFrame(columns=["unit", "pair", "judge_verdict", "human_verdict"])
        assert self_vs_others(empty)["n_comparisons"] == 0
