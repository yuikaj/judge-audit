"""Tests for position-bias diagnostics.

The headline risk here is reporting a systematic experimental design as if it
were judge behaviour, so the confound guard gets tested as carefully as the
statistics do.
"""

import numpy as np
import pandas as pd
import pytest

from judgeaudit.data import TIE, TIE_INCONSISTENT
from judgeaudit.position import (
    disagreement_decomposition,
    first_position_advantage,
    judge_self_inconsistency,
    position_instability,
    slot_balance,
)


def _row(unit, source, judge, model_a, model_b, winner):
    qid, turn, pair = unit
    return {
        "source": source,
        "judge": judge,
        "question_id": qid,
        "turn": turn,
        "pair": pair,
        "model_a": model_a,
        "model_b": model_b,
        "winner": winner,
        "unit": unit,
    }


def _unit(i=1):
    return (i, 1, ("a", "b"))


class TestDisagreementDecomposition:
    def test_separates_same_order_from_opposite_order_pairs(self):
        u = _unit()
        rows = [
            # same order, two raters who agree
            _row(u, "human", "r1", "a", "b", "a"),
            _row(u, "human", "r2", "a", "b", "a"),
            # opposite order, one rater who disagrees
            _row(u, "human", "r3", "b", "a", "b"),
        ]
        out = disagreement_decomposition(pd.DataFrame(rows)).iloc[0]
        assert out["n_within_pairs"] == 1
        assert out["within_disagree"] == 0.0
        assert out["n_cross_pairs"] == 2
        assert out["cross_disagree"] == 1.0

    def test_disagreement_is_about_opinion_not_slot(self):
        """Both raters picked model 'a' despite opposite orders: no disagreement."""
        u = _unit()
        rows = [
            _row(u, "human", "r1", "a", "b", "a"),
            _row(u, "human", "r2", "b", "a", "a"),
        ]
        out = disagreement_decomposition(pd.DataFrame(rows)).iloc[0]
        assert out["cross_disagree"] == 0.0

    def test_single_order_yields_no_cross_pairs(self):
        u = _unit()
        rows = [
            _row(u, "human", "r1", "a", "b", "a"),
            _row(u, "human", "r2", "a", "b", "b"),
        ]
        out = disagreement_decomposition(pd.DataFrame(rows)).iloc[0]
        assert out["n_cross_pairs"] == 0
        assert np.isnan(out["cross_disagree"])
        assert out["within_disagree"] == 1.0


class TestPositionInstability:
    def _mixed_frame(self, n_units=8):
        rows = []
        for i in range(n_units):
            u = _unit(i)
            rows += [
                _row(u, "human", "r1", "a", "b", "a"),
                _row(u, "human", "r2", "a", "b", "a"),
                _row(u, "human", "r3", "b", "a", "a"),
            ]
        return pd.DataFrame(rows)

    def test_paired_uses_only_units_with_both_measurements(self):
        rows = list(self._mixed_frame(4).to_dict("records"))
        # A unit with only one order contributes to `unpaired` but not `paired`.
        lone = _unit(99)
        rows += [
            _row(lone, "human", "r1", "a", "b", "a"),
            _row(lone, "human", "r2", "a", "b", "b"),
        ]
        out = position_instability(pd.DataFrame(rows), n_boot=50)
        assert out["paired"]["n_units"] == 4
        assert out["unpaired"]["n_units_within"] == 5

    def test_no_order_effect_when_everyone_agrees(self):
        out = position_instability(self._mixed_frame(), n_boot=50)
        assert out["paired"]["excess_from_order"] == pytest.approx(0.0)
        assert not out["paired"]["excludes_zero"]

    def test_detects_order_effect_above_within_order_noise(self):
        rows = []
        for i in range(10):
            u = _unit(i)
            rows += [
                # within order: perfect agreement -> noise baseline 0
                _row(u, "human", "r1", "a", "b", "a"),
                _row(u, "human", "r2", "a", "b", "a"),
                # opposite order: flips to the other model every time
                _row(u, "human", "r3", "b", "a", "b"),
            ]
        out = position_instability(pd.DataFrame(rows), n_boot=200)["paired"]
        assert out["within_disagree"] == pytest.approx(0.0)
        assert out["cross_disagree"] == pytest.approx(1.0)
        assert out["excess_from_order"] == pytest.approx(1.0)


class TestFirstPositionAdvantage:
    def test_balanced_only_drops_single_order_units(self):
        rows = [
            _row(_unit(1), "human", "r1", "a", "b", "a"),
            _row(_unit(2), "human", "r1", "a", "b", "a"),
        ]
        assert first_position_advantage(pd.DataFrame(rows), n_boot=20)["n_units"] == 0

    def test_ties_excluded(self):
        u = _unit()
        rows = [
            _row(u, "human", "r1", "a", "b", TIE),
            _row(u, "human", "r2", "b", "a", TIE),
        ]
        # Every judgment is a tie, so no unit has a usable rate.
        assert first_position_advantage(pd.DataFrame(rows), n_boot=20)["n_units"] == 0

    def test_pure_first_position_preference_detected(self):
        rows = []
        for i in range(20):
            u = _unit(i)
            # Whoever is shown first wins, in both orders.
            rows += [
                _row(u, "human", "r1", "a", "b", "a"),
                _row(u, "human", "r2", "b", "a", "b"),
            ]
        out = first_position_advantage(pd.DataFrame(rows), n_boot=200)
        assert out["first_position_win_rate"] == pytest.approx(1.0)
        assert out["excludes_half"]

    def test_genuine_quality_gap_cancels_under_balance(self):
        rows = []
        for i in range(20):
            u = _unit(i)
            # 'a' always wins on merit, regardless of where it is shown.
            rows += [
                _row(u, "human", "r1", "a", "b", "a"),
                _row(u, "human", "r2", "b", "a", "a"),
            ]
        out = first_position_advantage(pd.DataFrame(rows), n_boot=200)
        assert out["first_position_win_rate"] == pytest.approx(0.5)
        assert not out["excludes_half"]

    def test_unbalanced_mode_flags_systematic_slot_assignment(self):
        rows = []
        for i in range(20):
            # 'weak' is always shown first: exactly the gpt4_pair situation.
            rows.append(_row(_unit(i), "human", "r1", "weak", "strong", "strong"))
        out = first_position_advantage(
            pd.DataFrame(rows), balanced_only=False, n_boot=100
        )
        assert out["confounded"]
        assert "not interpretable" in out["warning"].lower()

    def test_balanced_mode_does_not_claim_confound_field(self):
        rows = []
        for i in range(6):
            u = _unit(i)
            rows += [
                _row(u, "human", "r1", "a", "b", "a"),
                _row(u, "human", "r2", "b", "a", "a"),
            ]
        out = first_position_advantage(pd.DataFrame(rows), n_boot=50)
        assert "confounded" not in out


class TestSlotBalance:
    def test_perfect_balance(self):
        rows = [
            _row(_unit(1), "human", "r1", "a", "b", "a"),
            _row(_unit(1), "human", "r2", "b", "a", "a"),
        ]
        out = slot_balance(pd.DataFrame(rows))
        assert out["max_imbalance"] == pytest.approx(0.0)
        assert out["balanced"]

    def test_frozen_assignment_is_maximally_imbalanced(self):
        rows = [_row(_unit(i), "human", "r1", "x", "y", "y") for i in range(5)]
        out = slot_balance(pd.DataFrame(rows))
        assert out["max_imbalance"] == pytest.approx(0.5)
        assert not out["balanced"]


class TestJudgeSelfInconsistency:
    def test_counts_only_the_inconsistency_marker(self):
        rows = [
            _row(_unit(1), "gpt4_pair", "g", "a", "b", TIE_INCONSISTENT),
            _row(_unit(2), "gpt4_pair", "g", "a", "b", TIE),
            _row(_unit(3), "gpt4_pair", "g", "a", "b", "a"),
            _row(_unit(4), "gpt4_pair", "g", "a", "b", "b"),
        ]
        out = judge_self_inconsistency(pd.DataFrame(rows))
        assert out["n_self_contradictory"] == 1
        assert out["self_inconsistency_rate"] == pytest.approx(0.25)

    def test_declares_itself_a_lower_bound_and_not_human_comparable(self):
        rows = [_row(_unit(1), "gpt4_pair", "g", "a", "b", "a")]
        out = judge_self_inconsistency(pd.DataFrame(rows))
        # These flags exist so the number cannot be quoted without its caveats.
        assert out["is_lower_bound"]
        assert out["comparable_to_human_rate"] is False
