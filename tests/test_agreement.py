"""Tests for agreement scoring and the leave-one-out construction.

These target the two ways this analysis can quietly produce a wrong headline:
leaking the held-out annotator into the consensus they are scored against, and
resampling correlated rows as if they were independent.
"""

import numpy as np
import pandas as pd
import pytest

from judgeaudit.agreement import (
    _score,
    bootstrap_gap,
    collapse_inconsistent,
    human_loo_ceiling,
    loo_records,
    loo_showdown,
)
from judgeaudit.data import TIE, TIE_INCONSISTENT


def _rows(unit, human_verdicts, judge_verdict):
    qid, turn, pair = unit
    rows = [
        {
            "source": "human",
            "judge": f"expert_{i}",
            "question_id": qid,
            "turn": turn,
            "pair": pair,
            "winner": v,
            "unit": unit,
        }
        for i, v in enumerate(human_verdicts)
    ]
    rows.append(
        {
            "source": "gpt4_pair",
            "judge": "gpt4_pair",
            "question_id": qid,
            "turn": turn,
            "pair": pair,
            "winner": judge_verdict,
            "unit": unit,
        }
    )
    return rows


class TestScore:
    def test_perfect_agreement(self):
        r = _score(["a", "b", "a"], ["a", "b", "a"])
        assert r.raw_agreement == 1.0
        assert r.cohen_kappa == 1.0

    def test_raw_agreement_can_hide_zero_information(self):
        """A judge that always says 'a' looks decent on raw agreement."""
        truth = ["a"] * 8 + ["b", "b"]
        lazy = ["a"] * 10
        r = _score(lazy, truth)
        assert r.raw_agreement == pytest.approx(0.8)
        # ...but carries no information, which only kappa reveals.
        assert np.isnan(r.cohen_kappa) or r.cohen_kappa == pytest.approx(0.0)

    def test_empty_input_is_nan_not_crash(self):
        r = _score([], [])
        assert r.n == 0
        assert np.isnan(r.raw_agreement)


class TestCollapseInconsistent:
    def test_folds_marker_into_tie(self):
        assert collapse_inconsistent(["a", TIE_INCONSISTENT, TIE]) == ["a", TIE, TIE]

    def test_leaves_other_values_untouched(self):
        assert collapse_inconsistent(["gpt-4", "llama-13b"]) == ["gpt-4", "llama-13b"]


class TestLooRecords:
    def test_held_out_annotator_excluded_from_own_consensus(self):
        """The leak this guards against would inflate the human ceiling."""
        unit = (1, 1, ("a", "b"))
        # Two say 'a', one says 'b'. For the held-out 'b' voter, consensus is
        # 'a'; for each held-out 'a' voter, the rest are 'a' and 'b' -> no
        # consensus, so those rows are dropped.
        df = pd.DataFrame(_rows(unit, ["a", "a", "b"], "a"))
        rec = loo_records(df)
        assert list(rec["human"]) == ["b"]
        assert list(rec["consensus"]) == ["a"]

    def test_single_annotator_unit_is_skipped(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_rows(unit, ["a"], "a"))
        assert loo_records(df).empty

    def test_one_row_per_held_out_annotator(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_rows(unit, ["a", "a", "a"], "a"))
        rec = loo_records(df)
        assert len(rec) == 3
        assert set(rec["consensus"]) == {"a"}

    def test_unit_retained_for_clustered_resampling(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_rows(unit, ["a", "a"], "a"))
        assert "unit" in loo_records(df).columns

    def test_judge_inconsistency_marker_normalised(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_rows(unit, ["a", "a"], TIE_INCONSISTENT))
        assert set(loo_records(df)["judge"]) == {TIE}

    def test_units_without_a_judgment_are_dropped(self):
        unit = (1, 1, ("a", "b"))
        rows = [r for r in _rows(unit, ["a", "a"], "a") if r["source"] == "human"]
        assert loo_records(pd.DataFrame(rows)).empty


class TestShowdown:
    def test_judge_and_human_scored_on_identical_labels(self):
        units = [(i, 1, ("a", "b")) for i in range(6)]
        rows = []
        for u in units:
            rows += _rows(u, ["a", "a", "b"], "a")
        out = loo_showdown(pd.DataFrame(rows))
        # Same n on both sides is what "matched" means; if these ever diverge the
        # comparison has silently become unfair again.
        assert out["human"]["n"] == out["judge"]["n"]

    def test_ceiling_matches_showdown_human_side(self):
        units = [(i, 1, ("a", "b")) for i in range(6)]
        rows = []
        for u in units:
            rows += _rows(u, ["a", "b", "b"], "b")
        ceiling = human_loo_ceiling(pd.DataFrame(rows))
        showdown = loo_showdown(pd.DataFrame(rows))
        assert ceiling.n == showdown["human"]["n"]
        assert ceiling.raw_agreement == pytest.approx(showdown["human"]["raw_agreement"])


class TestBootstrap:
    def test_resamples_units_not_rows(self):
        """With one unit, every resample is that same unit, so the gap is constant."""
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_rows(unit, ["a", "b", "b"], "a"))
        out = bootstrap_gap(df, n_boot=50, seed=1)
        assert out["n_units"] == 1
        assert out["ci_low"] == pytest.approx(out["ci_high"])

    def test_reports_whether_interval_excludes_zero(self):
        # Verdicts must actually vary across units, otherwise kappa is undefined
        # and there is no interval to speak of (see the degenerate test below).
        rows = []
        for i in range(12):
            unit = (i, 1, ("a", "b"))
            if i % 2:
                rows += _rows(unit, ["a", "a", "b"], "a")
            else:
                rows += _rows(unit, ["b", "b", "a"], "b")
        out = bootstrap_gap(pd.DataFrame(rows), n_boot=50, seed=0)
        assert isinstance(out["excludes_zero"], bool)
        assert not out["degenerate"]
        assert out["ci_low"] <= out["ci_high"]

    def test_undefined_kappa_is_flagged_not_read_as_null_result(self):
        """An unestimable gap must not masquerade as 'no significant difference'."""
        rows = []
        for i in range(12):
            # Every held-out human says 'b' against a consensus of 'a': one label
            # each side, so kappa is undefined for every resample.
            rows += _rows((i, 1, ("a", "b")), ["a", "a", "b"], "a")
        out = bootstrap_gap(pd.DataFrame(rows), n_boot=50, seed=0)
        assert out["degenerate"]
        assert out["n_valid_boot"] < out["n_boot"]
        # False here means "not established", and `degenerate` is what tells the
        # caller which kind of not-established this is.
        assert out["excludes_zero"] is False

    def test_empty_input_short_circuits(self):
        empty = pd.DataFrame(
            columns=["source", "judge", "question_id", "turn", "pair", "winner", "unit"]
        )
        assert bootstrap_gap(empty)["n_boot"] == 0
