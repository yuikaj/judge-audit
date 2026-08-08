"""Tests for rubric-sensitivity analysis.

The design decision most likely to be broken by a later edit is that the baseline
wording belongs in the *same-meaning* group as the paraphrases: it asks for the
same thing they do. If it drifted into its own group, or into the substantive
group, the two headline numbers would silently swap meaning.
"""

import math

import numpy as np
import pytest

from judgeaudit.rubric import (
    BASELINE,
    PARAPHRASE,
    SUBSTANTIVE,
    RUBRICS,
    RUBRIC_BY_KEY,
    analyze,
    decompose,
    length_response,
)


def _rec(item_id, verdicts, longer=None):
    return {"item_id": item_id, "verdicts": verdicts, "longer": longer}


class TestRubricSet:
    def test_groups_present(self):
        groups = {r.group for r in RUBRICS}
        assert groups == {BASELINE, PARAPHRASE, SUBSTANTIVE}

    def test_exactly_one_baseline(self):
        assert sum(1 for r in RUBRICS if r.group == BASELINE) == 1

    def test_substantive_variants_oppose_each_other(self):
        favours = {r.favours for r in RUBRICS if r.group == SUBSTANTIVE}
        # Opposed directions are what make the positive control meaningful.
        assert favours == {"shorter", "longer"}

    def test_only_substantive_declare_a_direction(self):
        for r in RUBRICS:
            if r.group != SUBSTANTIVE:
                assert r.favours is None

    def test_keys_unique(self):
        keys = [r.key for r in RUBRICS]
        assert len(keys) == len(set(keys)) == len(RUBRIC_BY_KEY)

    def test_every_rubric_asks_for_one_token(self):
        # The parser only accepts a single verdict token; a variant that invited
        # prose would inflate the unparsed rate and look like instability.
        for r in RUBRICS:
            assert "one token" in r.text or "single token" in r.text


class TestDecompose:
    def test_within_pairs_come_from_repeats_of_one_rubric(self):
        rec = _rec("i1", {"v0_baseline": ["a", "b"], "v1_paraphrase": ["a", "a"]})
        row = decompose([rec]).iloc[0]
        assert row["n_within"] == 2  # one pair from each rubric
        assert row["within_disagree"] == pytest.approx(0.5)

    def test_baseline_is_grouped_with_paraphrases(self):
        """Baseline asks the same thing as the paraphrases, so it belongs there."""
        rec = _rec("i1", {"v0_baseline": ["a"], "v1_paraphrase": ["b"]})
        row = decompose([rec]).iloc[0]
        assert row["n_paraphrase"] == 1
        assert row["paraphrase_disagree"] == pytest.approx(1.0)

    def test_substantive_pairs_exclude_baseline_and_paraphrases(self):
        rec = _rec("i1", {
            "v0_baseline": ["a"],
            "v1_paraphrase": ["a"],
            "v3_concise": ["a"],
            "v4_thorough": ["b"],
        })
        row = decompose([rec]).iloc[0]
        # Only concise-vs-thorough counts as an opposed-standards comparison.
        assert row["n_substantive"] == 1
        assert row["substantive_disagree"] == pytest.approx(1.0)

    def test_none_verdicts_dropped_not_counted_as_disagreement(self):
        rec = _rec("i1", {"v0_baseline": ["a", None], "v1_paraphrase": ["a", None]})
        row = decompose([rec]).iloc[0]
        assert row["n_within"] == 0  # each rubric has one usable verdict
        assert row["n_paraphrase"] == 1
        assert row["paraphrase_disagree"] == pytest.approx(0.0)

    def test_missing_rubric_is_tolerated(self):
        rec = _rec("i1", {"v0_baseline": ["a", "a"]})
        row = decompose([rec]).iloc[0]
        assert row["n_substantive"] == 0
        assert math.isnan(row["substantive_disagree"])


class TestAnalyze:
    def _stable(self, n=10):
        # Judge never changes its mind, under any wording.
        return [
            _rec(f"i{i}", {r.key: ["a", "a"] for r in RUBRICS})
            for i in range(n)
        ]

    def test_no_excess_when_judge_is_perfectly_stable(self):
        out = analyze(self._stable(), n_boot=100)
        assert out["paraphrase"]["excess"] == pytest.approx(0.0)
        assert not out["paraphrase"]["excludes_zero"]

    def test_detects_rewording_effect_above_noise(self):
        recs = []
        for i in range(12):
            recs.append(_rec(f"i{i}", {
                # Perfectly consistent within each wording...
                "v0_baseline": ["a", "a"],
                "v1_paraphrase": ["b", "b"],
                "v2_paraphrase": ["b", "b"],
            }))
        out = analyze(recs, n_boot=300)
        assert out["paraphrase"]["within_disagree"] == pytest.approx(0.0)
        assert out["paraphrase"]["excess"] > 0.5
        assert out["paraphrase"]["excludes_zero"]

    def test_noise_is_subtracted_not_ignored(self):
        """A judge that is equally erratic everywhere shows no rubric effect.

        Verdicts are drawn at random rather than hand-written. Within-rubric
        pairs come from ``combinations`` (no self-pairing) and cross-rubric pairs
        from ``product`` (all combinations); the two agree in expectation, but a
        hand-built sequence like ["a", "b"] forces 100% within-disagreement
        against 50% across, which would look like a large negative effect and
        test nothing about the code.
        """
        rng = np.random.default_rng(0)
        keys = ["v0_baseline", "v1_paraphrase", "v2_paraphrase"]
        recs = [
            _rec(f"i{i}", {
                k: [str(x) for x in rng.choice(["a", "b"], size=6)] for k in keys
            })
            for i in range(40)
        ]
        out = analyze(recs, n_boot=300)
        # Both rates sit near 0.5, so the excess is near zero: reporting the raw
        # cross rate instead would have called this rubric sensitivity.
        assert out["paraphrase"]["within_disagree"] > 0.4
        assert abs(out["paraphrase"]["excess"]) < 0.1
        assert not out["paraphrase"]["excludes_zero"]

    def test_empty_input_short_circuits(self):
        assert analyze([], n_boot=10)["paraphrase"]["n_items"] == 0


class TestLengthControl:
    def test_detects_the_intended_shift(self):
        recs = []
        for i in range(15):
            recs.append(_rec(f"i{i}", {
                "v3_concise": ["short", "short"],
                "v4_thorough": ["long", "long"],
            }, longer="long"))
        out = length_response(recs, n_boot=300)
        assert out["thorough_minus_concise"]["shift"] == pytest.approx(1.0)
        assert out["thorough_minus_concise"]["manipulation_worked"]

    def test_flags_a_manipulation_that_did_not_take(self):
        recs = []
        for i in range(15):
            recs.append(_rec(f"i{i}", {
                "v3_concise": ["long", "long"],
                "v4_thorough": ["long", "long"],
            }, longer="long"))
        out = length_response(recs, n_boot=300)
        # Both rubrics behave identically: the manipulation did nothing, and a
        # null sensitivity result would therefore be uninterpretable.
        assert out["thorough_minus_concise"]["shift"] == pytest.approx(0.0)
        assert not out["thorough_minus_concise"]["manipulation_worked"]

    def test_ties_excluded_from_the_share(self):
        recs = [_rec("i1", {"v4_thorough": ["long", "tie", "tie"]}, longer="long")]
        out = length_response(recs, n_boot=50)
        entry = out["share_longer_by_rubric"]["v4_thorough"]
        assert entry["share"] == pytest.approx(1.0)
        assert entry["n_items"] == 1

    def test_each_share_carries_an_interval(self):
        recs = [
            _rec(f"i{i}", {"v0_baseline": ["long", "short"]}, longer="long")
            for i in range(20)
        ]
        entry = length_response(recs, n_boot=300)["share_longer_by_rubric"]["v0_baseline"]
        # A bare share cannot support a claim about length preference.
        assert entry["ci_low"] <= entry["share"] <= entry["ci_high"]
        assert entry["n_items"] == 20

    def test_share_at_chance_is_not_flagged_above_half(self):
        recs = [
            _rec(f"i{i}", {"v0_baseline": ["long", "short"]}, longer="long")
            for i in range(30)
        ]
        entry = length_response(recs, n_boot=300)["share_longer_by_rubric"]["v0_baseline"]
        assert entry["share"] == pytest.approx(0.5)
        assert not entry["above_half"]

    def test_items_without_a_longer_answer_are_skipped(self):
        recs = [_rec("i1", {"v4_thorough": ["a", "a"]}, longer=None)]
        out = length_response(recs, n_boot=50)
        assert "thorough_minus_concise" not in out
