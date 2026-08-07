"""Tests for loading and verdict normalisation.

The bug these guard against is slot confusion: treating "model_a won" as
comparable across two judgments that presented the models in opposite orders.
That error is silent, plausible-looking, and would invalidate every downstream
number, so it gets the most direct tests here.
"""

import pandas as pd
import pytest

from judgeaudit.data import (
    TIE,
    TIE_INCONSISTENT,
    Unit,
    _resolve_winner,
    answer_text,
    majority_human_verdict,
)


class TestUnit:
    def test_is_order_insensitive(self):
        u1 = Unit.of(81, 1, "alpaca-13b", "claude-v1")
        u2 = Unit.of(81, 1, "claude-v1", "alpaca-13b")
        assert u1 == u2
        assert u1.pair == ("alpaca-13b", "claude-v1")

    def test_distinguishes_turn_and_question(self):
        base = Unit.of(81, 1, "a", "b")
        assert base != Unit.of(81, 2, "a", "b")
        assert base != Unit.of(82, 1, "a", "b")

    def test_is_hashable(self):
        assert len({Unit.of(1, 1, "a", "b"), Unit.of(1, 1, "b", "a")}) == 1


class TestResolveWinner:
    def test_maps_slot_to_model_name(self):
        assert _resolve_winner("model_a", "gpt-4", "llama-13b") == "gpt-4"
        assert _resolve_winner("model_b", "gpt-4", "llama-13b") == "llama-13b"

    def test_same_winner_regardless_of_presentation_order(self):
        """The whole point: gpt-4 winning must resolve to 'gpt-4' either way."""
        shown_first = _resolve_winner("model_a", "gpt-4", "llama-13b")
        shown_second = _resolve_winner("model_b", "llama-13b", "gpt-4")
        assert shown_first == shown_second == "gpt-4"

    def test_inconsistency_marker_is_preserved(self):
        # Must NOT collapse into a plain tie here: it is evidence of position
        # sensitivity and is needed intact downstream.
        assert _resolve_winner(TIE_INCONSISTENT, "a", "b") == TIE_INCONSISTENT

    def test_plain_tie_and_unknown_labels_collapse(self):
        assert _resolve_winner("tie", "a", "b") == TIE
        assert _resolve_winner("tie (bothbad)", "a", "b") == TIE


class TestAnswerText:
    def test_takes_final_assistant_message(self):
        convo = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "second"},
        ]
        # Turn-2 judgments concern the second reply, not the first.
        assert answer_text(convo) == "second"

    def test_empty_when_no_assistant_turn(self):
        assert answer_text([{"role": "user", "content": "q"}]) == ""


def _human_rows(unit, verdicts):
    qid, turn, pair = unit
    return [
        {
            "source": "human",
            "judge": f"expert_{i}",
            "question_id": qid,
            "turn": turn,
            "pair": pair,
            "winner": v,
            "unit": unit,
        }
        for i, v in enumerate(verdicts)
    ]


class TestMajorityHumanVerdict:
    def test_clear_majority_wins(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_human_rows(unit, ["a", "a", "b"]))
        out = majority_human_verdict(df)
        assert out.loc[0, "human_verdict"] == "a"
        assert out.loc[0, "n_annotators"] == 3
        assert not out.loc[0, "unanimous"]

    def test_even_split_resolves_to_tie(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_human_rows(unit, ["a", "b"]))
        out = majority_human_verdict(df)
        # A 1-1 split is not evidence for either side.
        assert out.loc[0, "human_verdict"] == TIE

    def test_unanimous_flag(self):
        unit = (1, 1, ("a", "b"))
        df = pd.DataFrame(_human_rows(unit, ["a", "a"]))
        out = majority_human_verdict(df)
        assert out.loc[0, "unanimous"]

    def test_ignores_judge_rows(self):
        unit = (1, 1, ("a", "b"))
        rows = _human_rows(unit, ["a", "a"])
        rows.append({**rows[0], "source": "gpt4_pair", "judge": "gpt4_pair", "winner": "b"})
        out = majority_human_verdict(pd.DataFrame(rows))
        assert len(out) == 1
        assert out.loc[0, "n_annotators"] == 2
        assert out.loc[0, "human_verdict"] == "a"
