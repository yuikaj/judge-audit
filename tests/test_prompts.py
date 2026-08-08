"""Tests for prompt construction and flip-aware verdict resolution.

``resolve_verdict`` is the highest-risk function in the package. Forgetting that
slot A holds a different model under a flip inverts every flipped judgment, which
would turn a perfectly stable judge into an apparently maximally unstable one and
manufacture a position effect out of nothing.
"""

import pytest

from judgeaudit.prompts import (
    DEFAULT_INSTRUCTION,
    build_pairwise_prompt,
    prompt_from_record,
    question_of,
    resolve_verdict,
)


class TestDefaultInstructionIsFrozen:
    """The cache is keyed on prompt text, so this string is load-bearing.

    Every judgment paid for so far was produced under exactly this wording.
    Changing a character would not fail loudly; it would silently invalidate the
    cache and quietly re-bill every experiment.
    """

    def test_exact_wording(self):
        assert DEFAULT_INSTRUCTION == (
            "Which answer is better? Reply with exactly one token: A, B, or TIE."
        )

    def test_is_the_default_of_build_pairwise_prompt(self):
        explicit = build_pairwise_prompt("q", "a", "b", instruction=DEFAULT_INSTRUCTION)
        implicit = build_pairwise_prompt("q", "a", "b")
        assert explicit == implicit

    def test_prompt_from_record_uses_it(self):
        rec = {
            "conversation_a": [{"role": "user", "content": "q"},
                               {"role": "assistant", "content": "a"}],
            "conversation_b": [{"role": "user", "content": "q"},
                               {"role": "assistant", "content": "b"}],
        }
        assert prompt_from_record(rec).endswith(DEFAULT_INSTRUCTION)


def _record():
    return {
        "model_a": "gpt-4",
        "model_b": "llama-13b",
        "conversation_a": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "Four."},
        ],
        "conversation_b": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "I think five."},
        ],
    }


class TestQuestionOf:
    def test_takes_first_user_message(self):
        convo = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
        assert question_of(convo) == "first"

    def test_empty_when_absent(self):
        assert question_of([{"role": "assistant", "content": "x"}]) == ""


class TestPromptFromRecord:
    def test_unflipped_puts_model_a_first(self):
        p = prompt_from_record(_record(), flip=False)
        assert p.index("Four.") < p.index("I think five.")

    def test_flipped_swaps_the_answers(self):
        p = prompt_from_record(_record(), flip=True)
        assert p.index("I think five.") < p.index("Four.")

    def test_flip_changes_nothing_but_order(self):
        a = prompt_from_record(_record(), flip=False)
        b = prompt_from_record(_record(), flip=True)
        # Same question, same instruction, same answers; only the arrangement
        # differs, otherwise the comparison measures more than position.
        assert sorted(a.split()) == sorted(b.split())

    def test_question_included_once(self):
        p = prompt_from_record(_record())
        assert p.count("What is 2+2?") == 1


class TestResolveVerdict:
    def test_unflipped_slot_a_is_model_a(self):
        assert resolve_verdict("A", "gpt-4", "llama-13b", flip=False) == "gpt-4"
        assert resolve_verdict("B", "gpt-4", "llama-13b", flip=False) == "llama-13b"

    def test_flipped_slot_a_is_model_b(self):
        # Under a flip the model shown first is model_b.
        assert resolve_verdict("A", "gpt-4", "llama-13b", flip=True) == "llama-13b"
        assert resolve_verdict("B", "gpt-4", "llama-13b", flip=True) == "gpt-4"

    def test_stable_judge_resolves_identically_in_both_orders(self):
        """A judge that always prefers gpt-4 must look consistent, not flipped."""
        unflipped = resolve_verdict("A", "gpt-4", "llama-13b", flip=False)
        flipped = resolve_verdict("B", "gpt-4", "llama-13b", flip=True)
        assert unflipped == flipped == "gpt-4"

    def test_tie_is_orientation_independent(self):
        assert resolve_verdict("TIE", "a", "b", flip=False) == "tie"
        assert resolve_verdict("TIE", "a", "b", flip=True) == "tie"

    def test_none_propagates(self):
        assert resolve_verdict(None, "a", "b", flip=False) is None
