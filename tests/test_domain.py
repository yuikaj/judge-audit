"""Tests for the domain-slice construction.

Three things here would silently inflate accuracy if they broke: unbalanced
labels, contrastive answers that differ by more than their conclusion, and
flip-blind choice resolution. Each gets direct coverage.
"""

import math

import pytest

from judgeaudit.domain import (
    BIOMEDICAL,
    DomainItem,
    _balanced_sample,
    contrastive_answers,
    resolve_choice,
    score_item,
)


def _items(n_yes, n_no):
    out = []
    for i in range(n_yes):
        out.append(DomainItem(f"y{i}", BIOMEDICAL, "q?", "evidence", "yes"))
    for i in range(n_no):
        out.append(DomainItem(f"n{i}", BIOMEDICAL, "q?", "evidence", "no"))
    return out


class TestContrastiveAnswers:
    def test_bodies_are_identical(self):
        yes, no = contrastive_answers("The study found a strong effect.")
        # Everything after the conclusion must match, or the judge could win by
        # noticing length or wording instead of reading the evidence.
        assert yes.removeprefix("Yes. ") == no.removeprefix("No. ")

    def test_only_the_conclusion_differs(self):
        yes, no = contrastive_answers("Body text here.")
        assert yes.startswith("Yes. ") and no.startswith("No. ")
        assert len(yes) - len("Yes. ") == len(no) - len("No. ")

    def test_evidence_is_stripped(self):
        yes, _ = contrastive_answers("   padded   ")
        assert yes == "Yes. padded"


class TestResolveChoice:
    def test_unflipped_slot_a_is_yes(self):
        assert resolve_choice("A", flip=False) == "yes"
        assert resolve_choice("B", flip=False) == "no"

    def test_flipped_slot_a_is_no(self):
        assert resolve_choice("A", flip=True) == "no"
        assert resolve_choice("B", flip=True) == "yes"

    def test_consistent_judge_resolves_the_same_in_both_arrangements(self):
        """A judge that always endorses 'yes' must look consistent."""
        assert resolve_choice("A", flip=False) == resolve_choice("B", flip=True) == "yes"

    def test_tie_and_none_pass_through(self):
        assert resolve_choice("TIE", flip=True) == "tie"
        assert resolve_choice(None, flip=False) is None


class TestBalancedSample:
    def test_labels_are_balanced(self):
        picked = _balanced_sample(_items(50, 10), n=20, seed=0)
        # Only 10 no-true items exist, so balance caps the sample at 10 each.
        assert sum(1 for x in picked if x.truth == "yes") == 10
        assert sum(1 for x in picked if x.truth == "no") == 10

    def test_respects_requested_size_when_pool_allows(self):
        picked = _balanced_sample(_items(50, 50), n=20, seed=0)
        assert len(picked) == 20
        assert sum(1 for x in picked if x.truth == "yes") == 10

    def test_deterministic_for_a_seed(self):
        a = _balanced_sample(_items(30, 30), n=10, seed=7)
        b = _balanced_sample(_items(30, 30), n=10, seed=7)
        # Reruns must hit the judgment cache rather than sampling new items.
        assert [x.item_id for x in a] == [x.item_id for x in b]

    def test_different_seeds_differ(self):
        a = _balanced_sample(_items(30, 30), n=10, seed=1)
        b = _balanced_sample(_items(30, 30), n=10, seed=2)
        assert [x.item_id for x in a] != [x.item_id for x in b]


class TestScoreItem:
    def test_accuracy_over_decided_judgments(self):
        s = score_item(["yes", "yes", "no", "yes"], truth="yes")
        assert s["accuracy"] == pytest.approx(0.75)
        assert s["n_decided"] == 4

    def test_ties_excluded_from_accuracy_but_counted(self):
        s = score_item(["yes", "tie", "tie", "no"], truth="yes")
        assert s["n_tie"] == 2
        assert s["n_decided"] == 2
        # Refusing to choose is a different failure from choosing wrongly.
        assert s["accuracy"] == pytest.approx(0.5)

    def test_unparsed_counted_separately(self):
        s = score_item(["yes", None, None, "yes"], truth="yes")
        assert s["n_unparsed"] == 2
        assert s["accuracy"] == pytest.approx(1.0)

    def test_all_unusable_yields_nan_not_zero(self):
        s = score_item([None, "tie"], truth="no")
        # Zero would be indistinguishable from a confidently wrong judge.
        assert math.isnan(s["accuracy"])
