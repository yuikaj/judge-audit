"""Tests for the live-judge runner. No real model calls are made.

The critical property is that the cache is keyed *per replicate*. Caching on the
prompt alone would make every repeat of a question return the first answer, so
self-consistency would measure as perfect regardless of how unstable the judge
is. That failure is silent and would invalidate the whole experiment, so it is
tested from several directions.
"""

import json

import pytest

from judgeaudit.runner import JudgeConfig, JudgeRunner, parse_verdict, summarize_cost


class FakeCLI:
    """Stands in for the CLI, returning scripted replies and counting calls."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, prompt):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(reply, Exception):
            return "", 0.0, str(reply)
        return reply, 0.01, None


@pytest.fixture
def runner(tmp_path):
    return JudgeRunner(cache_dir=tmp_path, config=JudgeConfig(model="test-model"))


class TestParseVerdict:
    @pytest.mark.parametrize("text,expected", [
        ("A", "A"), ("B", "B"), ("TIE", "TIE"),
        (" a ", "A"), ("tie", "TIE"), ("A.", "A"),
    ])
    def test_accepts_clean_verdicts(self, text, expected):
        assert parse_verdict(text) == expected

    def test_rejects_ambiguous_reply(self):
        # Coercing this to "A" would invent agreement the judge never expressed.
        assert parse_verdict("I think A, though B is also reasonable") is None

    def test_rejects_empty_and_verdictless(self):
        assert parse_verdict("") is None
        assert parse_verdict("I cannot decide") is None

    def test_repeated_same_verdict_is_fine(self):
        assert parse_verdict("A. Definitely A.") == "A"


class TestCachePerReplicate:
    def test_different_replicates_are_separate_calls(self, runner):
        fake = FakeCLI(["A", "B", "TIE"])
        runner._invoke = fake
        v = [runner.judge("p", replicate=r).verdict for r in range(3)]
        assert fake.calls == 3
        # The judge changed its mind; the cache must preserve that.
        assert v == ["A", "B", "TIE"]

    def test_same_replicate_hits_cache(self, runner):
        fake = FakeCLI(["A", "B"])
        runner._invoke = fake
        first = runner.judge("p", replicate=0)
        second = runner.judge("p", replicate=0)
        assert fake.calls == 1
        assert not first.cached and second.cached
        assert second.verdict == "A"

    def test_replicate_variation_survives_a_rerun(self, runner):
        fake = FakeCLI(["A", "B", "TIE"])
        runner._invoke = fake
        [runner.judge("p", replicate=r) for r in range(3)]
        again = [runner.judge("p", replicate=r).verdict for r in range(3)]
        # Would collapse to ["A","A","A"] if the cache ignored replicate.
        assert again == ["A", "B", "TIE"]
        assert fake.calls == 3

    def test_different_prompts_do_not_share_entries(self, runner):
        fake = FakeCLI(["A", "B"])
        runner._invoke = fake
        assert runner.judge("p1", replicate=0).verdict == "A"
        assert runner.judge("p2", replicate=0).verdict == "B"
        assert fake.calls == 2

    def test_config_change_invalidates_cache(self, tmp_path):
        r1 = JudgeRunner(cache_dir=tmp_path, config=JudgeConfig(model="m1"))
        r1._invoke = FakeCLI(["A"])
        r1.judge("p", replicate=0)

        r2 = JudgeRunner(cache_dir=tmp_path, config=JudgeConfig(model="m2"))
        fake2 = FakeCLI(["B"])
        r2._invoke = fake2
        # A different model is a different experiment, not a cache hit.
        assert r2.judge("p", replicate=0).verdict == "B"
        assert fake2.calls == 1


class TestErrorHandling:
    def test_errors_are_not_cached(self, runner):
        fake = FakeCLI([RuntimeError("timeout"), "A"])
        runner._invoke = fake
        first = runner.judge("p", replicate=0)
        assert first.error and first.verdict is None
        # Retrying must reach the model again rather than replaying the failure.
        second = runner.judge("p", replicate=0)
        assert second.verdict == "A"
        assert fake.calls == 2

    def test_unparsed_reply_is_cached_but_marked(self, runner):
        fake = FakeCLI(["maybe A or B"])
        runner._invoke = fake
        res = runner.judge("p", replicate=0)
        assert res.error is None
        assert res.verdict is None and not res.parsed
        # A genuine ambiguous answer is data, so it is not re-paid for.
        runner.judge("p", replicate=0)
        assert fake.calls == 1


class TestJudgeMany:
    def test_shape_and_order_preserved(self, runner):
        runner._invoke = FakeCLI(["A"])
        out = runner.judge_many(["p1", "p2", "p3"], replicates=2, progress=False)
        assert len(out) == 3
        assert all(len(row) == 2 for row in out)

    def test_replicate_index_recorded(self, runner):
        runner._invoke = FakeCLI(["A"])
        out = runner.judge_many(["p"], replicates=3, progress=False)
        assert sorted(r.replicate for r in out[0]) == [0, 1, 2]


class TestSummarizeCost:
    def test_counts_each_category(self, runner):
        runner._invoke = FakeCLI(["A", "nonsense here", RuntimeError("boom")])
        rows = [[runner.judge(f"p{i}", replicate=0) for i in range(3)]]
        s = summarize_cost(rows)
        assert s["n_calls"] == 3
        assert s["n_errors"] == 1
        assert s["n_unparsed"] == 1
        assert s["cost_usd"] > 0
