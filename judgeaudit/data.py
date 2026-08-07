"""Loading and alignment for pairwise-judgment datasets.

The core abstraction is the *comparison unit*: a single question answered by a
specific pair of models at a specific turn. A unit is identified without regard
to which model happened to be shown first, so that judgments made under
different presentation orders can be compared to each other.

Verdicts are stored as the *name of the winning model* rather than as a slot
("model_a" / "model_b"). Slot-encoded verdicts are only meaningful alongside the
ordering they were produced under, and silently comparing them across sources
with different orderings is the most common way to get this analysis wrong.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal

import pandas as pd

MT_BENCH_HF_ID = "lmsys/mt_bench_human_judgments"

#: Verdict for a unit where neither model won, including the case where a judge
#: contradicted itself when the presentation order was flipped.
TIE = "tie"

#: Verdict recorded by the MT-Bench authors when running a judge in both
#: presentation orders produced conflicting winners. Preserved as its own value
#: because it is direct evidence of position sensitivity, not an ordinary tie.
TIE_INCONSISTENT = "tie (inconsistent)"

Source = Literal["gpt4_pair", "human"]


@dataclass(frozen=True)
class Unit:
    """Identifies a comparison independent of presentation order."""

    question_id: int
    turn: int
    pair: tuple[str, str]  # alphabetically ordered, so order-insensitive

    @staticmethod
    def of(question_id: int, turn: int, model_a: str, model_b: str) -> "Unit":
        lo, hi = sorted((model_a, model_b))
        return Unit(question_id=int(question_id), turn=int(turn), pair=(lo, hi))


def _resolve_winner(slot_winner: str, model_a: str, model_b: str) -> str:
    """Translate a slot-encoded verdict into the winning model's name.

    Anything that is not a clean win for one side collapses to a tie, except the
    authors' explicit inconsistency marker, which is kept distinct.
    """
    if slot_winner == "model_a":
        return model_a
    if slot_winner == "model_b":
        return model_b
    if slot_winner == TIE_INCONSISTENT:
        return TIE_INCONSISTENT
    return TIE


def load_mtbench(cache_dir: str | None = None) -> pd.DataFrame:
    """Load MT-Bench pairwise judgments as one tidy frame.

    Returns one row per judgment with both the order-insensitive unit key and
    the presentation order that judgment was actually made under, so that
    position effects remain recoverable downstream.
    """
    from datasets import load_dataset

    ds = load_dataset(MT_BENCH_HF_ID, cache_dir=cache_dir)

    rows: list[dict] = []
    for source in ("gpt4_pair", "human"):
        split = ds[source]
        for rec in split:
            unit = Unit.of(
                rec["question_id"], rec["turn"], rec["model_a"], rec["model_b"]
            )
            rows.append(
                {
                    "source": source,
                    "judge": rec["judge"],
                    "question_id": unit.question_id,
                    "turn": unit.turn,
                    "pair": unit.pair,
                    "model_a": rec["model_a"],  # the model shown FIRST
                    "model_b": rec["model_b"],  # the model shown SECOND
                    "winner": _resolve_winner(
                        rec["winner"], rec["model_a"], rec["model_b"]
                    ),
                    "winner_slot": rec["winner"],
                    "conversation_a": rec["conversation_a"],
                    "conversation_b": rec["conversation_b"],
                }
            )

    df = pd.DataFrame(rows)
    df["unit"] = list(
        zip(df["question_id"], df["turn"], df["pair"])
    )  # hashable unit key
    return df


def answer_text(conversation: Iterable[dict]) -> str:
    """Extract the assistant's reply from a stored conversation.

    MT-Bench turn-2 conversations contain two assistant messages; the judgment
    concerns the final one, so that is what is returned.
    """
    replies = [m["content"] for m in conversation if m.get("role") == "assistant"]
    return replies[-1] if replies else ""


def majority_human_verdict(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the multiple human annotators per unit into one verdict.

    Ties in the vote (including genuine 50/50 splits) resolve to ``TIE``. The
    number of annotators and the size of the winning bloc are retained so that
    downstream analysis can weight or filter by how contested a unit was.
    """
    human = df[df["source"] == "human"]

    records = []
    for unit, grp in human.groupby("unit"):
        counts: dict[str, int] = defaultdict(int)
        for w in grp["winner"]:
            counts[w] += 1
        top = max(counts.values())
        leaders = [k for k, v in counts.items() if v == top]
        verdict = leaders[0] if len(leaders) == 1 else TIE
        qid, turn, pair = unit
        records.append(
            {
                "unit": unit,
                "question_id": qid,
                "turn": turn,
                "pair": pair,
                "human_verdict": verdict,
                "n_annotators": len(grp),
                "top_votes": top,
                "unanimous": top == len(grp),
            }
        )
    return pd.DataFrame(records)
