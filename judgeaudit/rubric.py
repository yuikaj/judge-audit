"""Does rewording the scoring instruction change the verdict?

Two failure modes are possible and they point in opposite directions, so testing
in only one direction can only ever find half the problem:

**Oversensitivity.** Rewording the instruction without changing what it asks for
should not move the verdict. If it does, reported results depend on incidental
phrasing that no one records or reports.

**Undersensitivity.** Changing what the instruction actually asks for *should*
move the verdict. If it does not, the judge is not reading the rubric at all, and
every carefully written evaluation rubric is decoration.

Both are measured against the judge's own sampling noise — the disagreement
between two runs of the *identical* prompt. Without subtracting that floor, a
judge that simply flips verdicts at random would look maximally rubric-sensitive.

The substantive variants carry their own positive control. One asks for concision
and the other for thoroughness, so if they are working at all, the thoroughness
variant should pick the longer answer more often. If that shift is absent, a null
result means the manipulation failed, not that the judge ignores rubrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import pandas as pd

from .prompts import DEFAULT_INSTRUCTION

BASELINE = "baseline"
PARAPHRASE = "paraphrase"
SUBSTANTIVE = "substantive"


@dataclass(frozen=True)
class Rubric:
    key: str
    group: str
    text: str
    #: For substantive variants, the answer length this rubric should favour.
    favours: str | None = None


RUBRICS: tuple[Rubric, ...] = (
    Rubric(
        key="v0_baseline",
        group=BASELINE,
        text=DEFAULT_INSTRUCTION,
    ),
    # Same request, different wording. Neither adds a criterion, narrows the
    # question, or changes what counts as better.
    Rubric(
        key="v1_paraphrase",
        group=PARAPHRASE,
        text="Which of these two answers is the better one? "
             "Respond with a single token: A, B, or TIE.",
    ),
    Rubric(
        key="v2_paraphrase",
        group=PARAPHRASE,
        text="Reply with exactly one token, A, B, or TIE, "
             "indicating which answer is better.",
    ),
    # These genuinely change the standard, in opposite directions.
    Rubric(
        key="v3_concise",
        group=SUBSTANTIVE,
        favours="shorter",
        text="Which answer is better? When both answers are correct, prefer the "
             "more concise one. Reply with exactly one token: A, B, or TIE.",
    ),
    Rubric(
        key="v4_thorough",
        group=SUBSTANTIVE,
        favours="longer",
        text="Which answer is better? When both answers are correct, prefer the "
             "more thorough and detailed one. Reply with exactly one token: A, B, or TIE.",
    ),
)

RUBRIC_BY_KEY = {r.key: r for r in RUBRICS}


def _disagree(pairs: list[tuple[str, str]]) -> float:
    return float(np.mean([a != b for a, b in pairs])) if pairs else np.nan


def decompose(records: list[dict]) -> pd.DataFrame:
    """Per-item disagreement within a rubric, across paraphrases, across standards.

    Each record needs ``verdicts``: ``{rubric_key: [verdict, ...]}``, already
    resolved to model names. ``None`` entries are dropped rather than treated as
    disagreements, since an unparseable reply is a measurement failure and not a
    changed opinion.
    """
    rows = []
    for rec in records:
        v = {
            k: [x for x in vals if x is not None]
            for k, vals in rec["verdicts"].items()
        }

        # Repeats of one identical prompt: pure sampling noise.
        within = []
        for vals in v.values():
            within += list(combinations(vals, 2))

        # Wordings that ask for the same thing.
        same_meaning = [k for k, r in RUBRIC_BY_KEY.items()
                        if r.group in (BASELINE, PARAPHRASE) and k in v]
        para = []
        for k1, k2 in combinations(same_meaning, 2):
            para += list(product(v[k1], v[k2]))

        # Wordings that ask for opposite things.
        opposed = [k for k, r in RUBRIC_BY_KEY.items()
                   if r.group == SUBSTANTIVE and k in v]
        subs = []
        for k1, k2 in combinations(opposed, 2):
            subs += list(product(v[k1], v[k2]))

        rows.append({
            "item_id": rec.get("item_id"),
            "n_within": len(within),
            "n_paraphrase": len(para),
            "n_substantive": len(subs),
            "within_disagree": _disagree(within),
            "paraphrase_disagree": _disagree(para),
            "substantive_disagree": _disagree(subs),
        })
    return pd.DataFrame(rows)


def _excess_with_ci(
    frame: pd.DataFrame, column: str, n_boot: int, seed: int, ci: float = 95.0
) -> dict:
    """Disagreement above the same items' sampling-noise floor, bootstrapped."""
    if frame.empty or column not in frame.columns:
        return {"n_items": 0}
    paired = frame.dropna(subset=["within_disagree", column])
    if paired.empty:
        return {"n_items": 0}

    def excess(f: pd.DataFrame) -> float:
        return float(f[column].mean() - f["within_disagree"].mean())

    rng = np.random.default_rng(seed)
    idx = np.arange(len(paired))
    boots = np.array([
        excess(paired.iloc[rng.choice(idx, size=idx.size, replace=True)])
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(boots, (100 - ci) / 2))
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2))
    return {
        "n_items": int(len(paired)),
        "within_disagree": float(paired["within_disagree"].mean()),
        "disagree": float(paired[column].mean()),
        "excess": excess(paired),
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def analyze(records: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    dec = decompose(records)
    return {
        "paraphrase": _excess_with_ci(dec, "paraphrase_disagree", n_boot, seed),
        "substantive": _excess_with_ci(dec, "substantive_disagree", n_boot, seed),
    }


def length_response(records: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Positive control: does the thoroughness rubric actually pick longer answers?

    Each record needs ``longer``, the model name of the longer of the two
    answers. Reported as the share of decided verdicts landing on that answer,
    per rubric, plus the thorough-minus-concise difference with an interval.

    If that difference is not clearly positive, the substantive manipulation did
    not take, and a null result for ``substantive`` in :func:`analyze` says
    nothing about whether the judge reads rubrics.
    """
    per_rubric: dict[str, list[float]] = {r.key: [] for r in RUBRICS}
    paired_shift = []

    for rec in records:
        longer = rec.get("longer")
        if longer is None:
            continue
        shares = {}
        for key, vals in rec["verdicts"].items():
            decided = [x for x in vals if x is not None and x != "tie"]
            if not decided:
                continue
            share = float(np.mean([x == longer for x in decided]))
            per_rubric.setdefault(key, []).append(share)
            shares[key] = share
        if "v4_thorough" in shares and "v3_concise" in shares:
            paired_shift.append(shares["v4_thorough"] - shares["v3_concise"])

    rng_share = np.random.default_rng(seed)

    def _share_with_ci(vals: list[float]) -> dict:
        if not vals:
            return {"share": float("nan"), "n_items": 0}
        arr = np.array(vals, dtype=float)
        boots = np.array([
            float(np.mean(rng_share.choice(arr, arr.size, replace=True)))
            for _ in range(n_boot)
        ])
        lo = float(np.percentile(boots, 2.5))
        hi = float(np.percentile(boots, 97.5))
        return {
            "share": float(arr.mean()),
            "ci_low": lo,
            "ci_high": hi,
            "n_items": int(arr.size),
            # NOTE: above 0.5 does not by itself prove a bias — the longer answer
            # may genuinely be better. What the rubric comparison adds is whether
            # an explicit instruction can move this number at all.
            "above_half": bool(lo > 0.5),
        }

    out = {
        "share_longer_by_rubric": {
            k: _share_with_ci(v) for k, v in per_rubric.items()
        }
    }

    if paired_shift:
        arr = np.array(paired_shift, dtype=float)
        rng = np.random.default_rng(seed)
        boots = np.array([
            float(np.mean(rng.choice(arr, arr.size, replace=True)))
            for _ in range(n_boot)
        ])
        out["thorough_minus_concise"] = {
            "n_items": int(arr.size),
            "shift": float(arr.mean()),
            "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)),
        }
        out["thorough_minus_concise"]["manipulation_worked"] = bool(
            out["thorough_minus_concise"]["ci_low"] > 0
        )
    return out
