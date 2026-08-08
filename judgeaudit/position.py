"""Does the order in which two answers are shown change the verdict?

Two complementary questions are asked here, because they can come apart: a judge
can be *unstable* under reordering without being *biased* toward either slot, and
a judge can be systematically biased while rarely contradicting itself outright.

    instability   how often does the verdict change when the order flips?
    direction     when it matters, does the answer shown first tend to win?

For human annotators, instability cannot be read off the cross-order disagreement
rate alone. Two humans who saw opposite orders may disagree simply because humans
disagree with each other. The disagreement rate *within* a single order measures
that baseline noise, and only the excess above it can be attributed to
presentation order.

GPT-4's judgments in MT-Bench carry the authors' own ``tie (inconsistent)``
marker, produced by running the judge in both orders. That rate is reported here
too, but it is *not* the same measurement as the human one and the two should not
be placed side by side without the caveat attached to
:func:`judge_self_inconsistency`.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, product

import numpy as np
import pandas as pd

from .data import TIE, TIE_INCONSISTENT


def _human_by_unit_order(df: pd.DataFrame) -> dict:
    """Group human verdicts by unit, then by the exact presentation order used."""
    human = df[df["source"] == "human"]
    out: dict = defaultdict(lambda: defaultdict(list))
    for unit, ma, mb, w in zip(
        human["unit"], human["model_a"], human["model_b"], human["winner"]
    ):
        out[unit][(ma, mb)].append(w)
    return out


def disagreement_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Per-unit within-order and cross-order disagreement among human annotators.

    For each unit, every pair of annotators who saw the *same* order contributes
    to ``within``, and every pair who saw *opposite* orders contributes to
    ``cross``. Because verdicts are stored as model names, a "disagreement" here
    is a genuine difference of opinion about which answer was better, not an
    artifact of the two annotators having seen different slots.

    Units contributing to both columns support the paired analysis in
    :func:`position_instability`; the rest are still returned so that the
    unpaired totals can be inspected.
    """
    rows = []
    for unit, by_order in _human_by_unit_order(df).items():
        orders = list(by_order)

        within_pairs = []
        for o in orders:
            within_pairs += list(combinations(by_order[o], 2))

        cross_pairs = []
        if len(orders) == 2:
            cross_pairs = list(product(by_order[orders[0]], by_order[orders[1]]))

        rows.append(
            {
                "unit": unit,
                "n_within_pairs": len(within_pairs),
                "n_cross_pairs": len(cross_pairs),
                "within_disagree": (
                    float(np.mean([a != b for a, b in within_pairs]))
                    if within_pairs
                    else np.nan
                ),
                "cross_disagree": (
                    float(np.mean([a != b for a, b in cross_pairs]))
                    if cross_pairs
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def position_instability(
    df: pd.DataFrame, n_boot: int = 2000, seed: int = 0, ci: float = 95.0
) -> dict:
    """Excess disagreement attributable to presentation order, for humans.

    Reported two ways:

    ``paired``
        Restricted to units that supply both a within-order and a cross-order
        comparison, so the two rates are measured on the same questions and unit
        difficulty cancels out. This is the defensible estimate.
    ``unpaired``
        Pools all available units for each rate separately. Larger n, but the two
        rates come from partly different questions, so a difference could reflect
        which questions happened to land in which pool.

    The bootstrap resamples units.
    """
    dec = disagreement_decomposition(df)
    paired = dec.dropna(subset=["within_disagree", "cross_disagree"])

    def _excess(frame: pd.DataFrame) -> float:
        return float(frame["cross_disagree"].mean() - frame["within_disagree"].mean())

    point = _excess(paired) if len(paired) else float("nan")

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    idx = np.arange(len(paired))
    for b in range(n_boot):
        pick = rng.choice(idx, size=len(idx), replace=True)
        boots[b] = _excess(paired.iloc[pick])

    lo = float(np.percentile(boots, (100 - ci) / 2)) if len(paired) else float("nan")
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2)) if len(paired) else float("nan")

    within_all = dec["within_disagree"].dropna()
    cross_all = dec["cross_disagree"].dropna()

    return {
        "paired": {
            "n_units": int(len(paired)),
            "within_disagree": float(paired["within_disagree"].mean()),
            "cross_disagree": float(paired["cross_disagree"].mean()),
            "excess_from_order": point,
            "ci_low": lo,
            "ci_high": hi,
            "ci_level": ci,
            "excludes_zero": bool(lo > 0 or hi < 0),
        },
        "unpaired": {
            "n_units_within": int(len(within_all)),
            "n_units_cross": int(len(cross_all)),
            "within_disagree": float(within_all.mean()),
            "cross_disagree": float(cross_all.mean()),
            "excess_from_order": float(cross_all.mean() - within_all.mean()),
        },
        "n_boot": n_boot,
    }


def slot_balance(df: pd.DataFrame, source: str = "human") -> dict:
    """How evenly each model is distributed across the two presentation slots.

    A first-position win rate is only interpretable when this is balanced. In
    MT-Bench's ``gpt4_pair`` split it is not: models are assigned to slots
    systematically, so the answer shown first is usually the weaker one. Reading
    a low first-position win rate as position bias there would be measuring the
    experiment's design rather than the judge.

    ``max_imbalance`` is the largest deviation from an even split across models;
    0 is perfectly balanced and 0.5 means some model never moves.
    """
    sub = df[df["source"] == source]
    counts: dict = defaultdict(lambda: [0, 0])
    for ma, mb in zip(sub["model_a"], sub["model_b"]):
        counts[ma][0] += 1
        counts[mb][1] += 1

    per_model = {}
    worst = 0.0
    for m, (a, b) in counts.items():
        total = a + b
        frac_first = a / total if total else float("nan")
        per_model[m] = {"slot_a": a, "slot_b": b, "frac_first": frac_first}
        worst = max(worst, abs(frac_first - 0.5))

    return {
        "source": source,
        "per_model": per_model,
        "max_imbalance": float(worst),
        "balanced": bool(worst < 0.05),
    }


def first_position_advantage(
    df: pd.DataFrame,
    source: str = "human",
    balanced_only: bool = True,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 95.0,
) -> dict:
    """How often the answer shown *first* is picked as the winner.

    Ties are excluded, since they express no positional preference.

    With ``balanced_only``, only units observed in both presentation orders are
    counted, and each unit is weighted equally across its two orders. That
    balance is what makes 50% the correct null: whatever genuine quality gap
    exists between the two answers pushes the first-position win rate up in one
    order and down by the same amount in the other, so it cancels. Without it,
    any deviation from 50% is confounded with which model happened to be placed
    first more often.
    """
    sub = df[df["source"] == source]

    by_unit: dict = defaultdict(lambda: defaultdict(list))
    for unit, ma, mb, w in zip(
        sub["unit"], sub["model_a"], sub["model_b"], sub["winner"]
    ):
        if w in (TIE, TIE_INCONSISTENT):
            continue
        by_unit[unit][(ma, mb)].append(w == ma)  # did the first-shown answer win?

    unit_rates = []
    for unit, by_order in by_unit.items():
        if balanced_only and len(by_order) != 2:
            continue
        # Average within each order first, then across orders, so a unit judged
        # many times in one order does not dominate its own estimate.
        per_order = [float(np.mean(v)) for v in by_order.values() if v]
        if not per_order:
            continue
        unit_rates.append(float(np.mean(per_order)))

    if not unit_rates:
        return {"n_units": 0}

    arr = np.array(unit_rates, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        boots[b] = float(np.mean(rng.choice(arr, size=arr.size, replace=True)))

    lo = float(np.percentile(boots, (100 - ci) / 2))
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2))
    rate = float(arr.mean())

    out = {
        "source": source,
        "balanced_only": balanced_only,
        "n_units": int(arr.size),
        "first_position_win_rate": rate,
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        # 0.5 is the null only under balance; see the docstring.
        "excludes_half": bool(lo > 0.5 or hi < 0.5),
    }

    if not balanced_only:
        # Without per-unit balancing, slot assignment has to be checked
        # explicitly, or a systematic design gets reported as judge behaviour.
        bal = slot_balance(df, source=source)
        out["slot_balance_max_imbalance"] = bal["max_imbalance"]
        out["confounded"] = not bal["balanced"]
        if out["confounded"]:
            out["warning"] = (
                "Slot assignment is systematic (max imbalance "
                f"{bal['max_imbalance']:.2f}), so this rate reflects which models "
                "were placed first, not position bias. Not interpretable."
            )

    return out


def judge_order_rows(records: list[dict]) -> pd.DataFrame:
    """Per-item within-order and cross-order disagreement for a live judge.

    Exposed separately from :func:`judge_order_decomposition` so that two models
    judged on the same items can be compared item by item. Comparing only their
    summary numbers would leave no way to attach an interval to the difference.
    """
    rows = []
    for rec in records:
        same = [v for v in rec.get("same_order", []) if v is not None]
        flip = [v for v in rec.get("flipped", []) if v is not None]

        within_pairs = list(combinations(same, 2)) + list(combinations(flip, 2))
        cross_pairs = list(product(same, flip))

        rows.append(
            {
                "item": rec.get("item_id"),
                "n_within_pairs": len(within_pairs),
                "n_cross_pairs": len(cross_pairs),
                "within_disagree": (
                    float(np.mean([a != b for a, b in within_pairs]))
                    if within_pairs else np.nan
                ),
                "cross_disagree": (
                    float(np.mean([a != b for a, b in cross_pairs]))
                    if cross_pairs else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def judge_order_decomposition(
    records: list[dict], n_boot: int = 2000, seed: int = 0, ci: float = 95.0
) -> dict:
    """Split a live judge's instability into sampling noise and position effect.

    Applies to the judge exactly the decomposition used for humans in
    :func:`position_instability`, which is what finally makes the two comparable.

    Each record needs ``same_order`` and ``flipped``: lists of verdicts already
    resolved to model names, obtained by asking the judge the identical question
    repeatedly in each presentation order.

    ``within`` pairs two verdicts made under the same order, so any disagreement
    is pure sampling noise. ``cross`` pairs verdicts made under opposite orders,
    capturing noise plus any position effect. The difference is the position
    effect, on the same footing as the human estimate.

    Verdicts of ``None`` (unparseable replies) are dropped rather than counted as
    disagreements, since an unparsed reply is a measurement failure and not
    evidence that the judge changed its mind.
    """
    dec = judge_order_rows(records)
    paired = dec.dropna(subset=["within_disagree", "cross_disagree"])

    def _excess(frame: pd.DataFrame) -> float:
        return float(frame["cross_disagree"].mean() - frame["within_disagree"].mean())

    if paired.empty:
        return {"n_items": 0}

    point = _excess(paired)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(paired))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        boots[b] = _excess(paired.iloc[rng.choice(idx, size=idx.size, replace=True)])

    lo = float(np.percentile(boots, (100 - ci) / 2))
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2))

    return {
        "n_items": int(len(paired)),
        "within_disagree": float(paired["within_disagree"].mean()),
        "cross_disagree": float(paired["cross_disagree"].mean()),
        "excess_from_order": point,
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n_boot": n_boot,
    }


def judge_self_inconsistency(df: pd.DataFrame, source: str = "gpt4_pair") -> dict:
    """Rate at which the judge contradicted itself across presentation orders.

    This uses the ``tie (inconsistent)`` label the MT-Bench authors assigned when
    running the judge in both orders produced conflicting winners.

    It is a *lower bound* on order sensitivity: a judge that flips from "A wins"
    to "tie" is affected by order but is not marked inconsistent here.

    It is also **not** directly comparable to the human numbers from
    :func:`position_instability`. This is one judge contradicting itself; the
    human figure is different people who saw different orders, which is why that
    function nets out within-order noise. Comparing the two raw rates would
    overstate human instability.
    """
    sub = df[df["source"] == source]
    n = len(sub)
    flips = int((sub["winner"] == TIE_INCONSISTENT).sum())
    return {
        "source": source,
        "n_judgments": n,
        "n_self_contradictory": flips,
        "self_inconsistency_rate": flips / n if n else float("nan"),
        "is_lower_bound": True,
        "comparable_to_human_rate": False,
    }
