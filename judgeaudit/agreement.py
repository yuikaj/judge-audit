"""How well does a judge agree with humans, and what is the attainable ceiling?

A judge's agreement with human labels is meaningless in isolation. Human
annotators disagree with *each other* on subjective preference tasks, which caps
how well any judge can possibly score. Every agreement number this module
produces is therefore reported next to the human-human agreement measured on the
same units, so a judge can be described as approaching or falling short of the
ceiling rather than of a fictional 100%.

Raw agreement rates are also reported alongside chance-corrected ones. With
three outcomes and a heavy tie class, a judge that never says "tie" can post a
respectable-looking raw rate while carrying almost no information.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .data import TIE, TIE_INCONSISTENT


@dataclass
class AgreementResult:
    """Agreement between two verdict sequences over the same units."""

    n: int
    raw_agreement: float
    cohen_kappa: float
    label: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _score(a: Sequence[str], b: Sequence[str], label: str = "") -> AgreementResult:
    a, b = list(a), list(b)
    if not a:
        return AgreementResult(n=0, raw_agreement=float("nan"),
                               cohen_kappa=float("nan"), label=label)
    raw = float(np.mean([x == y for x, y in zip(a, b)]))
    # A constant sequence makes kappa undefined (zero expected variance);
    # sklearn returns nan there, which is the honest answer. The warning it
    # emits is expected rather than informative, so it is silenced here while
    # the nan itself is deliberately propagated.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(invalid="ignore", divide="ignore"):
            kappa = float(cohen_kappa_score(a, b))
    return AgreementResult(n=len(a), raw_agreement=raw, cohen_kappa=kappa, label=label)


def collapse_inconsistent(verdicts: Sequence[str]) -> list[str]:
    """Fold the authors' inconsistency marker into an ordinary tie.

    Use when comparing against humans, who were never given the chance to be
    marked inconsistent. Keeping the marker separate would penalise the judge for
    a label the other side could not produce.
    """
    return [TIE if v == TIE_INCONSISTENT else v for v in verdicts]


def judge_vs_human(
    df: pd.DataFrame,
    human_majority: pd.DataFrame,
    source: str = "gpt4_pair",
    drop_inconsistent: bool = False,
) -> AgreementResult:
    """Agreement between a judge and the human majority verdict per unit.

    ``drop_inconsistent`` excludes units where the judge contradicted itself
    across presentation orders, isolating agreement on the units where the judge
    was at least self-consistent.
    """
    judged = df[df["source"] == source][["unit", "winner"]]
    merged = judged.merge(human_majority[["unit", "human_verdict"]], on="unit")

    if drop_inconsistent:
        merged = merged[merged["winner"] != TIE_INCONSISTENT]

    judge_v = collapse_inconsistent(merged["winner"])
    return _score(judge_v, merged["human_verdict"], label=f"{source} vs human majority")


def human_ceiling(df: pd.DataFrame, min_shared: int = 20) -> pd.DataFrame:
    """Pairwise agreement among human annotators who co-labelled enough units.

    Each row is one pair of annotators. The distribution of these values is the
    ceiling: a judge cannot meaningfully be asked to agree with "humans" better
    than humans agree with one another.
    """
    human = df[df["source"] == "human"]

    by_annotator: dict[str, dict] = {}
    for judge_id, grp in human.groupby("judge"):
        # A single annotator may label the same unit more than once; keep the
        # first so each annotator contributes one verdict per unit.
        by_annotator[judge_id] = dict(
            zip(grp["unit"], grp["winner"])
        )

    rows = []
    for j1, j2 in combinations(sorted(by_annotator), 2):
        m1, m2 = by_annotator[j1], by_annotator[j2]
        shared = set(m1) & set(m2)
        if len(shared) < min_shared:
            continue
        shared_l = sorted(shared)
        res = _score([m1[u] for u in shared_l], [m2[u] for u in shared_l])
        rows.append(
            {
                "annotator_a": j1,
                "annotator_b": j2,
                "n_shared": res.n,
                "raw_agreement": res.raw_agreement,
                "cohen_kappa": res.cohen_kappa,
            }
        )

    return pd.DataFrame(rows).sort_values("n_shared", ascending=False)


def human_loo_ceiling(df: pd.DataFrame) -> AgreementResult:
    """Leave-one-out ceiling: one human against the consensus of the others.

    This is the ceiling that is actually comparable to :func:`judge_vs_human`.
    Scoring a judge against a *majority* verdict while scoring humans against
    each other *individually* flatters the judge, because a majority vote is
    smoothed by aggregation and any single annotator is not. Here each human is
    scored the same way the judge is: against a consensus they did not
    contribute to.

    Only units with at least two annotators can contribute. Where the remaining
    annotators split evenly, the consensus is undefined and the unit is skipped
    for that held-out annotator rather than being forced to a tie.
    """
    human = df[df["source"] == "human"]

    held_out: list[str] = []
    consensus: list[str] = []

    for _unit, grp in human.groupby("unit"):
        verdicts = list(grp["winner"])
        if len(verdicts) < 2:
            continue
        for i, mine in enumerate(verdicts):
            rest = verdicts[:i] + verdicts[i + 1:]
            counts: dict[str, int] = {}
            for v in rest:
                counts[v] = counts.get(v, 0) + 1
            top = max(counts.values())
            leaders = [k for k, v in counts.items() if v == top]
            if len(leaders) != 1:
                continue  # no consensus to compare against
            held_out.append(mine)
            consensus.append(leaders[0])

    return _score(held_out, consensus, label="human (leave-one-out) vs peer consensus")


def loo_records(df: pd.DataFrame, source: str = "gpt4_pair") -> pd.DataFrame:
    """Build matched (human, judge, consensus) triples for leave-one-out scoring.

    One row per held-out annotator. ``unit`` is retained because these rows are
    *not* independent: the same question contributes one row per annotator, so
    any resampling must be done at the unit level.
    """
    human = df[df["source"] == "human"]
    judge_by_unit = dict(
        zip(df[df["source"] == source]["unit"], df[df["source"] == source]["winner"])
    )

    rows = []
    for unit, grp in human.groupby("unit"):
        if unit not in judge_by_unit:
            continue
        verdicts = list(grp["winner"])
        if len(verdicts) < 2:
            continue
        jv = judge_by_unit[unit]
        for i, mine in enumerate(verdicts):
            rest = verdicts[:i] + verdicts[i + 1:]
            counts: dict[str, int] = {}
            for v in rest:
                counts[v] = counts.get(v, 0) + 1
            top = max(counts.values())
            leaders = [k for k, v in counts.items() if v == top]
            if len(leaders) != 1:
                continue
            rows.append(
                {
                    "unit": unit,
                    "human": mine,
                    "judge": jv,
                    "consensus": leaders[0],
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["judge"] = collapse_inconsistent(out["judge"])
    return out


def loo_showdown(df: pd.DataFrame, source: str = "gpt4_pair") -> dict:
    """Score judge and humans against *identical* consensus labels.

    :func:`human_loo_ceiling` still leaves a subtle asymmetry: the held-out human
    is compared against a consensus of ``n-1`` annotators while the judge is
    compared against a consensus of all ``n``. The judge therefore faces a
    quieter target. Here both are evaluated against exactly the same
    leave-one-out consensus labels, on exactly the same units, so the only thing
    that differs between the two scores is who produced the verdict.

    Returns both results plus their difference in kappa. A positive
    ``kappa_gap`` means the judge tracks human consensus more closely than a
    human does. Interpret the gap only alongside
    :func:`bootstrap_gap`; the point estimate alone cannot tell you whether a
    small difference is real.
    """
    rec = loo_records(df, source=source)
    h = _score(rec["human"], rec["consensus"], label="human vs peer consensus (matched)")
    j = _score(rec["judge"], rec["consensus"], label=f"{source} vs same consensus")
    return {
        "human": h.as_dict(),
        "judge": j.as_dict(),
        "kappa_gap": j.cohen_kappa - h.cohen_kappa,
        "raw_gap": j.raw_agreement - h.raw_agreement,
    }


def bootstrap_gap(
    df: pd.DataFrame,
    source: str = "gpt4_pair",
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 95.0,
) -> dict:
    """Cluster bootstrap for the judge-minus-human kappa gap.

    Resampling is done over *units*, not rows. Rows sharing a unit are correlated
    by construction (same question, same pair of answers), and resampling rows
    independently would understate the interval, which is exactly the kind of
    error this project exists to catch.

    The returned interval is percentile-based. If it straddles zero, the honest
    reading is that this data cannot separate the judge from a human annotator.
    """
    rec = loo_records(df, source=source)
    if rec.empty:
        return {"n_boot": 0}

    # Keep unit keys in a plain list: they are tuples, and numpy would helpfully
    # unpack them into a 2-D array instead of treating each as one label.
    groups = [g for _, g in rec.groupby("unit")]
    units = list(range(len(groups)))
    rng = np.random.default_rng(seed)

    gaps = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        picked = rng.choice(len(units), size=len(units), replace=True)
        sample = pd.concat([groups[i] for i in picked], ignore_index=True)
        hk = _score(sample["human"], sample["consensus"]).cohen_kappa
        jk = _score(sample["judge"], sample["consensus"]).cohen_kappa
        gaps[b] = jk - hk

    # Kappa is undefined whenever a resample degenerates to a single label, and
    # those come back as nan. Silently percentile-ing over them would yield a nan
    # interval, and `nan > 0` is False, so a gap that could not be estimated at
    # all would be reported as "not significant" -- indistinguishable from a
    # real null result. Count the usable resamples and say so explicitly.
    valid = gaps[~np.isnan(gaps)]
    n_valid = int(valid.size)
    degenerate = n_valid < max(1, n_boot // 2)

    if n_valid == 0:
        lo = hi = float("nan")
    else:
        lo = float(np.percentile(valid, (100 - ci) / 2))
        hi = float(np.percentile(valid, 100 - (100 - ci) / 2))

    point = loo_showdown(df, source=source)["kappa_gap"]
    resolved = bool(n_valid > 0 and not degenerate and (lo > 0 or hi < 0))
    return {
        "kappa_gap": point,
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        "n_boot": n_boot,
        "n_valid_boot": n_valid,
        "n_units": int(len(units)),
        "degenerate": bool(degenerate),
        "excludes_zero": resolved,
    }


def summarize_ceiling(ceiling: pd.DataFrame) -> dict:
    """Reduce the annotator-pair table to headline ceiling numbers.

    Weighted by shared-unit count so that pairs who co-labelled a handful of
    items do not swing the estimate.
    """
    if ceiling.empty:
        return {"n_pairs": 0}

    w = ceiling["n_shared"].to_numpy(dtype=float)
    kappa = ceiling["cohen_kappa"].to_numpy(dtype=float)
    raw = ceiling["raw_agreement"].to_numpy(dtype=float)
    ok = ~np.isnan(kappa)

    return {
        "n_pairs": int(len(ceiling)),
        "median_raw_agreement": float(np.median(raw)),
        "weighted_mean_raw_agreement": float(np.average(raw, weights=w)),
        "median_cohen_kappa": float(np.nanmedian(kappa)),
        "weighted_mean_cohen_kappa": (
            float(np.average(kappa[ok], weights=w[ok])) if ok.any() else float("nan")
        ),
    }
