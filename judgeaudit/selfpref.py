"""Does a judge favour outputs from its own model family?

The naive test — count how often GPT-4-as-judge picks GPT-4's answer — cannot
work. GPT-4 may simply be the strongest model in the pool, and a judge that
correctly says so is not biased.

Human verdicts over the same comparisons supply the fix. Whatever genuine quality
advantage a model has shows up in *both* the judge's win rate and the humans', so
subtracting one from the other cancels it. What remains is how much more (or
less) often the judge picks that model than people do. A judge with no family
preference should show the same excess for its relatives as for strangers.

Only comparisons where both sides named a winner are used. Keeping ties would
make the two rates answer different questions, since judge and humans tie at
different rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import TIE, TIE_INCONSISTENT

#: Models in MT-Bench that share a family with the GPT-4 judge.
OPENAI_FAMILY = frozenset({"gpt-4", "gpt-3.5-turbo"})


def _decided(verdict: str) -> bool:
    return verdict not in (TIE, TIE_INCONSISTENT)


def paired_units(df: pd.DataFrame, human_majority: pd.DataFrame,
                 source: str = "gpt4_pair") -> pd.DataFrame:
    """Units where the judge and the human majority both named a winner."""
    judged = df[df["source"] == source][["unit", "pair", "winner"]].drop_duplicates("unit")
    merged = judged.merge(human_majority[["unit", "human_verdict"]], on="unit")
    merged = merged[
        merged["winner"].map(_decided) & merged["human_verdict"].map(_decided)
    ]
    return merged.rename(columns={"winner": "judge_verdict"})


def per_model_excess(units: pd.DataFrame) -> pd.DataFrame:
    """How much more often the judge picks each model than humans do."""
    rows = []
    models = sorted({m for pair in units["pair"] for m in pair})
    for model in models:
        involved = units[units["pair"].map(lambda p: model in p)]
        if involved.empty:
            continue
        judge_rate = float((involved["judge_verdict"] == model).mean())
        human_rate = float((involved["human_verdict"] == model).mean())
        rows.append({
            "model": model,
            "n_comparisons": int(len(involved)),
            "judge_win_rate": judge_rate,
            "human_win_rate": human_rate,
            "excess": judge_rate - human_rate,
            "same_family_as_judge": model in OPENAI_FAMILY,
        })
    return pd.DataFrame(rows).sort_values("excess", ascending=False)


def family_gap(units: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
               ci: float = 95.0) -> dict:
    """Excess for the judge's own family minus excess for everyone else.

    Resampling is over comparisons. A positive interval excluding zero would mean
    the judge favours its relatives beyond what their quality earns them with
    human raters.
    """
    if units.empty:
        return {"n_comparisons": 0}

    def gap(sample: pd.DataFrame) -> float:
        table = per_model_excess(sample)
        if table.empty:
            return float("nan")
        fam = table[table["same_family_as_judge"]]["excess"]
        other = table[~table["same_family_as_judge"]]["excess"]
        if fam.empty or other.empty:
            return float("nan")
        return float(fam.mean() - other.mean())

    rng = np.random.default_rng(seed)
    idx = np.arange(len(units))
    boots = np.array([
        gap(units.iloc[rng.choice(idx, idx.size, replace=True)])
        for _ in range(n_boot)
    ])
    valid = boots[~np.isnan(boots)]
    if valid.size == 0:
        return {"n_comparisons": int(len(units)), "degenerate": True}

    lo = float(np.percentile(valid, (100 - ci) / 2))
    hi = float(np.percentile(valid, 100 - (100 - ci) / 2))
    return {
        "n_comparisons": int(len(units)),
        "family_gap": gap(units),
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        "n_valid_boot": int(valid.size),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def polarization_check(table: pd.DataFrame) -> dict:
    """Is the excess just a function of how strong the model is?

    A judge that is simply more decisive than people — pushing strong models
    higher and weak ones lower — produces a positive excess for whichever model
    happens to be best. If the judge is itself that model, self-preference and
    plain polarization are indistinguishable.

    Reported as the rank correlation between each model's excess and its human
    win rate, which stands in for quality. A strong positive correlation means
    the self-preference reading is not identified by this data.
    """
    if len(table) < 3:
        return {"n_models": int(len(table))}
    rho, pval = spearmanr(table["human_win_rate"], table["excess"])
    return {
        "n_models": int(len(table)),
        "spearman_rho": float(rho),
        "p_value": float(pval),
        # Deliberately conservative: the point is to flag the confound, not to
        # clear it. Anything but a weak correlation makes attribution unsafe.
        "excess_tracks_quality": bool(abs(rho) >= 0.6),
    }


def self_vs_others(units: pd.DataFrame, judge_model: str = "gpt-4",
                   n_boot: int = 2000, seed: int = 0, ci: float = 95.0) -> dict:
    """The judge's own excess minus the mean excess of every other model.

    Sharper than :func:`family_gap`, which averages the judge together with its
    relatives and is diluted when they behave differently.
    """
    if units.empty:
        return {"n_comparisons": 0}

    def gap(sample: pd.DataFrame) -> float:
        table = per_model_excess(sample)
        mine = table[table["model"] == judge_model]["excess"]
        others = table[table["model"] != judge_model]["excess"]
        if mine.empty or others.empty:
            return float("nan")
        return float(mine.iloc[0] - others.mean())

    rng = np.random.default_rng(seed)
    idx = np.arange(len(units))
    boots = np.array([
        gap(units.iloc[rng.choice(idx, idx.size, replace=True)]) for _ in range(n_boot)
    ])
    valid = boots[~np.isnan(boots)]
    if valid.size == 0:
        return {"n_comparisons": int(len(units)), "degenerate": True}
    lo = float(np.percentile(valid, (100 - ci) / 2))
    hi = float(np.percentile(valid, 100 - (100 - ci) / 2))
    return {
        "judge_model": judge_model,
        "n_comparisons": int(len(units)),
        "self_gap": gap(units),
        "ci_low": lo,
        "ci_high": hi,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }
