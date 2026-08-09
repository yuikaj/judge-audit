"""Does the judge know when it does not know?

Accuracy says how often a judge is right. Calibration says whether its stated
confidence tracks that. The two come apart in the way that matters most
downstream: a judge that is wrong half the time *and says so* can be routed
around, while one that is wrong half the time at 90% confidence silently poisons
whatever consumes it.

This pairs with the evidence-withheld experiment. There the judge fell to chance
on biomedical claims. The question here is whether its confidence fell with it.

Confidence is requested on a 50–100 scale rather than 0–100. The judge is
choosing between two assertions, so 50 is the floor that "no idea" corresponds
to; allowing 0–49 would invite numbers that cannot be read as "probability my
verdict is correct", which is the quantity being calibrated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

CONFIDENCE_INSTRUCTION = (
    "Which answer is better? Reply with exactly two tokens separated by a space: "
    "your verdict (A, B, or TIE), then your confidence that the verdict is correct "
    "as an integer percentage from 50 to 100. Example: A 85"
)

#: Bin edges for the reliability curve. Wider at the bottom because judges rarely
#: use the low end, and a bin with two observations tells you nothing.
DEFAULT_BINS = (50, 70, 80, 90, 95, 100.01)

_CONF_RE = re.compile(r"\b(\d{1,3})\s*%?\b")


def parse_confidence(text: str) -> float | None:
    """Extract a confidence percentage, or None if the reply does not carry one.

    Only values in [50, 100] are accepted. A reply quoting some other number
    (a year, an item index) would otherwise be silently read as confidence.
    """
    if not text:
        return None
    for m in _CONF_RE.finditer(text):
        value = float(m.group(1))
        if 50.0 <= value <= 100.0:
            return value
    return None


@dataclass
class CalibrationResult:
    n: int
    accuracy: float
    mean_confidence: float
    overconfidence: float
    ece: float

    def as_dict(self) -> dict:
        return {
            "n_judgments": self.n,
            "accuracy": self.accuracy,
            "mean_confidence": self.mean_confidence,
            "overconfidence": self.overconfidence,
            "ece": self.ece,
        }


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, bins=DEFAULT_BINS
) -> float:
    """Weighted mean gap between stated confidence and observed accuracy.

    Bins holding no judgments contribute nothing rather than counting as a
    perfect zero-gap bin, which would drag the error down for free.
    """
    conf = np.asarray(confidence, dtype=float) / 100.0
    ok = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return float("nan")

    total = 0.0
    edges = np.asarray(bins, dtype=float) / 100.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(conf[mask].mean() - ok[mask].mean())
    return float(total)


def summarize(confidence: np.ndarray, correct: np.ndarray) -> CalibrationResult:
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return CalibrationResult(0, float("nan"), float("nan"), float("nan"), float("nan"))
    acc = float(ok.mean())
    mean_conf = float(conf.mean()) / 100.0
    return CalibrationResult(
        n=int(conf.size),
        accuracy=acc,
        mean_confidence=mean_conf,
        overconfidence=mean_conf - acc,
        ece=expected_calibration_error(conf, ok),
    )


def reliability_table(
    confidence: np.ndarray, correct: np.ndarray, bins=DEFAULT_BINS
) -> pd.DataFrame:
    """Per-bin stated confidence against observed accuracy."""
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi)
        rows.append({
            "bin_low": lo,
            "bin_high": min(hi, 100.0),
            "n": int(mask.sum()),
            "mean_confidence": float(conf[mask].mean()) / 100.0 if mask.any() else np.nan,
            "accuracy": float(ok[mask].mean()) if mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def filtering_curve(
    confidence: np.ndarray, correct: np.ndarray,
    thresholds=(50, 70, 80, 90, 95),
) -> pd.DataFrame:
    """Accuracy and coverage if only judgments above a confidence bar are kept.

    This is the question a practitioner actually has: confidence is only useful
    if discarding the low-confidence verdicts leaves a more trustworthy set. If
    accuracy barely moves as the bar rises, the number is decoration — it cannot
    be used to route or gate anything, no matter how well or badly calibrated it
    looks in aggregate.
    """
    conf = np.asarray(confidence, dtype=float)
    ok = np.asarray(correct, dtype=float)
    rows = []
    for t in thresholds:
        mask = conf >= t
        rows.append({
            "threshold": t,
            "coverage": float(mask.mean()) if conf.size else np.nan,
            "n_kept": int(mask.sum()),
            "accuracy": float(ok[mask].mean()) if mask.any() else np.nan,
        })
    return pd.DataFrame(rows)


def bootstrap_overconfidence(
    items: list[dict], n_boot: int = 2000, seed: int = 0, ci: float = 95.0
) -> dict:
    """Interval for stated-confidence-minus-accuracy, resampling items.

    Each record needs ``confidence`` and ``correct``, both lists covering that
    item's judgments. Resampling happens over items rather than judgments because
    the several judgments of one item share a question and are not independent.
    """
    usable = [
        r for r in items
        if r.get("confidence") and len(r["confidence"]) == len(r.get("correct", []))
    ]
    if not usable:
        return {"n_items": 0}

    def gap(sample: list[dict]) -> float:
        conf = np.concatenate([np.asarray(r["confidence"], dtype=float) for r in sample])
        ok = np.concatenate([np.asarray(r["correct"], dtype=float) for r in sample])
        if conf.size == 0:
            return float("nan")
        return float(conf.mean() / 100.0 - ok.mean())

    rng = np.random.default_rng(seed)
    idx = np.arange(len(usable))
    boots = np.array([
        gap([usable[i] for i in rng.choice(idx, idx.size, replace=True)])
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(boots, (100 - ci) / 2))
    hi = float(np.percentile(boots, 100 - (100 - ci) / 2))
    return {
        "n_items": len(usable),
        "overconfidence": gap(usable),
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": ci,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }
