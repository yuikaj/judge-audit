"""Experiment 9: does the judge favour its own model family?

Counting how often GPT-4-as-judge picks GPT-4's answer proves nothing — GPT-4 may
simply be the best model in the pool. Human verdicts over the same comparisons
remove that: a real quality advantage raises both win rates, so the difference
between them isolates the judge's preference.

    python scripts/09_self_preference.py

Free. Uses only the judgments already in MT-Bench.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judgeaudit.data import load_mtbench, majority_human_verdict
from judgeaudit.selfpref import (
    OPENAI_FAMILY,
    family_gap,
    paired_units,
    per_model_excess,
    polarization_check,
    self_vs_others,
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_mtbench()
    units = paired_units(df, majority_human_verdict(df))
    table = per_model_excess(units)
    gap = family_gap(units, n_boot=args.n_boot, seed=args.seed)
    self_gap = self_vs_others(units, n_boot=args.n_boot, seed=args.seed)
    polarization = polarization_check(table)

    result = {
        "config": {"judge": "gpt4_pair", "family": sorted(OPENAI_FAMILY),
                   "n_comparisons": int(len(units)), "seed": args.seed},
        "per_model": table.to_dict("records"),
        "family_gap": gap,
        "self_vs_others": self_gap,
        "polarization": polarization,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "09_self_preference.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"GPT-4 as judge, {len(units)} comparisons where both sides named a winner\n")
    print(f"  {'model':22s} {'judge':>7s} {'human':>7s} {'excess':>8s}   n")
    for r in table.to_dict("records"):
        mark = " *" if r["same_family_as_judge"] else "  "
        print(f"  {r['model']:22s} {r['judge_win_rate']:7.3f} {r['human_win_rate']:7.3f} "
              f"{r['excess']:+8.3f}  {r['n_comparisons']:4d}{mark}")
    print("\n  * same family as the judge")

    if gap.get("n_comparisons") and "family_gap" in gap:
        print(f"\n  own family minus others   {gap['family_gap']:+.3f}"
              f"   95% CI [{gap['ci_low']:+.3f}, {gap['ci_high']:+.3f}]")
    if "self_gap" in self_gap:
        print(f"  judge itself minus others {self_gap['self_gap']:+.3f}"
              f"   95% CI [{self_gap['ci_low']:+.3f}, {self_gap['ci_high']:+.3f}]")

    print(f"\n  CONFOUND CHECK: excess vs model quality, Spearman rho "
          f"{polarization['spearman_rho']:+.3f} (p={polarization['p_value']:.3f})")
    if polarization["excess_tracks_quality"]:
        print("  -> excess tracks how strong the model is. The judge is the strongest")
        print("     model in the pool, so SELF-PREFERENCE AND POLARIZATION ARE NOT")
        print("     SEPARABLE here. Reported as unidentified, not as self-preference.")
    else:
        print("  -> excess does not track quality; the self-preference reading holds")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
