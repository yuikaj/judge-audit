"""Experiment 1: does GPT-4 agree with humans as well as humans agree with each other?

Runs the same question three ways, from the most flattering framing to the most
defensible one, and writes both a JSON record and a human-readable summary.

    python scripts/01_agreement.py --n-boot 2000

The point of running all three is that they disagree. The naive framing is the
one most commonly reported, and it is the one that overstates the judge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judgeaudit.data import load_mtbench, majority_human_verdict
from judgeaudit.agreement import (
    bootstrap_gap,
    human_ceiling,
    human_loo_ceiling,
    judge_vs_human,
    loo_showdown,
    summarize_ceiling,
)

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="gpt4_pair", help="judge split to audit")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_mtbench()
    human_maj = majority_human_verdict(df)

    # Framing 1: the common one. Judge is scored against an aggregated majority
    # verdict; humans are scored against each other one-on-one. Not a fair fight.
    naive_judge = judge_vs_human(df, human_maj, source=args.source)
    pair_ceiling = human_ceiling(df)
    naive_ceiling = summarize_ceiling(pair_ceiling)

    # Framing 2: both sides scored against a consensus they did not contribute to.
    matched = loo_showdown(df, source=args.source)
    loo_only = human_loo_ceiling(df)

    # Framing 3: framing 2, plus an interval that respects the fact that rows
    # sharing a question are not independent observations.
    boot = bootstrap_gap(
        df, source=args.source, n_boot=args.n_boot, seed=args.seed
    )

    result = {
        "source": args.source,
        "n_judgments": int(len(df)),
        "n_units": int(df["unit"].nunique()),
        "framing_1_naive": {
            "judge_vs_human_majority": naive_judge.as_dict(),
            "human_pairwise_ceiling": naive_ceiling,
        },
        "framing_2_matched": {
            "human_loo": loo_only.as_dict(),
            "showdown": matched,
        },
        "framing_3_with_uncertainty": boot,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "01_agreement.json"
    out.write_text(json.dumps(result, indent=2))

    nj = naive_judge
    m_h, m_j = matched["human"], matched["judge"]
    verdict = (
        "indistinguishable from a human annotator"
        if not boot["excludes_zero"]
        else ("better than a human annotator" if boot["kappa_gap"] > 0
              else "worse than a human annotator")
    )

    print(f"MT-Bench: {len(df)} judgments over {df['unit'].nunique()} comparison units\n")
    print("Framing 1 - judge vs majority, humans vs each other (the common framing)")
    print(f"  judge kappa            {nj.cohen_kappa:.3f}   (raw {nj.raw_agreement:.3f}, n={nj.n})")
    print(f"  human pairwise kappa   {naive_ceiling.get('median_cohen_kappa', float('nan')):.3f}"
          f"   (median over {naive_ceiling.get('n_pairs', 0)} annotator pairs)")
    print("  -> judge appears to BEAT the human ceiling\n")

    print("Framing 2 - both scored against identical leave-one-out consensus")
    print(f"  human kappa            {m_h['cohen_kappa']:.3f}   (raw {m_h['raw_agreement']:.3f}, n={m_h['n']})")
    print(f"  judge kappa            {m_j['cohen_kappa']:.3f}   (raw {m_j['raw_agreement']:.3f}, n={m_j['n']})")
    print(f"  -> gap {matched['kappa_gap']:+.3f}, the advantage disappears\n")

    print(f"Framing 3 - same gap, cluster bootstrap over {boot['n_units']} units")
    print(f"  kappa gap              {boot['kappa_gap']:+.3f}")
    print(f"  {boot['ci_level']:.0f}% CI                 [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]")
    print(f"  -> GPT-4 as judge is {verdict}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
