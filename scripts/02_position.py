"""Experiment 2: does presentation order change the verdict?

    python scripts/02_position.py --n-boot 2000

Reports human order sensitivity (measured against the annotators' own baseline
noise), the judge's self-contradiction rate, and a demonstration of what the same
metric returns when the slot-assignment confound is left uncorrected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judgeaudit.data import load_mtbench
from judgeaudit.position import (
    first_position_advantage,
    judge_self_inconsistency,
    position_instability,
    slot_balance,
)

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_mtbench()

    instability = position_instability(df, n_boot=args.n_boot, seed=args.seed)
    direction = first_position_advantage(
        df, source="human", balanced_only=True, n_boot=args.n_boot, seed=args.seed
    )
    judge = judge_self_inconsistency(df)
    balance = {s: slot_balance(df, s) for s in ("human", "gpt4_pair")}
    naive = first_position_advantage(
        df, source="gpt4_pair", balanced_only=False, n_boot=args.n_boot, seed=args.seed
    )

    result = {
        "human_order_instability": instability,
        "human_first_position_advantage": direction,
        "judge_self_inconsistency": judge,
        "slot_balance": balance,
        "confounded_demo": naive,
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "02_position.json"
    out.write_text(json.dumps(result, indent=2))

    p = instability["paired"]
    print("HUMANS - is the verdict sensitive to presentation order?\n")
    print(f"  disagreement within one order   {p['within_disagree']:.3f}   (annotator noise)")
    print(f"  disagreement across orders      {p['cross_disagree']:.3f}")
    print(f"  excess attributable to order    {p['excess_from_order']:+.3f}"
          f"   95% CI [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]   n={p['n_units']} units")
    print(f"  -> {'order matters' if p['excludes_zero'] else 'no detectable order effect'}\n")

    print(f"  first-position win rate         {direction['first_position_win_rate']:.3f}"
          f"   95% CI [{direction['ci_low']:.3f}, {direction['ci_high']:.3f}]"
          f"   n={direction['n_units']} units")
    print(f"  -> {'biased toward a slot' if direction['excludes_half'] else 'no detectable slot preference'}\n")

    print("GPT-4 - how often does it contradict itself when the order flips?\n")
    print(f"  self-inconsistency rate         {judge['self_inconsistency_rate']:.3f}"
          f"   ({judge['n_self_contradictory']}/{judge['n_judgments']})")
    print("  note: a lower bound, and NOT directly comparable to the human rate")
    print("        above (one judge contradicting itself vs different people)\n")

    print("What the same metric says if the confound is ignored\n")
    print(f"  gpt4 first-position win rate    {naive['first_position_win_rate']:.3f}"
          f"   95% CI [{naive['ci_low']:.3f}, {naive['ci_high']:.3f}]")
    print(f"  slot imbalance                  {naive['slot_balance_max_imbalance']:.2f}")
    print(f"  -> {naive.get('warning', 'interpretable')}\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
