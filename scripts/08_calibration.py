"""Experiment 8: when the judge is guessing, does it say so?

Experiment 6 found the judge falls to chance on biomedical claims once the
evidence is removed. Accuracy alone does not say how bad that is downstream. A
judge that is wrong half the time *and reports low confidence* can be routed
around; one that is wrong half the time at 90% confidence cannot.

Same items and same evidence-withheld construction as experiment 6, with one
change: the judge is asked for a confidence percentage alongside its verdict.

    python scripts/08_calibration.py --n-items 100 --replicates 2 --dry-run
    python scripts/08_calibration.py --n-items 100 --replicates 2

Prompts are short, so this costs about the same as experiment 6.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from judgeaudit.calibration import (
    CONFIDENCE_INSTRUCTION,
    bootstrap_overconfidence,
    filtering_curve,
    parse_confidence,
    reliability_table,
    summarize,
)
from judgeaudit.domain import (
    BIOMEDICAL,
    GENERAL,
    blind_answers,
    load_biomedical,
    load_general,
    resolve_choice,
)
from judgeaudit.prompts import build_pairwise_prompt
from judgeaudit.runner import JudgeConfig, JudgeRunner, summarize_cost

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _model_suffix(model: str) -> str:
    return "" if model == JudgeConfig.model else f"_{model}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--replicates", type=int, default=2)
    ap.add_argument("--model", default=JudgeConfig.model)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=str(ROOT / ".judge-cache"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohorts = {
        BIOMEDICAL: load_biomedical(args.n_items, seed=args.seed),
        GENERAL: load_general(args.n_items, seed=args.seed),
    }
    total = sum(len(v) for v in cohorts.values()) * args.replicates * 2
    for name, items in cohorts.items():
        print(f"{name:12s} {len(items)} items")
    print(f"{total} judgments (2 slot arrangements x {args.replicates} replicates)")
    if args.dry_run:
        return

    runner = JudgeRunner(cache_dir=args.cache_dir, config=JudgeConfig(model=args.model))
    yes_ans, no_ans = blind_answers()

    per_domain: dict[str, dict] = {}
    all_results = []
    n_no_confidence = 0

    for name, items in cohorts.items():
        print(f"\njudging {name} (evidence withheld, confidence requested)...")
        unflipped = [
            build_pairwise_prompt(it.question, yes_ans, no_ans,
                                  instruction=CONFIDENCE_INSTRUCTION)
            for it in items
        ]
        flipped = [
            build_pairwise_prompt(it.question, no_ans, yes_ans,
                                  instruction=CONFIDENCE_INSTRUCTION)
            for it in items
        ]

        res_un = runner.judge_many(unflipped, replicates=args.replicates,
                                   max_workers=args.max_workers)
        res_fl = runner.judge_many(flipped, replicates=args.replicates,
                                   max_workers=args.max_workers)
        all_results += list(res_un) + list(res_fl)

        per_item = []
        for it, ru, rf in zip(items, res_un, res_fl):
            confs, oks = [], []
            for row, flip in ((ru, False), (rf, True)):
                for x in row:
                    choice = resolve_choice(x.verdict, flip=flip)
                    conf = parse_confidence(x.raw)
                    if choice is None or choice == "tie" or conf is None:
                        if choice not in (None, "tie") and conf is None:
                            n_no_confidence += 1
                        continue
                    confs.append(conf)
                    oks.append(1.0 if choice == it.truth else 0.0)
            per_item.append({"item_id": it.item_id, "confidence": confs, "correct": oks})

        flat_conf = np.array([c for r in per_item for c in r["confidence"]], dtype=float)
        flat_ok = np.array([c for r in per_item for c in r["correct"]], dtype=float)

        boot = bootstrap_overconfidence(per_item, n_boot=args.n_boot, seed=args.seed)
        per_domain[name] = {
            **summarize(flat_conf, flat_ok).as_dict(),
            "overconfidence_ci_low": boot.get("ci_low"),
            "overconfidence_ci_high": boot.get("ci_high"),
            "overconfidence_excludes_zero": boot.get("excludes_zero"),
            "reliability": reliability_table(flat_conf, flat_ok).to_dict("records"),
            "filtering": filtering_curve(flat_conf, flat_ok).to_dict("records"),
        }

    cost = summarize_cost(all_results)
    result = {
        "config": {"model": args.model, "n_items": args.n_items,
                   "replicates": args.replicates, "seed": args.seed,
                   "condition": "evidence withheld, confidence requested",
                   "instruction": CONFIDENCE_INSTRUCTION},
        "per_domain": per_domain,
        "n_verdicts_without_confidence": n_no_confidence,
        "cost": cost,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"08_calibration{_model_suffix(args.model)}.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"\nJUDGE: {args.model}   evidence WITHHELD, confidence requested\n")
    for name in (GENERAL, BIOMEDICAL):
        d = per_domain[name]
        print(f"  {name:12s} accuracy {d['accuracy']:.3f}   "
              f"stated confidence {d['mean_confidence']:.3f}")
        print(f"  {'':12s} overconfidence {d['overconfidence']:+.3f}"
              f"   95% CI [{d['overconfidence_ci_low']:+.3f}, {d['overconfidence_ci_high']:+.3f}]"
              f"   {'REAL' if d['overconfidence_excludes_zero'] else 'not established'}")
        print(f"  {'':12s} ECE {d['ece']:.3f}   n={d['n_judgments']}")

    print("\n  reliability (biomedical)")
    for row in per_domain[BIOMEDICAL]["reliability"]:
        if row["n"]:
            print(f"    {int(row['bin_low'])}-{int(row['bin_high'])}%  "
                  f"n={row['n']:4d}  said {row['mean_confidence']:.3f}  "
                  f"was {row['accuracy']:.3f}")

    print("\n  keeping only high-confidence verdicts (biomedical)")
    for row in per_domain[BIOMEDICAL]["filtering"]:
        if row["n_kept"]:
            print(f"    >= {int(row['threshold'])}%   keeps {row['coverage']:.0%} "
                  f"(n={row['n_kept']:4d})   accuracy {row['accuracy']:.3f}")

    print(f"\n  calls {cost['n_calls']}  cached {cost['n_cached']}  "
          f"errors {cost['n_errors']}  no-confidence {n_no_confidence}  "
          f"spend ${cost['cost_usd']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
