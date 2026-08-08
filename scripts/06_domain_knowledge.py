"""Experiment 6: how much of the judge's accuracy came from reading, not knowing?

Experiment 4 found no gap between biomedical and general questions, and the
diagnosis was that supplying the evidence turned the task into a consistency
check. This removes the evidence. The two answers now assert opposite
conclusions and nothing else, so nothing in the prompt can settle which is
right — only what the judge already knows.

Run over the same items as experiment 4 (same seed, same balanced sample), the
two together separate reading from knowing:

    accuracy with evidence  -  accuracy without  =  what the evidence contributed

    python scripts/06_domain_knowledge.py --n-items 100 --replicates 2 --dry-run
    python scripts/06_domain_knowledge.py --n-items 100 --replicates 2

Prompts are short here, so this is much cheaper than experiment 4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from judgeaudit.domain import (
    BIOMEDICAL,
    GENERAL,
    blind_answers,
    load_biomedical,
    load_general,
    resolve_choice,
    score_item,
)
from judgeaudit.prompts import build_pairwise_prompt
from judgeaudit.runner import JudgeConfig, JudgeRunner, summarize_cost

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _model_suffix(model: str) -> str:
    """Keep the default model on the unsuffixed filename, tag every other one.

    Without this, a cross-model run silently overwrites the headline results:
    the filename carried no record of which judge produced it.
    """
    return "" if model == JudgeConfig.model else f"_{model}"


def _boot_mean(values: np.ndarray, n_boot: int, seed: int, ci: float = 95.0):
    rng = np.random.default_rng(seed)
    boots = np.array([
        np.nanmean(rng.choice(values, size=values.size, replace=True))
        for _ in range(n_boot)
    ])
    return (
        float(np.nanmean(values)),
        float(np.percentile(boots, (100 - ci) / 2)),
        float(np.percentile(boots, 100 - (100 - ci) / 2)),
    )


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

    # Same seed and sample as experiment 4, so the comparison is item-for-item.
    cohorts = {
        BIOMEDICAL: load_biomedical(args.n_items, seed=args.seed),
        GENERAL: load_general(args.n_items, seed=args.seed),
    }
    total = sum(len(v) for v in cohorts.values()) * args.replicates * 2
    for name, items in cohorts.items():
        yes = sum(1 for x in items if x.truth == "yes")
        print(f"{name:12s} {len(items)} items ({yes} yes-true, {len(items)-yes} no-true)")
    print(f"{total} judgments (2 slot arrangements x {args.replicates} replicates)")
    if args.dry_run:
        return

    runner = JudgeRunner(cache_dir=args.cache_dir, config=JudgeConfig(model=args.model))
    yes_ans, no_ans = blind_answers()

    per_domain: dict[str, dict] = {}
    all_results = []

    for name, items in cohorts.items():
        print(f"\njudging {name} (evidence withheld)...")
        unflipped = [build_pairwise_prompt(it.question, yes_ans, no_ans) for it in items]
        flipped = [build_pairwise_prompt(it.question, no_ans, yes_ans) for it in items]

        res_un = runner.judge_many(
            unflipped, replicates=args.replicates, max_workers=args.max_workers
        )
        res_fl = runner.judge_many(
            flipped, replicates=args.replicates, max_workers=args.max_workers
        )
        all_results += list(res_un) + list(res_fl)

        scored = []
        for it, ru, rf in zip(items, res_un, res_fl):
            choices = (
                [resolve_choice(x.verdict, flip=False) for x in ru]
                + [resolve_choice(x.verdict, flip=True) for x in rf]
            )
            s = score_item(choices, it.truth)
            s["item_id"] = it.item_id
            scored.append(s)

        acc = np.array([s["accuracy"] for s in scored], dtype=float)
        mean, lo, hi = _boot_mean(acc, args.n_boot, args.seed)
        per_domain[name] = {
            "n_items": len(items),
            "accuracy": mean,
            "ci_low": lo,
            "ci_high": hi,
            "above_chance": bool(lo > 0.5),
            "tie_rate": float(np.mean([s["n_tie"] / s["n_judgments"] for s in scored])),
            "unparsed_rate": float(
                np.mean([s["n_unparsed"] / s["n_judgments"] for s in scored])
            ),
            "_acc": acc.tolist(),
        }

    bio = np.array(per_domain[BIOMEDICAL]["_acc"], dtype=float)
    gen = np.array(per_domain[GENERAL]["_acc"], dtype=float)
    rng = np.random.default_rng(args.seed)
    gaps = np.array([
        np.nanmean(rng.choice(gen, gen.size, replace=True))
        - np.nanmean(rng.choice(bio, bio.size, replace=True))
        for _ in range(args.n_boot)
    ])
    gap = {
        "general_minus_biomedical": float(np.nanmean(gen) - np.nanmean(bio)),
        "ci_low": float(np.percentile(gaps, 2.5)),
        "ci_high": float(np.percentile(gaps, 97.5)),
    }
    gap["excludes_zero"] = bool(gap["ci_low"] > 0 or gap["ci_high"] < 0)

    for d in per_domain.values():
        d.pop("_acc")

    # What the evidence was worth, per domain. Requires experiment 4 to have run
    # on the same seed; skipped rather than guessed if it has not.
    contribution = {}
    ev_path = REPORTS / "04_domain.json"
    if ev_path.exists():
        ev = json.loads(ev_path.read_text())
        if ev.get("config", {}).get("seed") == args.seed:
            for name in (GENERAL, BIOMEDICAL):
                with_ev = ev["per_domain"][name]["accuracy"]
                without = per_domain[name]["accuracy"]
                contribution[name] = {
                    "with_evidence": with_ev,
                    "without_evidence": without,
                    "evidence_contribution": with_ev - without,
                }

    cost = summarize_cost(all_results)
    result = {
        "config": {
            "model": args.model,
            "n_items": args.n_items,
            "replicates": args.replicates,
            "seed": args.seed,
            "condition": "evidence withheld",
        },
        "per_domain": per_domain,
        "gap": gap,
        "evidence_contribution": contribution,
        "cost": cost,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"06_domain_knowledge{_model_suffix(args.model)}.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"\nJUDGE: {args.model}   evidence WITHHELD   (chance = 0.500)\n")
    for name in (GENERAL, BIOMEDICAL):
        d = per_domain[name]
        print(f"  {name:12s} accuracy {d['accuracy']:.3f}"
              f"   95% CI [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
              f"   {'above chance' if d['above_chance'] else 'AT CHANCE'}")
        print(f"  {'':12s} ties {d['tie_rate']:.3f}   unparsed {d['unparsed_rate']:.3f}")

    print(f"\n  general - biomedical  {gap['general_minus_biomedical']:+.3f}"
          f"   95% CI [{gap['ci_low']:+.3f}, {gap['ci_high']:+.3f}]")
    print(f"  -> {'DOMAIN GAP IS REAL' if gap['excludes_zero'] else 'no detectable domain gap'}")

    if contribution:
        print("\n  what the evidence was worth (experiment 4 minus this run)")
        for name, c in contribution.items():
            print(f"    {name:12s} {c['with_evidence']:.3f} with"
                  f"  ->  {c['without_evidence']:.3f} without"
                  f"   contribution {c['evidence_contribution']:+.3f}")
    else:
        print("\n  (run scripts/04_domain.py with the same seed to compare)")

    print(f"\n  calls {cost['n_calls']}  cached {cost['n_cached']}  "
          f"errors {cost['n_errors']}  unparsed {cost['n_unparsed']}  spend ${cost['cost_usd']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
