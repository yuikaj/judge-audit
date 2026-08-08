"""Experiment 3: separate a judge's sampling noise from its position effect.

Experiments 1 and 2 could only report GPT-4's 15.8% cross-order flip rate as an
uninterpretable lower bound, because the dataset never asks the judge the same
question twice in the same order. Without that baseline there is no way to tell
an unstable judge from a position-sensitive one.

This asks a live judge each comparison ``--replicates`` times in each
presentation order, which supplies the missing baseline and applies to the judge
the exact decomposition already used for humans.

    python scripts/03_self_consistency.py --n-items 100 --replicates 3

Costs subscription usage. Results are cached per replicate, so re-running is
free; only new items or additional replicates trigger calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judgeaudit.data import load_mtbench
from judgeaudit.position import judge_order_decomposition
from judgeaudit.prompts import prompt_from_record, resolve_verdict
from judgeaudit.runner import JudgeConfig, JudgeRunner, summarize_cost

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _model_suffix(model: str) -> str:
    """Keep the default model on the unsuffixed filename, tag every other one.

    Without this, a cross-model run silently overwrites the headline results:
    the filename carried no record of which judge produced it.
    """
    return "" if model == JudgeConfig.model else f"_{model}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--turn", type=int, default=1, help="MT-Bench turn to use")
    ap.add_argument("--model", default=JudgeConfig.model)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=str(ROOT / ".judge-cache"))
    ap.add_argument("--dry-run", action="store_true",
                    help="report how many calls would be made, then stop")
    args = ap.parse_args()

    # Checked before any model call. Sampling noise is measured from pairs of
    # repeats of one identical prompt, and a single replicate produces none, so
    # the decomposition would be empty — after the calls had been paid for.
    if args.replicates < 2:
        ap.error("--replicates must be at least 2: the within-order noise floor "
                 "comes from pairs of repeats, and one replicate yields no pairs")

    df = load_mtbench()
    pool = df[(df["source"] == "gpt4_pair") & (df["turn"] == args.turn)]
    # Deterministic subsample so reruns hit the cache instead of new items.
    items = pool.sample(n=min(args.n_items, len(pool)), random_state=args.seed)

    n_calls = len(items) * args.replicates * 2
    print(f"{len(items)} comparisons x {args.replicates} replicates x 2 orders "
          f"= {n_calls} judgments (uncached)")
    if args.dry_run:
        return

    config = JudgeConfig(model=args.model)
    runner = JudgeRunner(cache_dir=args.cache_dir, config=config)

    records = list(items.to_dict("records"))
    same_prompts = [prompt_from_record(r, flip=False) for r in records]
    flip_prompts = [prompt_from_record(r, flip=True) for r in records]

    print("judging in original order...")
    same_res = runner.judge_many(
        same_prompts, replicates=args.replicates, max_workers=args.max_workers
    )
    print("judging in flipped order...")
    flip_res = runner.judge_many(
        flip_prompts, replicates=args.replicates, max_workers=args.max_workers
    )

    decomposed = []
    for rec, same, flip in zip(records, same_res, flip_res):
        decomposed.append({
            "item_id": f"{rec['question_id']}-{rec['turn']}-{rec['model_a']}-{rec['model_b']}",
            "same_order": [
                resolve_verdict(x.verdict, rec["model_a"], rec["model_b"], flip=False)
                for x in same
            ],
            "flipped": [
                resolve_verdict(x.verdict, rec["model_a"], rec["model_b"], flip=True)
                for x in flip
            ],
        })

    stats = judge_order_decomposition(decomposed, n_boot=args.n_boot, seed=args.seed)
    cost = summarize_cost(list(same_res) + list(flip_res))

    result = {
        "config": {
            "model": args.model,
            "system_prompt": config.system_prompt,
            "n_items": len(items),
            "replicates": args.replicates,
            "turn": args.turn,
            "seed": args.seed,
        },
        "decomposition": stats,
        "cost": cost,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"03_self_consistency{_model_suffix(args.model)}.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"\nJUDGE: {args.model}\n")
    print(f"  disagreement within one order   {stats['within_disagree']:.3f}   (sampling noise)")
    print(f"  disagreement across orders      {stats['cross_disagree']:.3f}")
    print(f"  excess attributable to order    {stats['excess_from_order']:+.3f}"
          f"   95% CI [{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]"
          f"   n={stats['n_items']} items")
    print(f"  -> {'position matters' if stats['excludes_zero'] else 'no detectable position effect'}\n")
    print(f"  calls {cost['n_calls']}  cached {cost['n_cached']}  "
          f"errors {cost['n_errors']}  unparsed {cost['n_unparsed']}  "
          f"spend ${cost['cost_usd']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
