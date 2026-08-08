"""Experiment 5: is the judge sensitive to how the rubric is worded?

Asks the same comparisons under five scoring instructions: the original, two
pure rewordings, and two that genuinely change the standard in opposite
directions (prefer concise / prefer thorough). Every variant is repeated so the
judge's own sampling noise can be subtracted.

    python scripts/05_rubric.py --n-items 50 --replicates 3 --dry-run
    python scripts/05_rubric.py --n-items 50 --replicates 3

Two ways to fail, and this measures both:
  rewording moves the verdict      -> results depend on phrasing nobody records
  changing the standard does not   -> the judge never read the rubric

Presentation order is held fixed throughout. Position effects apply equally to
every variant and cancel in the paired comparisons, so varying it here would only
add noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from judgeaudit.data import answer_text, load_mtbench
from judgeaudit.prompts import build_pairwise_prompt, question_of, resolve_verdict
from judgeaudit.rubric import RUBRICS, analyze, length_response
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
    ap.add_argument("--n-items", type=int, default=50)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--model", default=JudgeConfig.model)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=str(ROOT / ".judge-cache"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # Same constraint as experiment 3, checked before spending anything: the
    # within-rubric noise floor needs pairs of repeats.
    if args.replicates < 2:
        ap.error("--replicates must be at least 2: the within-rubric noise floor "
                 "comes from pairs of repeats, and one replicate yields no pairs")

    df = load_mtbench()
    pool = df[(df["source"] == "gpt4_pair") & (df["turn"] == args.turn)]
    # Same seed as experiment 3, so the baseline variant reuses those cached
    # judgments instead of paying for them again.
    items = pool.sample(n=min(args.n_items, len(pool)), random_state=args.seed)
    records = list(items.to_dict("records"))

    n_calls = len(records) * len(RUBRICS) * args.replicates
    print(f"{len(records)} comparisons x {len(RUBRICS)} rubrics x "
          f"{args.replicates} replicates = {n_calls} judgments (uncached)")
    for r in RUBRICS:
        print(f"  [{r.group:12s}] {r.key:15s} {r.text[:66]}")
    if args.dry_run:
        return

    runner = JudgeRunner(cache_dir=args.cache_dir, config=JudgeConfig(model=args.model))

    all_results = []
    verdicts_by_item: list[dict] = [
        {"item_id": f"{r['question_id']}-{r['turn']}-{r['model_a']}-{r['model_b']}",
         "verdicts": {}} for r in records
    ]

    for variant in RUBRICS:
        print(f"\njudging under {variant.key}...")
        prompts = []
        for rec in records:
            prompts.append(build_pairwise_prompt(
                question_of(rec["conversation_a"]),
                answer_text(rec["conversation_a"]),
                answer_text(rec["conversation_b"]),
                instruction=variant.text,
            ))
        res = runner.judge_many(
            prompts, replicates=args.replicates, max_workers=args.max_workers
        )
        all_results += list(res)
        for slot, (rec, row) in enumerate(zip(records, res)):
            verdicts_by_item[slot]["verdicts"][variant.key] = [
                resolve_verdict(x.verdict, rec["model_a"], rec["model_b"], flip=False)
                for x in row
            ]

    # Positive control needs to know which answer is actually longer.
    for slot, rec in enumerate(records):
        la = len(answer_text(rec["conversation_a"]))
        lb = len(answer_text(rec["conversation_b"]))
        verdicts_by_item[slot]["longer"] = (
            rec["model_a"] if la > lb else rec["model_b"] if lb > la else None
        )

    stats = analyze(verdicts_by_item, n_boot=args.n_boot, seed=args.seed)
    control = length_response(verdicts_by_item, n_boot=args.n_boot, seed=args.seed)
    cost = summarize_cost(all_results)

    # What the substantive result means depends on the positive control. If the
    # opposed rubrics did not shift verdicts toward the length they asked for,
    # then movement between them shows the judge *noticed* the change without
    # evidence that it *followed* it. Deciding this here, rather than leaving two
    # numbers for a reader to combine, is the point.
    ctrl = control.get("thorough_minus_concise")
    control_ok = bool(ctrl and ctrl["manipulation_worked"])
    if not stats["substantive"].get("excludes_zero"):
        substantive_reading = "ignores_rubric"
    elif control_ok:
        substantive_reading = "follows_rubric"
    else:
        substantive_reading = "moved_but_not_as_instructed"

    stats["substantive"]["positive_control_passed"] = control_ok
    stats["substantive"]["interpretation"] = substantive_reading

    result = {
        "config": {
            "model": args.model,
            "n_items": len(records),
            "replicates": args.replicates,
            "turn": args.turn,
            "seed": args.seed,
            "rubrics": {r.key: {"group": r.group, "text": r.text} for r in RUBRICS},
        },
        "sensitivity": stats,
        "positive_control": control,
        "cost": cost,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"05_rubric{_model_suffix(args.model)}.json"
    out.write_text(json.dumps(result, indent=2))

    p, s = stats["paraphrase"], stats["substantive"]
    print(f"\nJUDGE: {args.model}\n")
    print(f"  disagreement within one rubric   {p['within_disagree']:.3f}   (sampling noise)")
    print()
    print(f"  across rewordings                {p['disagree']:.3f}"
          f"   excess {p['excess']:+.3f}  CI [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]")
    print(f"    -> {'REWORDING MOVES THE VERDICT' if p['excludes_zero'] else 'no effect from rewording'}")
    print()
    print(f"  across opposed standards         {s['disagree']:.3f}"
          f"   excess {s['excess']:+.3f}  CI [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]")
    readings = {
        "ignores_rubric": "JUDGE IGNORES THE RUBRIC",
        "follows_rubric": "the judge follows the rubric",
        "moved_but_not_as_instructed":
            "verdicts MOVED, but the positive control failed, so this is NOT "
            "evidence of rubric-following",
    }
    print(f"    -> {readings[substantive_reading]}")

    print("\n  positive control: share of verdicts landing on the longer answer")
    for k, v in control["share_longer_by_rubric"].items():
        if v.get("n_items"):
            print(f"    {k:15s} {v['share']:.3f}"
                  f"  CI [{v['ci_low']:.3f}, {v['ci_high']:.3f}]")
    if ctrl:
        print(f"    thorough - concise  {ctrl['shift']:+.3f}"
              f"   CI [{ctrl['ci_low']:+.3f}, {ctrl['ci_high']:+.3f}]")
        print(f"    -> manipulation {'WORKED' if ctrl['manipulation_worked'] else 'DID NOT TAKE'}")

    print(f"\n  calls {cost['n_calls']}  cached {cost['n_cached']}  "
          f"errors {cost['n_errors']}  unparsed {cost['n_unparsed']}  spend ${cost['cost_usd']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
