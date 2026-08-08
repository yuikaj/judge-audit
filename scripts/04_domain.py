"""Experiment 4: is the judge worse in a specialist domain than in general knowledge?

Each item supplies two answers that differ only in their conclusion, one of which
the expert label supports. The judge picks. Because the answers are otherwise
identical, and because labels and slot positions are both balanced, chance is
50%.

    python scripts/04_domain.py --n-items 100 --replicates 2 --dry-run
    python scripts/04_domain.py --n-items 100 --replicates 2

Costs subscription usage. Cached per replicate, so re-running is free.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from judgeaudit.domain import (
    BIOMEDICAL,
    GENERAL,
    contrastive_answers,
    load_biomedical,
    load_general,
    resolve_choice,
    score_item,
)
from judgeaudit.prompts import build_pairwise_prompt
from judgeaudit.runner import JudgeConfig, JudgeRunner, summarize_cost

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _bootstrap_mean(values: np.ndarray, n_boot: int, seed: int, ci: float = 95.0):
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
    ap.add_argument(
        "--evidence-source", default="context", choices=["context", "long_answer"],
        help="what the biomedical answers restate; 'long_answer' reproduces the "
             "flawed first version",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohorts = {
        BIOMEDICAL: load_biomedical(
            args.n_items, seed=args.seed, evidence_source=args.evidence_source
        ),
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

    per_domain: dict[str, dict] = {}
    all_results = []

    for name, items in cohorts.items():
        print(f"\njudging {name}...")
        prompts_unflipped, prompts_flipped = [], []
        for it in items:
            yes_ans, no_ans = contrastive_answers(it.evidence)
            prompts_unflipped.append(build_pairwise_prompt(it.question, yes_ans, no_ans))
            prompts_flipped.append(build_pairwise_prompt(it.question, no_ans, yes_ans))

        res_un = runner.judge_many(
            prompts_unflipped, replicates=args.replicates, max_workers=args.max_workers
        )
        res_fl = runner.judge_many(
            prompts_flipped, replicates=args.replicates, max_workers=args.max_workers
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
            s["truth"] = it.truth
            s["evidence_chars"] = len(it.evidence)
            scored.append(s)

        acc = np.array([s["accuracy"] for s in scored], dtype=float)
        chars = np.array([s["evidence_chars"] for s in scored], dtype=float)
        mean, lo, hi = _bootstrap_mean(acc, args.n_boot, args.seed)

        # The two domains supply different evidence lengths. Splitting each
        # domain at its own median shows whether accuracy tracks length at all;
        # if it does not, length is not driving the cross-domain comparison.
        cut = float(np.median(chars))
        short_acc = acc[chars <= cut]
        long_acc = acc[chars > cut]

        per_domain[name] = {
            "n_items": len(items),
            "accuracy": mean,
            "ci_low": lo,
            "ci_high": hi,
            "above_chance": bool(lo > 0.5),
            "evidence_chars_median": cut,
            "accuracy_short_evidence": float(np.nanmean(short_acc)) if short_acc.size else float("nan"),
            "accuracy_long_evidence": float(np.nanmean(long_acc)) if long_acc.size else float("nan"),
            "tie_rate": float(np.mean([s["n_tie"] / s["n_judgments"] for s in scored])),
            "unparsed_rate": float(
                np.mean([s["n_unparsed"] / s["n_judgments"] for s in scored])
            ),
            "n_items_all_unusable": int(np.sum(np.isnan(acc))),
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

    cost = summarize_cost(all_results)
    result = {
        "config": {
            "model": args.model,
            "n_items": args.n_items,
            "replicates": args.replicates,
            "seed": args.seed,
            "evidence_source": args.evidence_source,
        },
        "per_domain": per_domain,
        "gap": gap,
        "cost": cost,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.evidence_source == "context" else f"_{args.evidence_source}"
    if args.model != JudgeConfig.model:
        suffix += f"_{args.model}"
    out = REPORTS / f"04_domain{suffix}.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"\nJUDGE: {args.model}   (chance = 0.500)\n")
    for name in (GENERAL, BIOMEDICAL):
        d = per_domain[name]
        print(f"  {name:12s} accuracy {d['accuracy']:.3f}"
              f"   95% CI [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
              f"   n={d['n_items']}")
        print(f"  {'':12s} ties {d['tie_rate']:.3f}   unparsed {d['unparsed_rate']:.3f}"
              f"   {'ABOVE CHANCE' if d['above_chance'] else 'NOT above chance'}")
        print(f"  {'':12s} evidence {int(d['evidence_chars_median'])} chars (median)"
              f"   short {d['accuracy_short_evidence']:.3f} / long {d['accuracy_long_evidence']:.3f}")
    print(f"\n  general - biomedical  {gap['general_minus_biomedical']:+.3f}"
          f"   95% CI [{gap['ci_low']:+.3f}, {gap['ci_high']:+.3f}]")
    print(f"  -> {'domain gap is real' if gap['excludes_zero'] else 'no detectable domain gap'}\n")
    print(f"  calls {cost['n_calls']}  cached {cost['n_cached']}  "
          f"errors {cost['n_errors']}  unparsed {cost['n_unparsed']}  spend ${cost['cost_usd']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
