"""Experiment 7: does the noise floor fall as the judge gets stronger?

The headline finding — a judge changes ~14% of its verdicts when re-asked the
identical question — was first measured on one model, which invites an obvious
reply: use a better judge. This runs the same items through several models and
compares them pairwise.

Every model answers the *same* items, so differences are paired per item and
carry an interval. Summary numbers placed side by side could not support a claim
either way.

    python scripts/07_cross_model.py \\
        --models claude-haiku-4-5-20251001 claude-sonnet-5 claude-opus-5

Reads only cached judgments, so it costs nothing once the per-model runs of
experiment 3 exist. Missing judgments are reported rather than silently re-billed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from judgeaudit.data import load_mtbench
from judgeaudit.position import judge_order_rows
from judgeaudit.prompts import prompt_from_record, resolve_verdict
from judgeaudit.runner import JudgeConfig, JudgeRunner

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _rows_for_model(model: str, records: list[dict], replicates: int,
                    cache_dir: str) -> tuple[pd.DataFrame, int]:
    """Rebuild per-item disagreement for one model, from cache only."""
    runner = JudgeRunner(cache_dir=cache_dir, config=JudgeConfig(model=model))
    decomposed, missing = [], 0

    for rec in records:
        same_prompt = prompt_from_record(rec, flip=False)
        flip_prompt = prompt_from_record(rec, flip=True)

        same, flip = [], []
        for r in range(replicates):
            for prompt, bucket, flipped in (
                (same_prompt, same, False), (flip_prompt, flip, True)
            ):
                path = runner._cache_path(prompt, r)
                if not path.exists():
                    missing += 1
                    continue
                verdict = json.loads(path.read_text())["verdict"]
                bucket.append(
                    resolve_verdict(verdict, rec["model_a"], rec["model_b"], flip=flipped)
                )

        decomposed.append({
            "item_id": f"{rec['question_id']}-{rec['turn']}-{rec['model_a']}-{rec['model_b']}",
            "same_order": same,
            "flipped": flip,
        })

    return judge_order_rows(decomposed), missing


def _mean_with_ci(values: pd.Series, n_boot: int, seed: int) -> dict:
    v = values.dropna().to_numpy(float)
    if v.size == 0:
        return {"n_items": 0}
    rng = np.random.default_rng(seed)
    boots = np.array([
        float(np.mean(rng.choice(v, v.size, replace=True))) for _ in range(n_boot)
    ])
    return {
        "n_items": int(v.size),
        "mean": float(v.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
    }


def _paired_diff(a: pd.Series, b: pd.Series, n_boot: int, seed: int) -> dict:
    """Bootstrap the paired difference b - a over items present in both."""
    mask = a.notna() & b.notna()
    da, db = a[mask].to_numpy(float), b[mask].to_numpy(float)
    if da.size == 0:
        return {"n_items": 0}

    diff = db - da
    rng = np.random.default_rng(seed)
    boots = np.array([
        float(np.mean(rng.choice(diff, diff.size, replace=True)))
        for _ in range(n_boot)
    ])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "n_items": int(da.size),
        "first": float(da.mean()),
        "second": float(db.mean()),
        "difference": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+",
                    default=["claude-haiku-4-5-20251001", "claude-sonnet-5",
                             "claude-opus-5"],
                    help="two or more models, weakest first")
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=str(ROOT / ".judge-cache"))
    args = ap.parse_args()

    if len(args.models) < 2:
        ap.error("--models needs at least two models to compare")

    df = load_mtbench()
    pool = df[(df["source"] == "gpt4_pair") & (df["turn"] == args.turn)]
    records = list(pool.sample(n=min(args.n_items, len(pool)),
                               random_state=args.seed).to_dict("records"))

    rows: dict[str, pd.DataFrame] = {}
    for model in args.models:
        r, missing = _rows_for_model(model, records, args.replicates, args.cache_dir)
        rows[model] = r
        if missing:
            print(f"WARNING: {missing} judgments missing from cache for {model}. "
                  f"Run scripts/03_self_consistency.py --model {model} first.")

    def excess(frame: pd.DataFrame) -> pd.Series:
        return frame["cross_disagree"] - frame["within_disagree"]

    per_model = {
        m: {
            "noise_floor": _mean_with_ci(rows[m]["within_disagree"], args.n_boot, args.seed),
            "position_effect": _mean_with_ci(excess(rows[m]), args.n_boot, args.seed),
        }
        for m in args.models
    }

    # Every later model against the first, always in "later minus first" order so
    # the signs of the two metrics can be read the same way.
    baseline = args.models[0]
    comparisons = []
    for model in args.models[1:]:
        comparisons.append({
            "baseline": baseline,
            "model": model,
            "noise_floor": _paired_diff(rows[baseline]["within_disagree"],
                                        rows[model]["within_disagree"],
                                        args.n_boot, args.seed),
            "position_effect": _paired_diff(excess(rows[baseline]), excess(rows[model]),
                                            args.n_boot, args.seed),
        })

    result = {
        "config": {"models": args.models, "n_items": len(records),
                   "replicates": args.replicates, "seed": args.seed},
        "per_model": per_model,
        "comparisons": comparisons,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "07_cross_model.json"
    out.write_text(json.dumps(result, indent=2))

    print("\nnoise floor and position effect, same items, per model\n")
    for m in args.models:
        n = per_model[m]["noise_floor"]
        p = per_model[m]["position_effect"]
        if not n.get("n_items"):
            continue
        print(f"  {m.replace('claude-', ''):24s} "
              f"noise {n['mean']:.3f} [{n['ci_low']:.3f}, {n['ci_high']:.3f}]   "
              f"position {p['mean']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]")

    print(f"\npaired against {baseline.replace('claude-', '')}\n")
    for c in comparisons:
        for metric in ("noise_floor", "position_effect"):
            d = c[metric]
            if not d.get("n_items"):
                continue
            verdict = "DIFFERS" if d["excludes_zero"] else "no detectable difference"
            print(f"  {c['model'].replace('claude-', ''):18s} {metric:16s} "
                  f"{d['difference']:+.3f}  CI [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
                  f"   {verdict}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
