"""Experiment 7: does a stronger model have a lower noise floor?

The headline finding — a judge changes 14% of its verdicts when re-asked the
identical question — was measured on one model, which leaves an obvious reply:
use a better model. This tests that.

Both judges answer the *same* items, so the comparison can be made item by item
and the difference gets an interval. Two summary numbers side by side could not
support a claim either way.

    python scripts/07_cross_model.py --models claude-haiku-4-5-20251001 claude-sonnet-5

Reads only cached judgments by default, so it costs nothing once the per-model
runs of experiment 3 have been done. Anything missing is reported rather than
silently re-billed.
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


def _paired_diff(a: pd.Series, b: pd.Series, n_boot: int, seed: int) -> dict:
    """Bootstrap the paired difference b - a over items."""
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
    ap.add_argument("--models", nargs=2,
                    default=["claude-haiku-4-5-20251001", "claude-sonnet-5"])
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--cache-dir", default=str(ROOT / ".judge-cache"))
    args = ap.parse_args()

    df = load_mtbench()
    pool = df[(df["source"] == "gpt4_pair") & (df["turn"] == args.turn)]
    records = list(pool.sample(n=min(args.n_items, len(pool)),
                               random_state=args.seed).to_dict("records"))

    first, second = args.models
    rows_a, missing_a = _rows_for_model(first, records, args.replicates, args.cache_dir)
    rows_b, missing_b = _rows_for_model(second, records, args.replicates, args.cache_dir)

    for model, missing in ((first, missing_a), (second, missing_b)):
        if missing:
            print(f"WARNING: {missing} judgments missing from cache for {model}. "
                  f"Run scripts/03_self_consistency.py --model {model} first.")

    noise = _paired_diff(rows_a["within_disagree"], rows_b["within_disagree"],
                         args.n_boot, args.seed)
    # Same argument order as `noise` above: first model, then second, so both
    # differences read as "second minus first". Flipping one of them silently
    # inverts its sign relative to the other.
    position = _paired_diff(
        rows_a["cross_disagree"] - rows_a["within_disagree"],
        rows_b["cross_disagree"] - rows_b["within_disagree"],
        args.n_boot, args.seed,
    )

    result = {
        "config": {"models": args.models, "n_items": len(records),
                   "replicates": args.replicates, "seed": args.seed},
        "noise_floor": noise,
        "position_effect": position,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / "07_cross_model.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"\n{first}  vs  {second}\n")
    if noise.get("n_items"):
        print(f"  sampling noise floor    {noise['first']:.3f}  ->  {noise['second']:.3f}")
        print(f"  paired difference       {noise['difference']:+.3f}"
              f"   95% CI [{noise['ci_low']:+.3f}, {noise['ci_high']:+.3f}]"
              f"   n={noise['n_items']} items")
        verdict = ("the stronger model IS quieter" if noise["excludes_zero"]
                   else "no detectable improvement from the stronger model")
        print(f"  -> {verdict}\n")

    if position.get("n_items"):
        print(f"  position effect         {position['first']:+.3f}  ->  {position['second']:+.3f}")
        print(f"  paired difference       {position['difference']:+.3f}"
              f"   95% CI [{position['ci_low']:+.3f}, {position['ci_high']:+.3f}]"
              f"   n={position['n_items']} items")
        print(f"  -> {'differs between models' if position['excludes_zero'] else 'no detectable difference'}")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
