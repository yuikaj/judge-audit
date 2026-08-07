# judge-audit

Reliability diagnostics for LLM-as-a-judge evaluation.

Using an LLM to score another LLM's output is now standard practice. Auditing
whether that judge is any good is not. This project measures the judge itself,
against public datasets that carry human labels, and reports the result with the
uncertainty attached.

## The finding that motivated the project

MT-Bench ships both GPT-4's pairwise verdicts and 3.3k human verdicts over the
same comparisons. Asking "does GPT-4 agree with humans as well as humans agree
with each other?" gives three different answers depending on how carefully the
question is posed.

| Framing | Human κ | GPT-4 κ | Reading |
|---|---|---|---|
| Judge vs majority vote, humans vs each other | 0.440 | 0.593 | judge **beats** humans |
| Both vs identical leave-one-out consensus | 0.663 | 0.641 | judge falls **behind** |
| Same, with a cluster bootstrap | — | — | 95% CI **[-0.061, +0.016]** |

The first row is the framing most commonly reported, and it is wrong in a
specific way: it scores the judge against an *aggregated majority verdict* while
scoring each human against *another single human*. Majority votes are smoothed by
aggregation and individual annotators are not, so the judge is handed an easier
target. Correcting that asymmetry erases the judge's apparent advantage.

That first-row ceiling is also thinly supported. MT-Bench averages 1.85
annotators per comparison, so only three annotator pairs share enough items to
compare directly. The leave-one-out construction in row two uses 2155 held-out
judgments instead of three pairwise scores, which is the other reason to prefer
it.

The third row is what the data actually supports. The 2155 leave-one-out pairs
are not independent — the same question contributes one row per annotator — so
the bootstrap resamples **questions**, not rows. The resulting interval straddles
zero.

**Conclusion: on MT-Bench, GPT-4-as-judge is statistically indistinguishable from
a single human annotator.** Not better, not worse. The widely repeated claim that
it exceeds human agreement is an artifact of an asymmetric comparison.

Reproduce it:

```bash
pip install -e ".[dev]"
python scripts/01_agreement.py --n-boot 2000
```

## Position sensitivity

Swapping which answer is shown first should not change who wins. For human
annotators, it does not:

| Measurement | Result |
|---|---|
| Disagreement within one order (annotator noise) | 0.353 |
| Disagreement across orders | 0.336 |
| Excess attributable to order | **-0.017**, 95% CI [-0.060, +0.030] |
| First-position win rate | **0.510**, 95% CI [0.491, 0.527] |

Two independent measurements, neither detecting an effect. The first nets out
baseline noise, because two humans who saw opposite orders may disagree simply
because humans disagree; only the excess over same-order disagreement can be
blamed on ordering. The second asks the directional question instead, and 50% is
the correct null only because each unit is balanced across both orders, so any
real quality gap cancels.

GPT-4 contradicts itself on **15.8%** of judgments (380/2400) when the order is
flipped — the MT-Bench authors' own `tie (inconsistent)` label. That is a lower
bound, since flipping from "A wins" to "tie" is order-sensitive but goes
unmarked.

**The 15.8% and the human numbers are not the same measurement**, and the code
refuses to present them as such. One is a single judge contradicting itself; the
other is different people who saw different orders, which is why the human figure
subtracts its own noise floor. Making them properly comparable requires measuring
GPT-4's same-order self-agreement, which needs live model calls and is not in the
dataset.

### A confound that produces a confident wrong answer

Run the directional metric on GPT-4 without per-unit balancing and it reports a
**10.6% first-position win rate, 95% CI [0.092, 0.121]** — an apparently
overwhelming preference for the second position.

It is an artifact. In `gpt4_pair`, slot assignment is frozen: llama-13b appears
in the first slot 800 times and never in the second, claude-v1 the reverse. The
answer shown first is usually the weaker one, so the metric is measuring the
experiment's design, not the judge.

`first_position_advantage` therefore checks slot balance whenever balancing is
disabled and marks the result `confounded` rather than returning a bare number.
A tight confidence interval around a meaningless quantity is still meaningless.

## Why agreement is reported next to a ceiling

A judge's agreement with humans means nothing on its own. Humans disagree with
each other on subjective preference tasks, which caps what any judge can score.
Every number here is therefore paired with the human-human agreement measured on
the same units, so a judge can be described as approaching or missing the
attainable ceiling rather than a fictional 100%.

Raw agreement is always shown next to a chance-corrected one for the same reason.
With three outcomes and a heavy tie class, a judge that simply never says "tie"
posts a respectable raw rate while carrying almost no information.

## Diagnostics

Implemented:

- **Agreement vs human ceiling** — Cohen's κ against leave-one-out peer
  consensus, with a question-clustered bootstrap. Undefined-κ resamples are
  counted and flagged rather than silently folded into the interval.
- **Position sensitivity** — order-induced instability net of annotator noise,
  plus a directional first-position rate, with a guard that refuses to interpret
  the metric when slot assignment is systematic.

Planned:

- **Judge self-agreement** — same prompt, same order, repeated. Needed as the
  noise floor that would make the judge's 15.8% flip rate comparable to the human
  measurement. Requires live model calls.
- **Length bias** — whether longer answers win after controlling for quality.
- **Self-preference** — whether GPT-4 as judge favours GPT-family outputs.
- **Calibration** — whether a judge's stated confidence tracks its accuracy.
- **Rubric sensitivity** — whether small rewordings of the scoring instructions
  change the ranking.
- **Domain slice** — the same battery on biomedical QA, where verifying who is
  actually correct requires domain knowledge.

## Data

[`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments)
— 2400 GPT-4 pairwise verdicts and 3355 human verdicts over 6 models, downloaded
at runtime. All datasets used are public; nothing proprietary is included.

## Layout

```
judgeaudit/      diagnostics library
  data.py        loading, order-insensitive comparison units, verdict normalisation
  agreement.py   agreement, human ceilings, cluster bootstrap
  position.py    order sensitivity, slot-balance confound guard
scripts/         reproducible experiments, each writing to reports/
tests/           46 tests, focused on the ways this analysis can go quietly wrong
```

## Tests

```bash
pytest
```

The suite deliberately targets the two failure modes that would produce a
plausible but wrong headline: leaking a held-out annotator into the consensus
they are scored against, and resampling correlated rows as if independent.

## License

MIT
