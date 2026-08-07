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

Planned:

- **Position bias** — MT-Bench marks 15.8% of GPT-4's verdicts `tie
  (inconsistent)`, meaning the verdict flipped when the two answers were shown in
  the opposite order. The human split covers all 15 model pairs in *both*
  orders, which allows the same effect to be measured for human annotators as a
  control.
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
scripts/         reproducible experiments, each writing to reports/
tests/           30 tests, focused on the ways this analysis can go quietly wrong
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
