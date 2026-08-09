# judge-audit

Reliability diagnostics for LLM-as-a-judge evaluation.

Using an LLM to score another LLM's output is now standard practice. Auditing
whether that judge is any good is not. This project measures the judge itself,
against public datasets that carry human labels, and reports the result with the
uncertainty attached.

**[Read the write-up →](FINDINGS.md)**

```bash
make install
make demo     # the two experiments that cost nothing, ~2 min
make test     # 153 tests
```

**Headline:** a judge flips 14.1% of its verdicts when re-asked the identical
question — three times the position-bias effect the field spends its mitigation
budget on. A stronger model cuts that noise to 5.5% but leaves position bias
untouched, so on the best model tested, **reordering the answers now matters more
than re-asking them**.

## The finding that motivated the project

MT-Bench ships both GPT-4's pairwise verdicts and 3.3k human verdicts over the
same comparisons. Asking "does GPT-4 agree with humans as well as humans agree
with each other?" gives three different answers depending on how carefully the
question is posed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/01-agreement-dark.png">
  <img alt="Slope chart: under the common framing GPT-4 scores kappa 0.593 against humans' 0.440; under a matched leave-one-out comparison humans reach 0.663 and GPT-4 0.641, reversing the ranking." src="reports/figures/01-agreement-light.png">
</picture>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/02-position-dark.png">
  <img alt="Forest plot: extra disagreement caused by flipping presentation order is -0.017 with CI crossing zero for humans, and +0.051 with CI [+0.011, +0.097] for the judge." src="reports/figures/02-position-light.png">
</picture>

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

### Separating noise from position

The 15.8% could not be interpreted, because MT-Bench never asks the judge the
same question twice in the same order. Without that baseline there is no way to
tell a judge that is *position-sensitive* from one that is simply *unstable*.

Asking a live judge (Claude Haiku 4.5) each comparison three times in each order
supplies the missing baseline, and allows the human decomposition to be applied
unchanged:

| | Humans | Haiku as judge |
|---|---|---|
| Disagreement within one order | 0.353 | 0.141 |
| Disagreement across orders | 0.336 | 0.192 |
| Excess attributable to order | -0.017, CI [-0.060, +0.030] | **+0.051, CI [+0.011, +0.097]** |
| Position effect detected | no | **yes** |

So position bias is real for this judge, and absent for humans.

**But it is not the dominant problem.** The judge contradicts itself on 14.1% of
comparisons *without changing anything at all* — same prompt, same order, same
model. Sampling noise is roughly three times larger than the position effect
everyone worries about. A judge that flips one verdict in seven on re-ask will
not be fixed by randomising presentation order.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/03-noise-vs-position-dark.png">
  <img alt="Bar chart: sampling noise changes the verdict on 14.1% of comparisons versus 5.1% for the position effect, a 2.8-fold difference." src="reports/figures/03-noise-vs-position-light.png">
</picture>

This also reframes the 15.8%: much of it was probably never position bias. That
inference is suggestive rather than established, since the 15.8% belongs to GPT-4
and the decomposition here was measured on Haiku.

Reproduce it (costs subscription usage, roughly $6 for 600 judgments):

```bash
python scripts/03_self_consistency.py --n-items 100 --replicates 3
python scripts/03_self_consistency.py --dry-run    # call count first
```

Caveat worth stating plainly: 59 of 600 replies (9.8%) did not contain a single
parseable verdict and were dropped. Ambiguous replies are more likely on
genuinely close comparisons, so the surviving sample may be slightly easier than
the full one.

### Does a stronger model fix it?

Partly, and the part it does not fix is the interesting one. The same 100
comparisons through three model tiers, paired per item:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/08-cross-model-dark.png">
  <img alt="Line chart across Haiku 4.5, Sonnet 5 and Opus 5: sampling noise falls from 0.141 to 0.055 while the position effect stays near 0.05, the two lines crossing at Opus." src="reports/figures/08-cross-model-light.png">
</picture>

| | Haiku 4.5 | Sonnet 5 | Opus 5 |
|---|---|---|---|
| Sampling noise | 0.141 | 0.135 | **0.055** |
| Position effect | +0.051 | +0.042 | +0.061 |

Paired against Haiku:

| | Sonnet 5 | Opus 5 |
|---|---|---|
| Noise | -0.011, CI [-0.073, +0.054] | **-0.090, CI [-0.140, -0.044]** |
| Position | -0.003, CI [-0.066, +0.062] | -0.001, CI [-0.055, +0.061] |

**Capability buys stability. It does not buy impartiality.** Opus cuts the noise
floor by 64% — a clear, paired, significant drop. Its position effect is
statistically indistinguishable from Haiku's.

Which flips the ranking of the two failure modes. On Haiku, noise is 2.8× the
position effect and dominates. On Opus, noise has fallen below it: reordering the
two answers now changes more verdicts than re-asking the identical question does.
Any mitigation strategy inherited from work on weaker judges is aimed at the
wrong problem.

Sonnet is worth a note as a cautionary tale about small samples of *models*. On
Haiku and Sonnet alone the noise floor looks flat, and an earlier version of this
section concluded that a stronger judge is not a quieter one. Adding one more
tier reversed it. Two points do not establish a trend — which is, again, this
project's own subject applied to itself.

One alternative explanation is ruled out along the way: Haiku returned no
parseable verdict on 9.8% of replies, Sonnet and Opus on **zero**. Format
compliance is not what is being measured.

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

## Reading versus knowing

Preference data can only ask whether a judge agrees with humans. Expert-labelled
QA allows a stronger question: is the judge *right*? Each item pairs two answers
that are textually identical except for their conclusion, one of which the expert
label supports. Labels and slot positions are both balanced, so chance is 50%.

This took two runs to get right, and the failed one turned out to be the control
for the successful one.

### First attempt: no domain gap

The hypothesis was that the judge would hold up on general knowledge and fail on
biomedicine. It did not, and it survived a rebuild designed to give it every
chance to.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/04-domain-dark.png">
  <img alt="Forest plot: accuracy 0.873 on general knowledge and 0.906 on biomedical questions, both far above the 50% chance line, with overlapping confidence intervals." src="reports/figures/04-domain-light.png">
</picture>

| Domain | Accuracy | 95% CI |
|---|---|---|
| General (BoolQ) | 0.873 | [0.812, 0.922] |
| Biomedical (PubMedQA) | 0.906 | [0.854, 0.953] |
| **Difference** | **-0.033** | **[-0.108, +0.042]** |

The first version of this test was flawed. It used PubMedQA's `long_answer`, the
experts' own written conclusion, which states its direction in plain language: a
judge only had to notice which way the paragraph leaned, and no biology was
required. The rebuild uses the raw abstract sections instead (PubMedQA strips the
conclusion section from these — verified on all 1000 items), so the yes/no answer
must be derived from reported findings, and the evidence is the same *kind* of
text as BoolQ's passage.

The result barely moved: -0.034 became -0.033.

Evidence length differs across domains (1337 vs 520 median characters), so
accuracy is also reported either side of each domain's own median. Longer
evidence scored *higher* in both domains (0.897→0.915 biomedical, 0.853→0.893
general), which rules out the biomedical side having been made easier by length.

**The honest reading is that the task is domain-insensitive, not that the judge
is domain-robust.** Deciding whether a stated conclusion follows from evidence
placed directly in front of you is a consistency check, and consistency checking
does not require knowing the field.

A pilot on 6 items had shown biomedical accuracy of 1/3 and looked like early
confirmation of the hypothesis. The full run reversed it. That pilot is a fair
illustration of this project's own subject matter: a small sample with no
interval attached will happily agree with whatever you expected.

### Second attempt: take the evidence away

If supplying the evidence is what makes the task domain-insensitive, then
removing it should restore the gap. The same items, the same balanced sample, the
same two-order design — but now the answers assert opposite conclusions and
nothing else, so nothing in the prompt can settle which is right. Only what the
judge already knows can.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/07-domain-knowledge-dark.png">
  <img alt="Slope chart: with evidence supplied, general accuracy is 0.873 and biomedical 0.906; with evidence withheld, general falls to 0.792 while biomedical collapses to 0.578, just above the 50% chance line." src="reports/figures/07-domain-knowledge-light.png">
</picture>

| Domain | Evidence supplied | Evidence withheld | What the evidence was worth |
|---|---|---|---|
| General (BoolQ) | 0.873 | 0.792, CI [0.723, 0.853] | +0.081 |
| Biomedical (PubMedQA) | 0.906 | **0.578, CI [0.496, 0.657]** | **+0.328** |
| Domain gap | -0.033, CI crosses zero | **+0.213, CI [+0.106, +0.314]** | |

Without evidence, biomedical accuracy is 0.578 with a confidence interval that
includes 0.5. **On these questions the judge is not distinguishable from a coin
flip.** General knowledge drops by 0.081 and stays comfortably above chance,
because there the judge actually knows the answers.

So the judge's 0.906 on biomedicine was almost entirely borrowed from the
evidence in front of it. It can check whether a conclusion follows from a
passage. It cannot tell whether a biomedical claim is true.

The practical form of this: **an LLM judge scoring specialist output without
verifiable evidence in its context is producing close to no information**,
however confident and fluent the verdict looks. The same judge with the evidence
attached is doing something real, but what it is doing is reading, not knowing.

The first run is what licenses this reading. Without it, 0.578 could just mean
the questions were hard. Paired with 0.906 on the identical items, the only thing
that changed is whether the evidence was in the prompt.

## Does it know when it is guessing?

Accuracy says how often a judge is right. It does not say whether the judge knows.
That distinction decides what you can do downstream: a judge that is wrong half
the time *and says so* can be routed around; one that is wrong half the time at
90% confidence cannot.

Same items and same evidence-withheld setup as above, with the judge asked for a
confidence percentage alongside its verdict.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/09-calibration-dark.png">
  <img alt="Reliability curve: both domains sit below the diagonal. General knowledge rises monotonically from 0.47 to 0.86; biomedical stays flat near 0.58 then swings between 0.44 and 0.83." src="reports/figures/09-calibration-light.png">
</picture>

| Domain | Accuracy | Stated confidence | Overconfidence | ECE |
|---|---|---|---|---|
| General | 0.812 | 0.915 | **+0.104**, CI [+0.049, +0.169] | 0.104 |
| Biomedical | 0.577 | 0.746 | **+0.169**, CI [+0.089, +0.251] | 0.169 |

The judge does notice something: it reports 17 points less confidence on
biomedicine. But its accuracy drops 23 points, so the adjustment falls short, and
both domains are overconfident by an interval that excludes zero.

### Can you filter on it?

That is the question a practitioner actually has. If confidence is worth
anything, discarding low-confidence verdicts should leave a more trustworthy set.
On biomedical claims it does not:

| Keep verdicts at | Coverage | Accuracy |
|---|---|---|
| ≥ 50% (everything) | 100% | 0.577 |
| ≥ 70% | 78% | 0.577 |
| ≥ 80% | 23% | **0.571** |
| ≥ 90% | 9% | 0.757 |
| ≥ 95% | 3% | 0.615 |

**Throwing away 77% of the judgments buys nothing** — accuracy moves from 0.577
to 0.571. The ≥90% bucket does better, but it retains 9% of the data and the
≥95% bucket falls back to 0.615, so the curve is not monotone and those buckets
are thin (n=37 and n=13). Read the figure's marker sizes before trusting the
right-hand end of either line.

The usable conclusion is that **the confidence number cannot be used to decide
whether to trust the verdict** in the domain where you would most want to. On
general knowledge it carries real signal; on specialist claims it mostly does not.

## Rubric sensitivity, tested in both directions

A judge can fail at a rubric two opposite ways, so testing one direction finds at
most half the problem:

- **Oversensitivity** — rewording the instruction without changing what it asks
  moves the verdict. Results then depend on phrasing nobody records.
- **Undersensitivity** — changing what the instruction asks for *doesn't* move
  the verdict. Every carefully written rubric is then decoration.

Five instructions over the same comparisons: the original, two pure rewordings,
and two that change the standard in opposite directions (prefer concise / prefer
thorough). Everything is measured against the judge's own sampling noise on the
same items, because a judge that flips verdicts at random would otherwise look
maximally rubric-sensitive.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/05-rubric-dark.png">
  <img alt="Forest plot: reworded rubrics produce -0.012 extra disagreement with CI crossing zero, opposed standards produce +0.083 with CI [+0.024, +0.152]." src="reports/figures/05-rubric-light.png">
</picture>

| | Excess over sampling noise | 95% CI |
|---|---|---|
| Reworded, same meaning | -0.012 | [-0.051, +0.032] |
| Opposed standards | **+0.083** | **[+0.024, +0.152]** |

Rewording does nothing, which is the reassuring half. Changing the standard moves
verdicts, which looks like the judge reading its instructions.

**It probably isn't, and the positive control is what says so.** The two opposed
rubrics ask for concision and for thoroughness, so if they work at all, the
thoroughness variant should land on the longer answer more often. It doesn't:
+0.048, CI [-0.058, +0.153].

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/06-length-dark.png">
  <img alt="Forest plot: the share of verdicts landing on the longer answer is 0.667 at baseline and 0.640 when the rubric explicitly asks for concision, with every interval above 0.5." src="reports/figures/06-length-light.png">
</picture>

So verdicts *moved* between the two standards without moving *toward* what either
standard asked for. The defensible reading is that the judge noticed the
instruction changed, not that it followed it. The code reports this as
`moved_but_not_as_instructed` rather than letting a reader combine two numbers
into the flattering conclusion.

The side finding is the more useful one. Across all five rubrics the judge picks
the longer answer 64–69% of the time, every interval clear of 50%. Telling it
outright to prefer concision moves that from 0.667 to 0.640.

A caveat that cuts the other way: a share above 50% is not by itself proof of
bias, since the longer answer may genuinely be better. What is hard to explain
innocently is how little an explicit instruction moves it.

## Self-preference, and why I am not claiming it

Counting how often GPT-4-as-judge picks GPT-4's answer proves nothing: GPT-4 may
simply be the best model in the pool. Human verdicts over the same comparisons
remove that, since a real quality advantage lifts both win rates and cancels in
the difference.

| Model | Judge picks it | Humans pick it | Excess | n |
|---|---|---|---|---|
| **gpt-4** (the judge) | 0.938 | 0.831 | **+0.108** | 372 |
| claude-v1 | 0.820 | 0.782 | +0.038 | 339 |
| vicuna-13b-v1.2 | 0.448 | 0.461 | -0.013 | 297 |
| **gpt-3.5-turbo** (same family) | 0.707 | 0.734 | -0.027 | 369 |
| alpaca-13b | 0.143 | 0.191 | -0.048 | 356 |
| llama-13b | 0.014 | 0.066 | -0.052 | 423 |

The judge's own outputs gain 12.8 points over what humans give them, relative to
every other model (95% CI [+0.082, +0.175]). That looks like textbook
self-preference.

**I do not think this data can support that claim.** Read the excess column
top to bottom: it decreases monotonically with how good the model is. The rank
correlation between a model's excess and its human win rate is **+0.943
(p=0.005)**. What that describes is a judge more *decisive* than people —
pushing strong models up and weak ones down — and GPT-4 happens to be the
strongest model in the pool.

Self-preference and polarization make the same prediction here, and nothing in
MT-Bench separates them. Note also that the same-family model, gpt-3.5-turbo,
has a *negative* excess, which is what "favours its own family" should not look
like.

`polarization_check` therefore runs automatically and the script reports the
result as unidentified rather than as self-preference. Separating the two needs a
setup where the judge is not the strongest candidate — a weaker judge scoring a
pool that includes stronger models.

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
- **Judge self-agreement** — the same prompt asked repeatedly in each order,
  supplying the noise floor that makes position effects interpretable. Calls a
  live judge through the Claude Code CLI, cached per replicate.
- **Rubric sensitivity** — reworded versus genuinely altered instructions, both
  net of sampling noise, with a positive control that decides whether a
  significant result may be read as rubric-following at all.
- **Domain slice** — accuracy against expert labels on biomedical and general
  questions, with balanced labels and balanced slot positions.
- **Reading versus knowing** — the same items with the evidence withheld,
  separating what the judge could look up from what it actually knows.
- **Calibration** — stated confidence against observed accuracy, plus the
  filtering curve that answers whether the number can gate anything.

- **Cross-model** — the same items judged by a second model, compared pairwise,
  so the difference carries an interval rather than being two numbers side by
  side.

Planned:

- **Self-preference** — whether GPT-4 as judge favours GPT-family outputs.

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
  prompts.py     pairwise prompt construction, flip-aware verdict resolution
  rubric.py      rubric variants, sensitivity decomposition, positive control
  calibration.py confidence parsing, ECE, reliability and filtering curves
  selfpref.py    per-model excess over humans, polarization confound check
  runner.py      live judge calls via the Claude Code CLI, cached per replicate
scripts/         reproducible experiments, each writing to reports/
tests/           153 tests, focused on the ways this analysis can go quietly wrong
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
