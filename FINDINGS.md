# Auditing the judge

*What a careful look at LLM-as-a-judge reliability actually shows, and which
number the field is watching too closely.*

Wei (Violet) Jiang · [judge-audit](https://github.com/yuikaj/judge-audit)

---

Using a language model to score another model's output has become routine. Model
cards cite it, leaderboards run on it, and post-training pipelines optimise
against it. What has not become routine is asking whether the judge is any good.

The question is awkward because it is recursive: grading the grader seems to
require a grader. But it does not, quite. Two public datasets — MT-Bench, which
ships GPT-4's pairwise verdicts alongside 3,355 human verdicts over the same
comparisons, and expert-labelled QA sets where correctness is not a matter of
taste — are enough to measure several things a judge can get wrong.

Six findings follow. The first is a caution about how these comparisons are
usually framed. The second is, I think, the one that matters most in practice.
The third began as a result that contradicted my hypothesis, and became the more
interesting finding precisely because of how it failed. The fourth asks whether
the rubric you write is read at all, the fifth whether the judge knows when it is
guessing, and the sixth is a result I decided not to claim.

## 1. "The judge agrees with humans as well as humans do" is an artifact

The standard reassurance about LLM judges is that their agreement with human
raters approaches human-human agreement. On MT-Bench, that reassurance
reproduces easily. GPT-4 reaches Cohen's κ of 0.593 against the human majority
verdict; human annotators, compared with one another, manage 0.440. The judge
appears to clear the human ceiling comfortably.

The comparison is rigged, though not on purpose. The judge is scored against an
*aggregated majority verdict*, while each human is scored against *another single
human*. Majority votes are smoothed by aggregation; individual annotators are
not. The judge is being graded against a quieter target.

Score both sides the same way — each human held out and compared against the
consensus of the others, the judge compared against those identical labels — and
the ranking inverts:

| | Humans | GPT-4 |
|---|---|---|
| Common framing | 0.440 | **0.593** |
| Matched framing | **0.663** | 0.641 |

And then, because the 2,155 leave-one-out comparisons are not independent — the
same question contributes one row per annotator — the difference needs an
interval that resamples *questions* rather than rows. It comes out at -0.022,
95% CI [-0.061, +0.016].

So the defensible statement is neither "the judge beats humans" nor "the judge is
worse." It is that **this data cannot distinguish GPT-4 from a single human
annotator**, and that the widely repeated stronger claim is an artifact of an
asymmetric comparison.

Worth noting how thin the usual ceiling is, too. MT-Bench averages 1.85
annotators per comparison, so only three annotator pairs share enough items to
compare directly. A headline number resting on three pairs deserves more scrutiny
than it usually gets.

## 2. Everyone is watching position bias. Sampling noise is three times bigger.

Position bias — a judge preferring whichever answer it sees first — is the
best-known failure mode, and there is a small industry of mitigations for it:
randomise the order, run both orders, average.

MT-Bench marks 15.8% of GPT-4's verdicts as self-contradictory across
presentation orders. That number gets quoted. It should not be, at least not on
its own, because the dataset never asks the judge the same question twice in the
*same* order. Without that baseline, an unstable judge and a position-sensitive
judge are indistinguishable.

So I measured the baseline. Asking a live judge (Claude Haiku 4.5) 100
comparisons three times in each order, and applying the same decomposition used
for the human annotators:

| | Humans | Judge |
|---|---|---|
| Disagreement within one order | 0.353 | 0.141 |
| Disagreement across orders | 0.336 | 0.192 |
| Excess attributable to order | -0.017, CI [-0.060, +0.030] | **+0.051, CI [+0.011, +0.097]** |

Two things fall out.

Position bias is real for the judge and undetectable for humans. Humans, on this
evidence, simply do not care which answer came first — the cross-order
disagreement is no higher than the disagreement between two people who saw the
*same* order.

But the judge changes its verdict on **14.1% of comparisons with nothing changed
at all**. Same prompt, same order, same model. That is nearly three times the
position effect.

This reorders the priorities. Randomising presentation order addresses the
smaller problem. A judge that flips one verdict in seven on a re-ask needs
repeated sampling and an explicit stability threshold, and a leaderboard built on
single-shot judgments carries noise that no amount of order-balancing removes.

It also casts the famous 15.8% in a different light: much of it was probably
never position bias. I want to be careful here — the 15.8% is GPT-4 and my
decomposition is Haiku, so that is an inference, not a result.

The obvious reply is to use a better judge. That works for half the problem.

Three model tiers, same 100 items, paired per item:

| | Haiku 4.5 | Sonnet 5 | Opus 5 |
|---|---|---|---|
| Sampling noise | 0.141 | 0.135 | **0.055** |
| Position effect | +0.051 | +0.042 | +0.061 |

Against Haiku, Opus cuts the noise floor by 64% (paired -0.090, CI [-0.140,
-0.044]) and changes the position effect not at all (-0.001, CI [-0.055,
+0.061]).

**Capability buys stability. It does not buy impartiality.**

That reverses which failure mode matters. On Haiku, noise is 2.8× the position
effect. On Opus it has fallen *below* it — reordering the two answers now changes
more verdicts than re-asking the identical question. Mitigation strategies
carried over from work on weaker judges are aimed at the wrong problem.

I should flag how I nearly got this wrong. Measured on Haiku and Sonnet alone the
noise floor looks flat, and I wrote exactly that: a stronger judge is not a
quieter one. Adding a third tier reversed it. Two points are not a trend, which
is the same lesson as the six-item pilot in the next section, arriving from a
different direction.

One alternative explanation dies here: Haiku returned no parseable verdict on
9.8% of replies, Sonnet and Opus on zero. Format compliance is not what is being
measured.

## 3. The judge can read. It cannot tell.

Preference data can only ask whether a judge agrees with people. Expert-labelled
QA allows a better question: is the judge *right*?

I built a contrastive test. Each item pairs two answers that are textually
identical except for their conclusion — same evidence, same length, same style —
one of which the expert label supports. Labels are balanced 50/50 so a judge with
a standing preference for "yes" scores at chance, and every item is judged in
both slot arrangements so position bias cannot be converted into apparent
accuracy. Biomedical items come from PubMedQA; BoolQ supplies a general-knowledge
control.

I expected the judge to hold up on general knowledge and fall apart on
biomedicine. It did not:

| Domain | Accuracy | 95% CI |
|---|---|---|
| General (BoolQ) | 0.873 | [0.812, 0.922] |
| Biomedical (PubMedQA) | 0.906 | [0.854, 0.953] |
| Difference | -0.033 | [-0.108, +0.042] |

My first version of this test was genuinely flawed: it used PubMedQA's
`long_answer`, which is the experts' own written conclusion and states its
direction in plain language. A judge could score well by noticing which way the
paragraph leaned, without knowing any biology. I rebuilt it on the raw abstract
sections, from which the conclusion has to be derived — and the result moved from
-0.034 to -0.033.

The honest reading is not that the judge is domain-robust. It is that **the task
was never domain-sensitive**. Deciding whether a stated conclusion follows from
evidence placed directly in front of you is a consistency check, and consistency
checking does not require knowing the field.

One more thing belongs in the record. A six-item pilot had shown biomedical
accuracy of 1/3 and looked like early confirmation of my hypothesis. The full run
reversed it. A small sample with no interval attached will agree with whatever
you expected — which is, after all, this project's own subject.

### Removing the evidence

If supplying the evidence is what made the task domain-insensitive, removing it
should bring the gap back. Same items, same balanced sample, same two-order
design — but now the two answers assert opposite conclusions and nothing else.
Nothing in the prompt can settle which is right. Only what the judge already
knows can.

| Domain | Evidence supplied | Evidence withheld | Evidence was worth |
|---|---|---|---|
| General (BoolQ) | 0.873 | 0.792, CI [0.723, 0.853] | +0.081 |
| Biomedical (PubMedQA) | 0.906 | **0.578, CI [0.496, 0.657]** | **+0.328** |
| Domain gap | -0.033, crosses zero | **+0.213, CI [+0.106, +0.314]** | |

Biomedical accuracy without evidence is 0.578, with an interval that includes
0.5. **On these questions the judge is not distinguishable from a coin flip.**
General knowledge falls by 0.081 and stays well above chance, because there it
genuinely knows the answers.

The 0.906 was borrowed. Nearly all of the judge's biomedical competence came from
the passage in front of it, not from anything it knew. It can check whether a
conclusion follows from evidence. It cannot tell whether a biomedical claim is
true.

The practical version: **an LLM judge scoring specialist output without
verifiable evidence in its context is producing close to no information**,
however fluent and confident the verdict reads. Give it the evidence and it is
doing something real — but what it is doing is reading, not knowing, and those
fail in different places.

The failed first attempt is what licenses this conclusion. On its own, 0.578
might only mean the questions were hard. Paired with 0.906 on the identical
items, the sole difference is whether the evidence was in the prompt. The
experiment I got wrong became the control for the one I got right.

## 4. The rubric barely matters, and the control is what proves it

Evaluation rubrics get written carefully. It is worth asking whether the judge
reads them. There are two opposite ways it can fail, and testing one direction
finds at most half the problem: rewording an instruction without changing what it
asks should not move the verdict, and changing what it asks should.

Five instructions over the same 50 comparisons — the original, two pure
rewordings, and two opposed standards (prefer concise / prefer thorough) — each
repeated three times so the judge's own noise can be subtracted:

| | Excess over sampling noise | 95% CI |
|---|---|---|
| Reworded, same meaning | -0.012 | [-0.051, +0.032] |
| Opposed standards | +0.083 | [+0.024, +0.152] |

The first row is reassuring: incidental phrasing does not move this judge. The
second row looks like the judge reading its instructions.

I don't think it is, and the reason is the positive control. If "prefer concise"
and "prefer thorough" do anything at all, the thorough variant should land on the
longer answer more often than the concise one. The shift is +0.048, CI [-0.058,
+0.153] — indistinguishable from nothing.

So verdicts moved *between* the two standards without moving *toward* what either
standard asked for. The judge noticed that the instruction changed; there is no
evidence it followed it. Without the control I would have reported a significant
result and called it rubric-following, which is exactly the mistake this project
keeps finding in other people's setups.

The side finding is the more practical one:

| Rubric | Share of verdicts on the longer answer | 95% CI |
|---|---|---|
| baseline | 0.667 | [0.552, 0.785] |
| reworded 1 | 0.681 | [0.562, 0.792] |
| reworded 2 | 0.691 | [0.571, 0.809] |
| "prefer thorough" | 0.680 | [0.565, 0.779] |
| **"prefer concise"** | **0.640** | **[0.527, 0.760]** |

Every interval clears 50%, and telling the judge outright to prefer concision
moves it from 0.667 to 0.640. A share above 50% is not by itself evidence of
bias — the longer answer may genuinely be better — but it is hard to explain
innocently how little an explicit instruction moves it.

## 5. It does not know when it is guessing

A judge that is wrong half the time and reports low confidence can be routed
around. One that is wrong half the time at 90% confidence cannot. So I asked the
judge for a confidence percentage alongside each verdict, on the same
evidence-withheld items.

| Domain | Accuracy | Stated confidence | Overconfidence |
|---|---|---|---|
| General | 0.812 | 0.915 | +0.104, CI [+0.049, +0.169] |
| Biomedical | 0.577 | 0.746 | +0.169, CI [+0.089, +0.251] |

It notices something — 17 points less confidence on biomedicine — but accuracy
drops 23 points, so the adjustment is not enough. Both domains are overconfident
by an interval excluding zero.

The practical question is whether the number can gate anything. Keeping only
biomedical verdicts above a confidence bar:

| Keep at | Coverage | Accuracy |
|---|---|---|
| ≥ 50% | 100% | 0.577 |
| ≥ 70% | 78% | 0.577 |
| ≥ 80% | 23% | 0.571 |
| ≥ 90% | 9% | 0.757 |
| ≥ 95% | 3% | 0.615 |

**Discarding 77% of the judgments changes accuracy from 0.577 to 0.571.** The
≥90% bucket looks better but holds 9% of the data, and ≥95% falls back to 0.615 —
the curve is not monotone and the top buckets are thin (n=37, n=13).

So the confidence number cannot be used to decide whether to trust the verdict,
in exactly the domain where you would most want to. On general knowledge it
carries real signal. On specialist claims it is close to decoration.

## 6. A result I decided not to claim

The last experiment was meant to test self-preference: does GPT-4-as-judge favour
its own outputs? Comparing the judge's win rate for each model against the
humans' win rate for the same model — which cancels genuine quality — the judge's
own answers gain 12.8 points relative to every other model, 95% CI [+0.082,
+0.175].

That is a clean, significant, publishable-looking number, and I do not believe it.

The excess declines monotonically with model quality: +0.108 for gpt-4, +0.038
for claude-v1, down to -0.052 for llama-13b. The rank correlation between excess
and human win rate is +0.943 (p=0.005). That pattern is exactly what you get from
a judge that is simply more *decisive* than people, pushing strong models up and
weak ones down — and GPT-4 is the strongest model in the pool, so the two
explanations predict the same thing.

The same-family model points the other way too: gpt-3.5-turbo has a *negative*
excess. A judge favouring its own family should not do that.

So the code runs a confound check and reports the result as unidentified. Testing
this properly needs a setup the dataset does not contain: a weaker judge scoring a
pool that includes models stronger than itself.

I am including this because the temptation not to is the whole point. A
significant effect with a tight interval, on the most quotable question in the
field, and the honest answer is that the experiment does not identify it.

## What makes these numbers trustworthy

Four habits do most of the work, and each of them changed a conclusion here.

**Report a ceiling, not a target.** Agreement with humans means nothing without
knowing how well humans agree with each other on the same items. The gap between
0.593-beats-0.440 and 0.641-versus-0.663 is entirely a question of what the two
sides were compared against.

**Resample the right unit.** Leave-one-out rows sharing a question are correlated
by construction. Bootstrapping rows instead of questions would have narrowed the
interval enough to make a null result look significant.

**Refuse to report an uninterpretable number.** Run the directional
position-bias metric on MT-Bench's GPT-4 split without per-item balancing and it
returns a 10.6% first-position win rate with a tight interval, [0.092, 0.121] —
apparently an overwhelming preference for the second position. It is an artifact
of frozen slot assignment: llama-13b appears first 800 times and never second,
claude-v1 the reverse, so the answer shown first is usually the weaker one. The
metric is describing the experiment's design. In the code this now raises a
`confounded` flag instead of returning the number, because a tight confidence
interval around a meaningless quantity is still meaningless.

**Ship a positive control with any manipulation.** The opposed rubrics produced a
clearly significant effect. The control showed they never shifted verdicts toward
what they asked for, which turns "the judge follows rubrics" into "the judge
noticed something changed." A manipulation without a control cannot distinguish
those, and only one of them is worth reporting.

## Limits

The live measurements cover three judges (Claude Haiku 4.5, Sonnet 5 and Opus 5),
all from one model family. Whether the noise floor looks the same on GPT-4 or Gemini
is untested, and the 15.8% figure quoted above is GPT-4's, so the cross-family
question is genuinely open.

Unparseable replies were dropped throughout: 59 of 600 (9.8%) in the
self-consistency run, 84 of 750 (11.2%) under the rubric variants. Ambiguous
replies are likelier on genuinely close comparisons, so the surviving samples may
skew easy.

The rubric experiment used 50 comparisons, so its intervals are wide; the
positive control failing is consistent both with the manipulation being weak and
with the judge disregarding it. Distinguishing those needs stronger manipulations
than a single clause.

Judgments run through a subscription CLI rather than a pinned API version, so
exact reproduction depends on model drift. Every result file records the model
ID and full call configuration.

## Reproducing

```bash
pip install -e ".[dev]"
python scripts/01_agreement.py          # free
python scripts/02_position.py           # free
python scripts/03_self_consistency.py   # ~$6 of model usage
python scripts/04_domain.py             # ~$7, half served from cache on re-runs
python scripts/05_rubric.py             # ~$7, baseline variant reuses cache
python scripts/06_domain_knowledge.py   # ~$3, short prompts
python scripts/07_cross_model.py        # free, reads cached judgments
python scripts/08_calibration.py        # ~$4, short prompts
python scripts/09_self_preference.py    # free, MT-Bench judgments only
pytest                                  # 153 tests
```

Judgments are cached per replicate, so re-running an analysis costs nothing;
only new items or additional replicates trigger calls.
