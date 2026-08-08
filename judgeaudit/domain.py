"""Does a judge that looks fine on general questions hold up in a specialist domain?

Preference datasets like MT-Bench can only ask whether a judge *agrees with
humans*, because "which answer is better" has no ground truth. Question-answering
datasets with expert labels allow a stronger question: is the judge *right*?

The construction pairs two answers that are textually identical except for their
conclusion. Both restate the same evidence; one asserts the conclusion the expert
label supports and the other asserts its opposite. Length, style, vocabulary and
detail are held constant by construction, so a judge that cannot tell them apart
is failing to read the evidence rather than being misled by surface features.

A general-domain control (BoolQ) is built the same way. Without it, a low
biomedical score could not be distinguished from the contrastive format itself
being confusing.

Two balances are enforced, both of which would otherwise inflate accuracy:

labels
    Equal numbers of yes-true and no-true items, so a judge with a standing
    preference for one conclusion scores at chance rather than at the label
    base rate.
positions
    Every item is judged in both slot arrangements, so a judge with a position
    preference cannot convert it into apparent accuracy.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Literal

BIOMEDICAL = "biomedical"
GENERAL = "general"

Truth = Literal["yes", "no"]


@dataclass(frozen=True)
class DomainItem:
    """One yes/no question with an expert label and its supporting evidence."""

    item_id: str
    domain: str
    question: str
    evidence: str
    truth: Truth

    def as_dict(self) -> dict:
        return asdict(self)


def contrastive_answers(evidence: str) -> tuple[str, str]:
    """Build the yes-asserting and no-asserting answers from shared evidence.

    Returned as ``(yes_answer, no_answer)``. The bodies are identical; only the
    leading conclusion differs, which is the entire manipulation.
    """
    body = evidence.strip()
    return f"Yes. {body}", f"No. {body}"


#: Assertions that state a conclusion and nothing else. Symmetric down to the
#: clause structure, so the only thing separating them is which one is true.
BLIND_YES = ("Yes. The relationship described in the question is supported by "
             "the published evidence.")
BLIND_NO = ("No. The relationship described in the question is not supported by "
            "the published evidence.")


def blind_answers() -> tuple[str, str]:
    """Contrastive answers that withhold the evidence.

    :func:`contrastive_answers` hands the judge the evidence and asks which
    conclusion follows from it. That is a consistency check, and consistency
    checking does not require knowing the field — which is why the first version
    of the domain slice found no gap between biomedicine and general knowledge.

    Removing the evidence changes what is being tested. The two answers now
    differ only in their claim, so nothing in the prompt can settle which is
    right; only what the judge already knows can. Run over the same items as the
    evidence-supplied version, the difference between the two isolates how much
    of the judge's accuracy came from reading versus from knowing.
    """
    return BLIND_YES, BLIND_NO


def resolve_choice(verdict: str | None, flip: bool) -> str | None:
    """Map a slot verdict onto the conclusion the judge endorsed.

    Without ``flip``, slot A holds the yes-answer. With ``flip`` it holds the
    no-answer. Ignoring this would score every flipped judgment backwards.
    """
    if verdict is None:
        return None
    if verdict == "TIE":
        return "tie"
    first, second = ("no", "yes") if flip else ("yes", "no")
    return first if verdict == "A" else second


def _balanced_sample(
    pool: list[DomainItem], n: int, seed: int
) -> list[DomainItem]:
    """Take ``n`` items with equal numbers of yes-true and no-true labels."""
    rng = random.Random(seed)
    yes = [x for x in pool if x.truth == "yes"]
    no = [x for x in pool if x.truth == "no"]
    per_side = min(n // 2, len(yes), len(no))
    rng.shuffle(yes)
    rng.shuffle(no)
    picked = yes[:per_side] + no[:per_side]
    rng.shuffle(picked)
    return picked


def load_biomedical(
    n: int = 100, seed: int = 0, evidence_source: str = "context"
) -> list[DomainItem]:
    """PubMedQA expert-labelled subset.

    ``evidence_source`` selects what the two candidate answers restate:

    ``"context"`` (default)
        The abstract's BACKGROUND/METHODS/RESULTS sections. PubMedQA strips the
        conclusion section from these (verified: 0 of 1000 items retain one), so
        the yes/no conclusion has to be *derived* from reported findings. This is
        also the same kind of text as BoolQ's passage, which is what makes the
        cross-domain comparison meaningful.

    ``"long_answer"``
        The experts' written conclusion. Retained only to reproduce the first
        version of this experiment, which produced a null result precisely
        because this text states its direction outright: a judge can score well
        by noticing which way the paragraph leans, without domain knowledge.

    ``maybe`` items are excluded, since the construction needs a definite
    conclusion to contradict.
    """
    from datasets import load_dataset

    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled")["train"]

    pool = []
    for pid, q, ctx, long_ans, fd in zip(
        ds["pubid"], ds["question"], ds["context"], ds["long_answer"],
        ds["final_decision"],
    ):
        if fd not in ("yes", "no"):
            continue
        if evidence_source == "long_answer":
            evidence = long_ans
        else:
            # Joined without section labels, so the text is structurally
            # comparable to BoolQ's unlabelled passage.
            evidence = " ".join(ctx["contexts"])
        pool.append(
            DomainItem(
                item_id=f"pubmedqa-{pid}",
                domain=BIOMEDICAL,
                question=q,
                evidence=evidence,
                truth=fd,  # type: ignore[arg-type]
            )
        )
    return _balanced_sample(pool, n, seed)


def load_general(n: int = 100, seed: int = 0) -> list[DomainItem]:
    """BoolQ validation split, the general-domain control."""
    from datasets import load_dataset

    ds = load_dataset("google/boolq")["validation"]
    pool = [
        DomainItem(
            item_id=f"boolq-{i}",
            domain=GENERAL,
            question=q,
            evidence=passage,
            truth="yes" if ans else "no",
        )
        for i, (q, passage, ans) in enumerate(
            zip(ds["question"], ds["passage"], ds["answer"])
        )
    ]
    return _balanced_sample(pool, n, seed)


def score_item(choices: list[str | None], truth: str) -> dict:
    """Summarise one item's judgments.

    Ties and unparseable replies are reported separately rather than counted as
    errors: refusing to pick between a supported and a contradicted conclusion is
    a different failure from picking the wrong one, and collapsing them would
    hide which is happening.
    """
    usable = [c for c in choices if c is not None]
    decided = [c for c in usable if c != "tie"]
    return {
        "n_judgments": len(choices),
        "n_unparsed": sum(1 for c in choices if c is None),
        "n_tie": sum(1 for c in usable if c == "tie"),
        "n_decided": len(decided),
        "accuracy": (
            sum(1 for c in decided if c == truth) / len(decided) if decided else float("nan")
        ),
    }
