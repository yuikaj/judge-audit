"""Building pairwise judging prompts from MT-Bench records.

The prompt is deliberately plain. Elaborate rubrics are themselves a variable
worth studying, but the baseline measurements here need an instruction that adds
as little of its own structure as possible, so that what is measured is the
judge rather than the prompt engineering around it.
"""

from __future__ import annotations

from .data import answer_text

#: The scoring instruction used by every experiment before rubric sensitivity was
#: studied. Kept verbatim as the default so previously cached judgments stay
#: valid — the cache is keyed on the prompt text, and changing a character here
#: would silently invalidate every judgment already paid for.
DEFAULT_INSTRUCTION = "Which answer is better? Reply with exactly one token: A, B, or TIE."

PAIRWISE_TEMPLATE = """A user asked:
{question}

Assistant A answered:
{answer_a}

Assistant B answered:
{answer_b}

{instruction}"""


def question_of(conversation: list[dict]) -> str:
    """First user message of a stored conversation."""
    for msg in conversation:
        if msg.get("role") == "user":
            return msg["content"]
    return ""


def build_pairwise_prompt(
    question: str,
    answer_a: str,
    answer_b: str,
    instruction: str = DEFAULT_INSTRUCTION,
) -> str:
    """Assemble a pairwise judging prompt.

    ``instruction`` is the scoring rubric. It defaults to the wording every
    earlier experiment used, so omitting it reproduces those prompts byte for
    byte and their cached judgments still apply.
    """
    return PAIRWISE_TEMPLATE.format(
        question=question.strip(),
        answer_a=answer_a.strip(),
        answer_b=answer_b.strip(),
        instruction=instruction.strip(),
    )


def prompt_from_record(rec: dict, flip: bool = False) -> str:
    """Build a prompt from one MT-Bench row.

    With ``flip``, the two answers swap presentation slots while the underlying
    pair stays the same. Comparing the verdict across both versions is what
    isolates position sensitivity, so the two prompts must differ in nothing else.
    """
    question = question_of(rec["conversation_a"])
    ans_a = answer_text(rec["conversation_a"])
    ans_b = answer_text(rec["conversation_b"])
    if flip:
        return build_pairwise_prompt(question, ans_b, ans_a)
    return build_pairwise_prompt(question, ans_a, ans_b)


def resolve_verdict(verdict: str | None, model_a: str, model_b: str, flip: bool) -> str | None:
    """Translate a slot verdict into a model name, accounting for the flip.

    Under ``flip`` the model shown in slot A is ``model_b``. Forgetting this
    inverts every flipped judgment and would turn a perfectly consistent judge
    into an apparently maximally inconsistent one.
    """
    if verdict is None:
        return None
    if verdict == "TIE":
        return "tie"
    first, second = (model_b, model_a) if flip else (model_a, model_b)
    return first if verdict == "A" else second
