"""judge-audit: diagnostics for LLM-as-a-judge reliability."""

from .data import load_mtbench, majority_human_verdict, Unit, TIE, TIE_INCONSISTENT
from .agreement import (
    judge_vs_human,
    human_ceiling,
    summarize_ceiling,
    AgreementResult,
)

__version__ = "0.1.0"

__all__ = [
    "load_mtbench",
    "majority_human_verdict",
    "Unit",
    "TIE",
    "TIE_INCONSISTENT",
    "judge_vs_human",
    "human_ceiling",
    "summarize_ceiling",
    "AgreementResult",
]
