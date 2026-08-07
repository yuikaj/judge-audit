"""judge-audit: diagnostics for LLM-as-a-judge reliability."""

from .data import load_mtbench, majority_human_verdict, Unit, TIE, TIE_INCONSISTENT
from .agreement import (
    judge_vs_human,
    human_ceiling,
    human_loo_ceiling,
    loo_showdown,
    bootstrap_gap,
    summarize_ceiling,
    AgreementResult,
)
from .position import (
    position_instability,
    first_position_advantage,
    judge_self_inconsistency,
    slot_balance,
    disagreement_decomposition,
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
    "human_loo_ceiling",
    "loo_showdown",
    "bootstrap_gap",
    "summarize_ceiling",
    "AgreementResult",
    "position_instability",
    "first_position_advantage",
    "judge_self_inconsistency",
    "slot_balance",
    "disagreement_decomposition",
]
