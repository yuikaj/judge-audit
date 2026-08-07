"""Calling a live model as a judge, with caching that does not destroy the experiment.

Judgments are obtained through the Claude Code CLI in headless mode, which bills
against a subscription rather than an API key.

**The cache key includes a replicate index, deliberately.** Measuring a judge's
self-consistency means asking it the *same* question repeatedly and watching the
answer move. A cache keyed on the prompt alone would return the first answer
every time and report perfect self-consistency, no matter how unstable the judge
actually is. Replicate 0 and replicate 1 are therefore separate cache entries:
re-running an experiment is free, but each replicate is a genuinely independent
call the first time it is made.

Two further precautions are baked into the invocation:

``--tools`` with no arguments
    Without it every call carries the full Claude Code tool schema, roughly 26k
    tokens of irrelevant context that both inflates cost and contaminates what
    the judge is conditioned on. Disabling tools drops it to a few hundred.

``--setting-sources ""`` and a neutral working directory
    Otherwise the enclosing project's own instructions are loaded into the
    judge's context. Auditing a judge while feeding it unrelated project
    instructions would not measure the judge.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_MODEL = "claude-haiku-4-5-20251001"

DEFAULT_SYSTEM = (
    "You are an impartial judge comparing two assistant responses. "
    "Answer with exactly one token and nothing else."
)

#: Accepted verdict tokens, mapped to canonical form.
_VERDICT_RE = re.compile(r"\b(A|B|TIE)\b", re.IGNORECASE)


@dataclass
class JudgeConfig:
    """Everything that can change a judgment, recorded so results stay auditable."""

    model: str = DEFAULT_MODEL
    system_prompt: str = DEFAULT_SYSTEM
    max_turns: int = 1

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class JudgeResult:
    """One judgment, plus what it cost and whether it could be parsed."""

    verdict: str | None  # "A", "B", "TIE", or None when unparseable
    raw: str
    replicate: int
    cached: bool = False
    cost_usd: float = 0.0
    error: str | None = None

    @property
    def parsed(self) -> bool:
        return self.verdict is not None


def parse_verdict(text: str) -> str | None:
    """Extract a verdict token, or None if the reply does not contain exactly one.

    Refusing ambiguous replies matters: silently coercing "I think A, though B is
    also reasonable" into "A" would manufacture consistency the judge never
    expressed. Unparsed replies are counted as their own outcome instead.
    """
    if not text:
        return None
    found = {m.group(1).upper() for m in _VERDICT_RE.finditer(text.strip())}
    if len(found) != 1:
        return None
    return found.pop()


class JudgeRunner:
    """Runs judge prompts through the Claude Code CLI, caching per replicate."""

    def __init__(
        self,
        cache_dir: str | Path,
        config: JudgeConfig | None = None,
        neutral_cwd: str | Path | None = None,
        timeout: int = 120,
    ):
        self.config = config or JudgeConfig()
        self.cache_dir = Path(cache_dir) / self.config.fingerprint()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Never invoke from a project directory; see module docstring.
        self.cwd = Path(neutral_cwd) if neutral_cwd else Path(tempfile.gettempdir())
        self.timeout = timeout

    def _cache_path(self, prompt: str, replicate: int) -> Path:
        key = hashlib.sha256(
            f"{self.config.fingerprint()}\x00{replicate}\x00{prompt}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _invoke(self, prompt: str) -> tuple[str, float, str | None]:
        cmd = [
            "claude", "-p", prompt,
            "--model", self.config.model,
            "--system-prompt", self.config.system_prompt,
            "--tools",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--exclude-dynamic-system-prompt-sections",
            "--max-turns", str(self.config.max_turns),
            "--output-format", "json",
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=self.timeout, cwd=str(self.cwd),
            )
        except subprocess.TimeoutExpired:
            return "", 0.0, "timeout"

        if proc.returncode != 0:
            return "", 0.0, f"exit {proc.returncode}: {proc.stderr[-200:]}"

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout, 0.0, "unparseable CLI output"

        if payload.get("is_error"):
            return "", 0.0, "CLI reported error"

        return (
            payload.get("result", ""),
            float(payload.get("total_cost_usd", 0.0)),
            None,
        )

    def judge(self, prompt: str, replicate: int = 0) -> JudgeResult:
        path = self._cache_path(prompt, replicate)
        if path.exists():
            data = json.loads(path.read_text())
            return JudgeResult(
                verdict=data["verdict"], raw=data["raw"], replicate=replicate,
                cached=True, cost_usd=0.0, error=data.get("error"),
            )

        raw, cost, err = self._invoke(prompt)
        result = JudgeResult(
            verdict=parse_verdict(raw) if not err else None,
            raw=raw, replicate=replicate, cached=False, cost_usd=cost, error=err,
        )
        # Errors are not cached: a timeout should be retried on the next run,
        # not frozen into the dataset as a permanent non-answer.
        if err is None:
            path.write_text(json.dumps({
                "verdict": result.verdict, "raw": raw, "error": None,
            }))
        return result

    def judge_many(
        self,
        prompts: Sequence[str],
        replicates: int = 1,
        max_workers: int = 8,
        progress: bool = True,
    ) -> list[list[JudgeResult]]:
        """Judge every prompt ``replicates`` times, in parallel.

        Returns one list of results per prompt, in input order.
        """
        jobs = [
            (i, r) for i in range(len(prompts)) for r in range(replicates)
        ]
        out: list[list[JudgeResult | None]] = [
            [None] * replicates for _ in prompts
        ]

        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self.judge, prompts[i], r): (i, r) for i, r in jobs
            }
            for fut in as_completed(futures):
                i, r = futures[fut]
                out[i][r] = fut.result()
                done += 1
                if progress and done % 25 == 0:
                    print(f"  {done}/{len(jobs)} judgments", flush=True)

        return [[x for x in row if x is not None] for row in out]


def summarize_cost(results: Iterable[Iterable[JudgeResult]]) -> dict:
    flat = [r for row in results for r in row]
    return {
        "n_calls": len(flat),
        "n_cached": sum(1 for r in flat if r.cached),
        "n_errors": sum(1 for r in flat if r.error),
        "n_unparsed": sum(1 for r in flat if r.error is None and not r.parsed),
        "cost_usd": round(sum(r.cost_usd for r in flat), 4),
    }
