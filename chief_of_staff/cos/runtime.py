"""Shared runtime pieces: spend ledger, LLM call wrapper, failure injector."""
from __future__ import annotations

import threading
from collections import defaultdict

from .llm import parse_json
from .models import BudgetExceeded


class Ledger:
    """Counts every LLM call and its (estimated) cost; enforces the run budget."""

    def __init__(self, budget: dict):
        self.max_usd = budget["max_usd"]
        self.max_calls = budget["max_llm_calls"]
        self.usd = 0.0
        self.calls = 0
        self.in_tokens = self.out_tokens = 0
        self.by_task = defaultdict(float)
        self.by_model = defaultdict(lambda: {"calls": 0, "usd": 0.0})
        self._lock = threading.Lock()

    def reserve(self) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"call cap {self.max_calls} reached")
            if self.usd >= self.max_usd:
                raise BudgetExceeded(f"spend cap ${self.max_usd:.2f} reached (${self.usd:.4f} used)")
            self.calls += 1

    def add(self, task_id: str, model: str, usd: float, in_tok: int, out_tok: int) -> None:
        with self._lock:
            self.usd += usd
            self.in_tokens += in_tok
            self.out_tokens += out_tok
            self.by_task[task_id] += usd
            self.by_model[model]["calls"] += 1
            self.by_model[model]["usd"] += usd


class Ctx:
    """What every worker gets: config, router, LLM, plan access, and a budgeted `call`."""

    def __init__(self, cfg, router, llm, store, ledger, html_path, as_of):
        self.cfg, self.router, self.llm, self.store, self.ledger = cfg, router, llm, store, ledger
        self.html_path, self.as_of = html_path, as_of
        self.pol = cfg["policies"]
        self.plan = None

    def extract(self) -> dict:
        for t in self.plan.tasks.values():
            if t.type == "extract" and t.result:
                return t.result
        raise LookupError("no extract result available")

    def call(self, *, role, tier, system, prompt, task_id, task_type=None, meta=None, max_tokens=8000, tools=None) -> dict:
        """One budgeted LLM call. Returns parsed JSON, or {'_parse_error': ...} so the reviewer can reject it."""
        self.ledger.reserve()
        model = self.router.model_id(tier)
        resp = self.llm.complete(model=model, system=system, prompt=prompt, max_tokens=max_tokens,
                                 effort=self.router.effort(tier), tools=tools, role=role, task_type=task_type,
                                 meta={**(meta or {}), "tier": tier})
        usd = self.router.cost_usd(tier, resp.in_tokens, resp.out_tokens)
        self.ledger.add(task_id, model, usd, resp.in_tokens, resp.out_tokens)
        self.store.event("llm_call", task=task_id, role=role, tier=tier, model=model,
                         in_tokens=resp.in_tokens, out_tokens=resp.out_tokens, usd=round(usd, 6),
                         simulated=self.llm.is_mock)
        try:
            return parse_json(resp.text)
        except ValueError:
            return {"_parse_error": resp.text[:200]}


class Injector:
    """Failure injection for demos and tests: 'TYPE:KIND:N' = first N attempts of TYPE fail with KIND.
    KIND: transient (rate limit), tool (broken tool), bad (corrupt output), flaw (semantic flaw only a reviewer sees)."""
    KINDS = {"transient", "tool", "bad", "flaw"}

    def __init__(self, specs=None):
        self._left: dict = {}
        self._lock = threading.Lock()
        for s in specs or []:
            ttype, kind, n = s.split(":")
            if kind not in self.KINDS:
                raise ValueError(f"unknown injection kind {kind!r}; use one of {sorted(self.KINDS)}")
            self._left.setdefault(ttype, []).append([kind, int(n)])

    def __bool__(self):
        return bool(self._left)

    def take(self, task_type: str):
        with self._lock:
            for slot in self._left.get(task_type, []):
                if slot[1] > 0:
                    slot[1] -= 1
                    return slot[0]
        return None
