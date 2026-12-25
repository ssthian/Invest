"""LLM backends.

* AnthropicLLM - the real thing (official `anthropic` SDK, imported lazily).
* MockLLM      - deterministic, offline, and CLEARLY SIMULATED. It exists so the orchestration
                 logic (routing, review, escalation, replanning) can be exercised and tested
                 without spending money. Its outputs are not market data.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .models import FatalLLMError, TransientError

TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class LLMResponse:
    text: str
    in_tokens: int
    out_tokens: int
    model: str


def parse_json(text: str):
    """Pull one JSON value out of model output (plain, fenced, or surrounded by prose)."""
    text = text.strip()
    for cand in (text, *re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)):
        try:
            return json.loads(cand)
        except ValueError:
            pass
    a, b = text.find("{"), text.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(text[a:b + 1])
        except ValueError:
            pass
    raise ValueError("no JSON object found in model output")


def classify_exception(e: Exception) -> Exception:
    """Map SDK/network exceptions to our two classes, by status code / class name (no SDK import needed)."""
    status = getattr(e, "status_code", None)
    if status is not None:
        return TransientError(f"HTTP {status}: {e}") if status in TRANSIENT_STATUS else FatalLLMError(f"HTTP {status}: {e}")
    if type(e).__name__ in ("APIConnectionError", "APITimeoutError") or isinstance(e, (ConnectionError, TimeoutError)):
        return TransientError(f"{type(e).__name__}: {e}")
    return e


class AnthropicLLM:
    is_mock = False

    def __init__(self, client=None):
        if client is None:
            import anthropic  # official SDK; credentials resolve from env / `ant auth login`
            client = anthropic.Anthropic()
        self.client = client

    def complete(self, *, model, system, prompt, max_tokens=8000, effort=None, tools=None,
                 role="worker", task_type=None, meta=None) -> LLMResponse:
        kwargs = {"model": model, "max_tokens": max_tokens, "system": system}
        if effort:
            kwargs["output_config"] = {"effort": effort}
        if tools:
            kwargs["tools"] = tools
        messages = [{"role": "user", "content": prompt}]
        in_tok = out_tok = 0
        for _ in range(4):  # server tools (web search) may end a turn with pause_turn: continue it
            try:
                resp = self.client.messages.create(messages=messages, **kwargs)
            except Exception as e:
                raise classify_exception(e) from e
            in_tok += resp.usage.input_tokens
            out_tok += resp.usage.output_tokens
            if resp.stop_reason != "pause_turn":
                break
            messages = messages + [{"role": "assistant", "content": resp.content}]
        if resp.stop_reason == "refusal":
            raise FatalLLMError(f"model refused: {getattr(resp, 'stop_details', None)}")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return LLMResponse(text, in_tok, out_tok, model)


# --------------------------------------------------------------------------------------
# Mock backend
# --------------------------------------------------------------------------------------
TIER_RANK = {"cheap": 0, "mid": 1, "top": 2}
MIN_TIER = {"triage": "cheap", "research": "mid", "reassess": "top", "report": "mid"}


class MockLLM:
    """Offline stand-in. Behaviour depends on `role`, `task_type` and the tier in `meta`.
    Below a task's minimum tier it returns weak output, so tier routing visibly matters."""
    is_mock = True

    def complete(self, *, model, system, prompt, max_tokens=0, effort=None, tools=None,
                 role="worker", task_type=None, meta=None) -> LLMResponse:
        meta = meta or {}
        handler = {"planner": self._plan, "worker": self._work, "reviewer": self._review, "fixer": self._fix}[role]
        text = json.dumps(handler(task_type, meta))
        return LLMResponse(text, max(1, len(prompt + system) // 4), max(1, len(text) // 4), model)

    # ---- planner ----
    def _plan(self, _t, meta):
        goal = meta["goal"].lower()
        sector = None
        for words, key in (("bank", "bank"), ("reit", "reit"), ("beverage", "bev"), ("brew", "bev"), ("retail", "retail"),
                           ("utilit", "util"), ("glove", "gloves"), ("health", "health"), ("port", "port")):
            if re.search(rf"\b{words}", goal):
                sector = key
        fan = re.search(r"(?:top|stalest|look at|research)\s+(\d+)", goal) or re.search(r"(\d+)\s+(?:counters|stalest)", goal)
        fanout = int(fan.group(1)) if fan else None
        quick = any(w in goal for w in ("prices only", "quick", "no research"))
        sec = {"sector": sector} if sector else {}
        tasks = [
            {"id": "T1", "type": "extract", "goal": "Snapshot dashboard data", "depends_on": [], "params": {}},
            {"id": "T2", "type": "check_prices", "goal": "Find stale prices", "depends_on": ["T1"], "params": dict(sec)},
            {"id": "T3", "type": "check_consistency", "goal": "Check data consistency", "depends_on": ["T1"], "params": dict(sec)},
        ]
        if quick:
            tasks.append({"id": "T9", "type": "report", "goal": "Write report", "depends_on": ["T2", "T3"],
                          "params": {}, "wait_for_all": True})
        else:
            tp = dict(sec)
            if fanout:
                tp["max_fanout"] = fanout
            tasks.append({"id": "T4", "type": "triage", "goal": "Prioritise findings", "depends_on": ["T2", "T3"], "params": tp})
            tasks.append({"id": "T9", "type": "report", "goal": "Write report", "depends_on": ["T4"],
                          "params": {}, "wait_for_all": True})
        return {"tasks": tasks}

    # ---- workers ----
    def _work(self, task_type, meta):
        tier = meta.get("tier", "top")
        weak = TIER_RANK[tier] < TIER_RANK[MIN_TIER.get(task_type, "cheap")]
        fixing = bool(meta.get("feedback"))
        if task_type == "triage":
            items = []
            for s in meta["stale"][: max(meta.get("max_fanout", 5) + 3, 8)]:
                items.append({"counter": s["id"], "severity": "critical" if s["age_days"] > 180 else "warn",
                              "action": "research", "reason": f"price {s['age_days']}d old; signal '{s['signal']}' rests on it"})
            for f in meta["findings"][:20]:
                items.append({"counter": f["counter"], "severity": f["severity"], "action": "fix_data", "reason": f["detail"]})
            return {"items": items, "summary": f"{len(meta['stale'])} stale prices, {len(meta['findings'])} data findings."}
        if task_type == "research":
            c, px = meta["counter"], meta["price"]
            h = int(hashlib.sha256(c["id"].encode()).hexdigest()[:4], 16)
            delta = ((h % 17) - 8) / 100  # deterministic pseudo-move between -8% and +8%
            return {"counter": c["id"], "latest_price": round(px["price"] * (1 + delta), 3), "price_date": meta["as_of"],
                    "sources": [] if weak else [{"url": "https://example.invalid/mock-source", "title": "SIMULATED source"}],
                    "key_changes": ["[SIMULATED] no real research was performed"], "confidence": "medium", "simulated": True}
        if task_type == "reassess":
            c, r = meta["counter"], meta["research"]
            shift = 0.40 if weak else round((r["latest_price"] / meta["old_price"] - 1) * 0.5, 4)
            bands = {k: [round(x * (1 + shift), 2) for x in c[k]] for k in ("cheap", "fair", "over")}
            # keep contiguity after rounding
            bands["fair"][0] = bands["cheap"][1]; bands["over"][0] = bands["fair"][1]
            bands["max"] = round(c["max"] * (1 + shift), 2)
            return {"counter": c["id"], "action": "update_bands", "proposed": bands,
                    "rationale": f"[SIMULATED] shift bands {shift:+.1%} to follow the simulated price move.",
                    "evidence_urls": [s["url"] for s in r["sources"]]}
        if task_type == "report":
            n = meta["counts"]
            summary = "TODO" if weak else (
                f"Audited {n['checked']} counters: {n['stale']} prices are stale, {n['findings']} data findings, "
                f"{n['proposals']} band proposals await your approval. Nothing was changed in index.html.")
            return {"summary": summary}
        raise KeyError(f"mock has no worker for {task_type}")

    # ---- reviewer ----
    def _review(self, _t, meta):
        out = meta.get("output", {})
        if isinstance(out, dict) and out.get("_flaw"):
            return {"verdict": "revise", "defects": [out["_flaw"]]}
        return {"verdict": "pass", "defects": []}

    # ---- fixer ----
    def _fix(self, _t, meta):
        inc = meta.get("incident", "").lower()
        if any(w in inc for w in ("not found", "layout changed", "persisted")):
            return {"action": "human", "note": "Cause is outside the agents' reach (missing binary / layout change / outage)."}
        return {"action": "retry", "note": "Likely transient tooling fault; retry once on the strongest tier."}
