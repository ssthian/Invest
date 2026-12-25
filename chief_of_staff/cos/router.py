"""Model routing: which tier runs a task, who reviews it, what it costs.

All decisions come from routing.json so they can be tuned without touching code.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "routing.json"


def load_config(path: str | Path | None = None) -> dict:
    cfg = json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    for name, r in cfg["routes"].items():
        if r["mode"] == "llm" and r.get("tier") not in cfg["ladder"]:
            raise ValueError(f"route {name}: tier {r.get('tier')!r} is not in ladder {cfg['ladder']}")
        if r.get("reviewer_tier") and r["reviewer_tier"] not in cfg["ladder"]:
            raise ValueError(f"route {name}: bad reviewer_tier")
    for key in ("chief_tier", "fixer_tier"):
        if cfg[key] not in cfg["ladder"]:
            raise ValueError(f"{key} must be in ladder")
    return cfg


class Router:
    def __init__(self, cfg: dict, force_tier: str | None = None):
        self.cfg = cfg
        self.ladder = cfg["ladder"]
        if force_tier and force_tier not in self.ladder:
            raise ValueError(f"--force-tier must be one of {self.ladder}")
        self.force_tier = force_tier

    def route(self, task_type: str) -> dict:
        if task_type not in self.cfg["routes"]:
            raise KeyError(f"no route for task type {task_type!r}")
        return self.cfg["routes"][task_type]

    def rank(self, tier: str) -> int:
        return self.ladder.index(tier)

    def base_index(self, task) -> int:
        """Starting rung: the route's tier, bumped one rung when the task is riskier than its route default."""
        route = self.route(task.type)
        idx = self.rank(self.force_tier or route["tier"])
        if task.risk == "high" and route["risk"] != "high" and not self.force_tier:
            idx += 1
        return min(idx, len(self.ladder) - 1)

    def tier_for(self, task, level: int = 0) -> str:
        """`level` is the number of escalations already spent (cheap -> mid -> top)."""
        return self.ladder[min(self.base_index(task) + level, len(self.ladder) - 1)]

    def can_escalate(self, task, level: int) -> bool:
        return self.base_index(task) + level < len(self.ladder) - 1

    def max_level(self, task) -> int:
        return len(self.ladder) - 1 - self.base_index(task)

    def model_id(self, tier: str) -> str:
        return self.cfg["tiers"][tier]["model"]

    def effort(self, tier: str) -> str | None:
        return self.cfg["tiers"][tier].get("effort")

    def reviewer_tier(self, task, worker_tier: str | None) -> str:
        """Independent review: never the same model as the worker.
        Prefer the route's reviewer_tier; if it collides, step up a rung (or down from the top)."""
        route = self.route(task.type)
        want = route.get("reviewer_tier") or self.cfg["ladder"][0]
        if worker_tier is not None and self.model_id(want) == self.model_id(worker_tier):
            i = self.rank(want)
            want = self.ladder[i + 1] if i + 1 < len(self.ladder) else self.ladder[i - 1]
        return want

    def cost_usd(self, tier: str, in_tokens: int, out_tokens: int) -> float:
        p = self.cfg["tiers"][tier]["usd_per_mtok"]
        return (in_tokens * p["in"] + out_tokens * p["out"]) / 1_000_000

    def table(self) -> list[dict]:
        rows = []
        for name, r in self.cfg["routes"].items():
            tier = r.get("tier")
            rows.append({
                "task": name, "mode": r["mode"], "risk": r["risk"],
                "tier": tier, "model": self.model_id(tier) if tier else "(code, no LLM)",
                "reviewer": (self.model_id(self.reviewer_tier(_Stub(name, r), tier)) if "llm" in r["review"] else "-"),
                "review": "+".join(r["review"]), "gate": "human" if r.get("human_gate") else "-",
            })
        return rows


class _Stub:
    """Minimal task stand-in for printing the routing table."""
    def __init__(self, type_, route):
        self.type, self.risk = type_, route["risk"]
