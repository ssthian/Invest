"""Core data model: tasks, plans, errors, fingerprints."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


class TransientError(Exception):
    """Rate limit, timeout, 5xx: retrying (or another model) can help."""


class FatalLLMError(Exception):
    """Auth failure, refusal, bad request: retrying the same call will not help."""


class ToolError(Exception):
    """A code worker or tool broke (parse failure, missing binary, layout changed)."""


class BudgetExceeded(Exception):
    """The run hit its dollar or call cap."""


class ReviewerError(Exception):
    """The reviewer could not produce a usable verdict."""


TERMINAL_OK = {"done", "needs_approval", "skipped"}
TERMINAL_BAD = {"failed", "needs_human", "blocked", "cancelled"}
TERMINAL = TERMINAL_OK | TERMINAL_BAD


def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class Task:
    id: str
    type: str
    goal: str = ""
    depends_on: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    acceptance: list = field(default_factory=list)
    risk: str = "low"
    wait_for_all: bool = False
    inputs_digest: str | None = None  # precise data slice; overrides dependency fingerprints
    spawned_by: str | None = None
    # runtime state
    status: str = "pending"
    fingerprint: str = ""
    reused: bool = False
    tier: str | None = None
    model: str | None = None
    attempts: int = 0
    feedback: list = field(default_factory=list)
    history: list = field(default_factory=list)
    note: str = ""
    result: Any = None  # not persisted in plan.json; lives in the fingerprint cache

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("result")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        d = {k: v for k, v in d.items() if k != "result"}
        return cls(**d)


@dataclass
class Plan:
    goal: str
    as_of: str
    version: int = 1
    tasks: dict = field(default_factory=dict)  # id -> Task

    def add(self, task: Task) -> None:
        if task.id in self.tasks:
            raise ValueError(f"duplicate task id {task.id}")
        self.tasks[task.id] = task

    def to_dict(self) -> dict:
        return {"goal": self.goal, "as_of": self.as_of, "version": self.version,
                "tasks": [t.to_dict() for t in self.tasks.values()]}

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        p = cls(goal=d["goal"], as_of=d["as_of"], version=d.get("version", 1))
        for td in d["tasks"]:
            p.add(Task.from_dict(td))
        return p
