"""Run state on disk: plan checkpoints, append-only event log, fingerprint-keyed result cache.

"The LLM decides, code remembers": nothing important lives only in a prompt.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .models import TERMINAL_OK, Plan


class RunStore:
    def __init__(self, root: Path, run_id: str):
        self.dir = Path(root) / run_id
        self.run_id = run_id
        (self.dir / "cache").mkdir(parents=True, exist_ok=True)
        (self.dir / "plans").mkdir(exist_ok=True)
        (self.dir / "proposals").mkdir(exist_ok=True)
        self._lock = threading.Lock()

    # -- event log (append-only; the audit trail and the debugging tool) --
    def event(self, kind: str, **data) -> None:
        rec = {"ts": round(time.time(), 3), "kind": kind, **data}
        with self._lock, open(self.dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def events(self) -> list:
        p = self.dir / "events.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    # -- atomic file writes --
    def write(self, rel: str, text: str) -> Path:
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return path

    # -- plan checkpoints --
    def save_plan(self, plan: Plan) -> None:
        text = json.dumps(plan.to_dict(), indent=1)
        with self._lock:
            self.write("plan.json", text)
            self.write(f"plans/v{plan.version}.json", text)

    def load_plan(self) -> Plan | None:
        p = self.dir / "plan.json"
        if not p.exists():
            return None
        plan = Plan.from_dict(json.loads(p.read_text(encoding="utf-8")))
        for t in plan.tasks.values():  # re-hydrate results from the cache
            if t.status in TERMINAL_OK and t.fingerprint:
                t.result = self.cache_get(t.fingerprint)
        return plan

    # -- result cache keyed by task fingerprint (this is what makes change handling cheap) --
    def cache_get(self, fp: str):
        p = self.dir / "cache" / f"{fp}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def cache_put(self, fp: str, result) -> None:
        self.write(f"cache/{fp}.json", json.dumps(result, default=str))
