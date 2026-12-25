"""The Chief of Staff: plans, spawns, routes, supervises, escalates, replans and reports.

It does no domain work itself. Its decisions are made by code where they can be (ordering, retries, budgets,
cache reuse, escalation) and by the planning model only where judgement is needed (turning a goal into a task graph).
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .models import (TERMINAL, TERMINAL_BAD, BudgetExceeded, FatalLLMError, Plan, ReviewerError, Task, ToolError,
                     TransientError, stable_hash)
from .planner import make_plan
from .review import consult_fixer, review
from .router import Router
from .runtime import Ctx, Injector, Ledger
from .workers import WORKERS, build_facts


class Chief:
    def __init__(self, cfg, llm, store, *, html_path, as_of, injections=None, force_tier=None, log=print, sleep=time.sleep):
        self.cfg, self.llm, self.store, self.sleep = cfg, llm, store, sleep
        self._log_lock = threading.Lock()
        self._log = log
        self.pol = cfg["policies"]
        self.router = Router(cfg, force_tier)
        self.ledger = Ledger(self.pol["run_budget"])
        self.ctx = Ctx(cfg, self.router, llm, store, self.ledger, html_path, as_of)
        self.inj = Injector(injections)
        if self.inj and not llm.is_mock:
            raise ValueError("--inject only works with the mock backend")
        self.backoff = 0.0 if llm.is_mock else self.pol["backoff_s"]
        self.as_of = as_of

    def log(self, msg: str) -> None:
        with self._log_lock:
            self._log(msg)

    # ------------------------------------------------------------------ public entry points
    def run(self, goal: str) -> Plan:
        if self.store.load_plan():
            raise ValueError(f"run {self.store.run_id!r} already exists: use `change` or `rerun`")
        self.store.event("run_started", goal=goal, as_of=self.as_of, backend="mock" if self.llm.is_mock else "anthropic")
        plan = make_plan(goal, self.as_of, 1, self.ctx)
        self.log(f"plan v1: {len(plan.tasks)} tasks " + ", ".join(f"{t.id}:{t.type}" for t in plan.tasks.values()))
        return self._finish(plan)

    def change(self, amendment: str = "") -> Plan:
        """New requirement (or 'the world changed'): replan, then reuse every result whose inputs are unchanged."""
        old = self.store.load_plan()
        if not old:
            raise ValueError("nothing to change: run not found")
        goal = old.goal if not amendment else f"{old.goal} | CHANGE: {amendment}"
        self.store.event("change_requested", amendment=amendment, as_of=self.as_of)
        new = make_plan(goal, self.as_of, old.version + 1, self.ctx)
        self._preflight(new)
        self.log(f"plan v{new.version}: {len(new.tasks)} static tasks")
        old_fps = {t.fingerprint for t in old.tasks.values() if t.fingerprint}
        plan = self._finish(new)
        new_fps = {t.fingerprint for t in plan.tasks.values() if t.fingerprint}
        superseded = sorted(t.id for t in old.tasks.values() if t.fingerprint and t.fingerprint not in new_fps)
        reused = sum(1 for t in plan.tasks.values() if t.reused)
        redone = sum(1 for t in plan.tasks.values() if not t.reused and t.status in ("done", "needs_approval", "skipped"))
        self.store.event("change_applied", reused=reused, redone=redone, superseded=superseded)
        self.log(f"change applied: {reused} tasks reused from cache, {redone} re-run, {len(superseded)} old tasks superseded")
        return plan

    # ------------------------------------------------------------------ change pre-flight
    def _preflight(self, plan: Plan) -> None:
        """Predict, before spending anything, which static tasks can be reused."""
        order, seen = [], set()

        def visit(t):
            if t.id in seen or t.wait_for_all:
                return
            seen.add(t.id)
            for d in t.depends_on:
                visit(plan.tasks[d])
            order.append(t)
        for t in plan.tasks.values():
            visit(t)
        keep = redo = 0
        for t in order:
            t.fingerprint = self._fingerprint(plan, t)
            hit = self.store.cache_get(t.fingerprint) is not None
            keep, redo = keep + hit, redo + (not hit)
            self.log(f"  preflight {t.id}:{t.type}  {'KEEP (cached)' if hit else 'REDO'}")
        for t in plan.tasks.values():
            t.fingerprint = ""
        self.store.event("preflight", keep=keep, redo=redo)

    # ------------------------------------------------------------------ execution engine
    def _finish(self, plan: Plan) -> Plan:
        self.ctx.plan = plan
        self.store.save_plan(plan)
        self._execute(plan)
        self._write_outputs(plan)
        return plan

    def _fingerprint(self, plan: Plan, t: Task) -> str:
        if t.wait_for_all:
            dep_fps = sorted(x.fingerprint for x in plan.tasks.values() if not x.wait_for_all and x.id != t.id)
        else:
            dep_fps = sorted(plan.tasks[d].fingerprint for d in t.depends_on)
        w = WORKERS[t.type]
        extra = w.fp_extra(self.ctx) if w.fp_extra else None
        return stable_hash([self.cfg["version"], t.type, t.params, t.inputs_digest or dep_fps, extra])

    def _ready(self, plan: Plan, t: Task) -> bool:
        if t.wait_for_all:
            return all(x.status in TERMINAL for x in plan.tasks.values() if not x.wait_for_all)
        return all(plan.tasks[d].status in TERMINAL for d in t.depends_on)

    def _settle(self, plan: Plan) -> None:
        """Block tasks whose upstream failed (join tasks still run, so the report can say what happened)."""
        changed = True
        while changed:
            changed = False
            for t in plan.tasks.values():
                if t.status == "pending" and not t.wait_for_all and any(plan.tasks[d].status in TERMINAL_BAD for d in t.depends_on):
                    bad = [d for d in t.depends_on if plan.tasks[d].status in TERMINAL_BAD]
                    t.status, t.note, changed = "blocked", f"upstream {', '.join(bad)} did not complete", True
                    self.store.event("task_blocked", task=t.id, upstream=bad)

    def _execute(self, plan: Plan) -> None:
        with ThreadPoolExecutor(max_workers=self.pol["max_parallel"]) as pool:
            while True:
                self._settle(plan)
                ready = [t for t in plan.tasks.values() if t.status == "pending" and self._ready(plan, t)]
                if not ready:
                    break
                for t in ready:
                    t.status, t.fingerprint = "running", self._fingerprint(plan, t)
                futs = {pool.submit(self._run_task, plan, t): t for t in ready}
                for f in as_completed(futs):
                    t = futs[f]
                    try:
                        f.result()
                    except Exception as e:  # a bug in one task must not take the run down
                        t.status, t.note = "failed", f"unexpected {type(e).__name__}: {e}"
                        self.store.event("task_crashed", task=t.id, error=repr(e))
                for t in ready:
                    self._spawn(plan, t)
                self.store.save_plan(plan)
        for t in plan.tasks.values():
            if t.status == "pending":
                t.status, t.note = "blocked", "never became ready"
        self.store.save_plan(plan)

    def _spawn(self, plan: Plan, t: Task) -> None:
        w = WORKERS[t.type]
        if not w.spawn or t.status not in ("done", "needs_approval") or t.result is None:
            return
        specs = w.spawn(t, t.result, self.ctx)
        for s in specs:
            route = self.router.route(s["type"])
            if s["id"] in plan.tasks:
                continue
            plan.add(Task(id=s["id"], type=s["type"], goal=s["goal"], depends_on=s["depends_on"], params=s["params"],
                          risk=s.get("risk", route["risk"]), inputs_digest=s.get("inputs_digest"), spawned_by=t.id))
        if specs:
            self.store.event("spawned", by=t.id, tasks=[s["id"] for s in specs])
            self.log(f"  {t.id} spawned {len(specs)} tasks: " + ", ".join(s["id"] for s in specs))

    # ------------------------------------------------------------------ one task, with the escalation ladder
    def _hist(self, t: Task, tier, outcome: str, detail: str = "") -> None:
        t.history.append({"attempt": t.attempts, "tier": tier, "model": t.model, "outcome": outcome, "detail": detail})
        self.store.event("attempt", task=t.id, type=t.type, attempt=t.attempts, tier=tier, model=t.model, outcome=outcome, detail=detail[:200])

    def _run_worker(self, plan: Plan, t: Task, tier):
        kind = self.inj.take(t.type)
        if kind == "transient":
            raise TransientError("injected transient failure (simulated rate limit)")
        if kind == "tool":
            raise ToolError("injected tool failure")
        deps = {d: plan.tasks[d].result for d in t.depends_on} if not t.wait_for_all else {}
        try:
            result = WORKERS[t.type].run(t, self.ctx, deps, tier)
        except (TransientError, FatalLLMError, BudgetExceeded, ToolError):
            raise
        except Exception as e:
            raise ToolError(f"unexpected {type(e).__name__}: {e}") from e
        if kind == "bad":
            result = {"_corrupted": True}
        elif kind == "flaw" and isinstance(result, dict):
            result = {**result, "_flaw": "injected: contains a claim not supported by the facts"}
        return result

    def _status_for(self, route: dict, result) -> str:
        if route.get("human_gate") and isinstance(result, dict) and result.get("action") != "no_change":
            return "needs_approval"
        return "done"

    def _run_task(self, plan: Plan, t: Task) -> None:
        route = self.router.route(t.type)
        cached = self.store.cache_get(t.fingerprint)
        if cached is not None:
            t.result, t.reused, t.model = cached, True, "cache"
            t.status = self._status_for(route, cached)
            self.store.event("task_reused", task=t.id, fingerprint=t.fingerprint)
            self.log(f"  [{t.id}] {t.type}: reused from cache")
            return
        is_llm = route["mode"] == "llm"
        level = transient = revisions = tool_fails = 0
        fixer_used = False
        sigs: Counter = Counter()
        while True:
            t.attempts += 1
            if t.attempts > self.pol["max_attempts_per_task"]:
                return self._give_up(t, "attempt cap reached")
            tier = self.router.tier_for(t, level) if is_llm else None
            t.tier, t.model = tier, (self.router.model_id(tier) if tier else "code")
            incident = None
            try:
                result = self._run_worker(plan, t, tier)
            except BudgetExceeded as e:
                return self._give_up(t, f"budget: {e}")
            except TransientError as e:
                transient += 1
                self._hist(t, tier, "transient", str(e))
                if transient <= self.pol["transient_retries"]:
                    self.sleep(self.backoff * 2 ** (transient - 1))
                    continue
                if is_llm and self.router.can_escalate(t, level):  # fall back to a different model
                    level, transient = level + 1, 0
                    continue
                incident = f"transient errors persisted: {e}"
            except (ToolError, FatalLLMError) as e:
                self._hist(t, tier, "tool_error" if isinstance(e, ToolError) else "llm_fatal", str(e))
                tool_fails += isinstance(e, ToolError)
                if isinstance(e, ToolError) and tool_fails <= self.pol["tool_retries"]:
                    continue  # one cheap blind retry before paying for the fixer
                incident = f"{type(e).__name__}: {e}"
            else:
                try:
                    verdict = review(t, result, self.ctx, tier)
                except BudgetExceeded as e:
                    return self._give_up(t, f"budget: {e}")
                except (ReviewerError, TransientError, FatalLLMError) as e:
                    self._hist(t, tier, "reviewer_unavailable", str(e))
                    incident = f"reviewer unavailable: {e}"
                else:
                    if verdict.ok:
                        t.result = result
                        self.store.cache_put(t.fingerprint, result)
                        t.status = self._status_for(route, result)
                        self._hist(t, tier, "ok", f"passed {'+'.join(route['review'])}")
                        self.log(f"  [{t.id}] {t.type}: {t.status} on {t.model} (attempt {t.attempts})")
                        return
                    self._hist(t, tier, f"review_failed:{verdict.stage}", "; ".join(verdict.defects))
                    t.feedback = (t.feedback + verdict.defects)[-6:]
                    sig = stable_hash(verdict.defects)
                    sigs[sig] += 1
                    revisions += 1
                    breaker_open = sigs[sig] >= self.pol["circuit_breaker"]  # same failure again and again: stop retrying it
                    if revisions <= route.get("max_revisions", 2) and not breaker_open:
                        continue
                    if is_llm and self.router.can_escalate(t, level):  # a stronger model is a different approach
                        level, revisions = level + 1, 0
                        sigs.clear()
                        self.log(f"  [{t.id}] {t.type}: escalating to {self.router.tier_for(t, level)} after: {verdict.defects[0][:70]}")
                        continue
                    incident = f"review kept failing: {'; '.join(verdict.defects)[:200]}"
            # ---- incident path: the fixer gets exactly one consultation per task
            if fixer_used:
                return self._give_up(t, incident)
            fixer_used = True
            self.log(f"  [{t.id}] {t.type}: incident -> fixer ({incident[:70]})")
            decision = consult_fixer(t, incident, self.ctx)
            self.store.event("fixer_decision", task=t.id, **decision)
            if decision["action"] == "retry":
                t.feedback = (t.feedback + [decision["note"]])[-6:]
                level = self.router.max_level(t) if is_llm else 0
                transient = revisions = 0
                sigs.clear()
                continue
            if decision["action"] == "skip":
                t.status, t.note = "skipped", f"skipped on fixer advice: {decision['note']}"
                self.store.event("task_skipped", task=t.id, note=t.note)
                return
            return self._give_up(t, f"{incident} | fixer: {decision['note']}")

    def _give_up(self, t: Task, why: str) -> None:
        t.status, t.note = "needs_human", why
        self.store.event("needs_human", task=t.id, why=why[:300])
        self.log(f"  [{t.id}] {t.type}: NEEDS HUMAN: {why[:90]}")

    # ------------------------------------------------------------------ outputs
    def _write_outputs(self, plan: Plan) -> None:
        for old in (self.store.dir / "proposals").glob("*.json"):
            old.unlink()  # proposals from a superseded plan must not linger as if still pending
        for t in plan.tasks.values():
            if t.type == "reassess" and t.status == "needs_approval":
                self.store.write(f"proposals/{t.result['counter']}.json", __import__("json").dumps(
                    {"status": "PROPOSED, NOT APPLIED", "simulated": self.llm.is_mock, **t.result}, indent=1))
        rep = next((t for t in plan.tasks.values() if t.type == "report" and t.result), None)
        text = build_facts(plan, self.ctx, rep.result["summary"] if rep else None)
        if not rep:
            text += "\n\n_The report task did not complete; this is the code-generated fallback._"
        self.store.write("report.md", text)
        self.store.write("ledger.json", __import__("json").dumps(
            {"usd": round(self.ledger.usd, 6), "calls": self.ledger.calls, "by_model": self.ledger.by_model,
             "simulated_tokens": self.llm.is_mock}, indent=1))
        self.store.event("run_finished", statuses=dict(Counter(t.status for t in plan.tasks.values())), usd=round(self.ledger.usd, 6))
