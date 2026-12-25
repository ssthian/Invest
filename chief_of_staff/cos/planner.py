"""The Chief of Staff's planning step: goal -> validated task graph.

The planning model proposes; code validates (known task types, acyclic, sane size) and normalises
(dates and risk come from code, not from the model). On invalid output it retries once, then falls back to a
fixed audit template so a planner failure can never leave the run without a plan.
"""
from __future__ import annotations

import json

from .models import Plan, Task

AS_OF_TYPES = {"check_prices", "check_consistency"}  # spawned research tasks get as_of from triage's spawn()
MAX_TASKS = 25


def planner_system(cfg: dict) -> str:
    cat = "\n".join(f"- {name}: {r['description']}" for name, r in cfg["routes"].items() if not r.get("spawned"))
    return ("You are the Chief of Staff of a small agent team that audits and maintains a stock dashboard.\n"
            "Turn the user's goal into a task graph. Reply with ONE JSON object and nothing else:\n"
            '{"tasks":[{"id":"T1","type":"<type>","goal":"<short>","depends_on":["T?"],"params":{},"wait_for_all":false}]}\n'
            f"Available task types:\n{cat}\n"
            "Rules: start with extract; prefer code tasks over LLM tasks; do NOT plan research or reassess (triage spawns them); "
            "end with exactly one report task with wait_for_all=true; set params only from the goal (sector, max_fanout); "
            "if the goal says prices only / quick / no research, skip triage.")


def validate(spec, cfg: dict) -> tuple[list, list]:
    errs, tasks = [], []
    if not isinstance(spec, dict) or not isinstance(spec.get("tasks"), list) or not spec["tasks"]:
        return [], ["expected {'tasks': [...]} with at least one task"]
    if len(spec["tasks"]) > MAX_TASKS:
        return [], [f"too many tasks ({len(spec['tasks'])} > {MAX_TASKS})"]
    ids = set()
    for raw in spec["tasks"]:
        if not isinstance(raw, dict) or "id" not in raw or "type" not in raw:
            errs.append("each task needs id and type")
            continue
        route = cfg["routes"].get(raw["type"])
        if not route:
            errs.append(f"{raw['id']}: unknown type {raw['type']!r}")
        elif route.get("spawned"):
            errs.append(f"{raw['id']}: type {raw['type']!r} is spawn-only")
        if raw["id"] in ids:
            errs.append(f"duplicate id {raw['id']}")
        ids.add(raw["id"])
        tasks.append(raw)
    for raw in tasks:
        for d in raw.get("depends_on", []):
            if d not in ids:
                errs.append(f"{raw['id']} depends on unknown task {d}")
    # cycle check (Kahn)
    deps = {t["id"]: set(t.get("depends_on", [])) & ids for t in tasks}
    while deps:
        free = [i for i, d in deps.items() if not d]
        if not free:
            errs.append("dependency cycle")
            break
        for i in free:
            deps.pop(i)
        for d in deps.values():
            d.difference_update(free)
    if sum(1 for t in tasks if t["type"] == "report") != 1:
        errs.append("need exactly one report task")
    return tasks, errs


def build_plan(tasks: list, goal: str, as_of: str, version: int, cfg: dict) -> Plan:
    plan = Plan(goal=goal, as_of=as_of, version=version)
    for raw in tasks:
        route = cfg["routes"][raw["type"]]
        params = dict(raw.get("params") or {})
        if raw["type"] in AS_OF_TYPES:
            params["as_of"] = as_of  # dates come from code, never from the model
        plan.add(Task(id=raw["id"], type=raw["type"], goal=str(raw.get("goal", "")),
                      depends_on=list(raw.get("depends_on", [])), params=params,
                      risk=route["risk"], wait_for_all=raw["type"] == "report" or bool(raw.get("wait_for_all"))))
    return plan


TEMPLATE = {"tasks": [
    {"id": "T1", "type": "extract", "goal": "Snapshot dashboard data", "depends_on": []},
    {"id": "T2", "type": "check_prices", "goal": "Find stale prices", "depends_on": ["T1"]},
    {"id": "T3", "type": "check_consistency", "goal": "Check data consistency", "depends_on": ["T1"]},
    {"id": "T4", "type": "triage", "goal": "Prioritise findings", "depends_on": ["T2", "T3"]},
    {"id": "T9", "type": "report", "goal": "Write report", "depends_on": ["T4"], "wait_for_all": True}]}


def make_plan(goal: str, as_of: str, version: int, ctx) -> Plan:
    cfg, store = ctx.cfg, ctx.store
    prompt, errs = f"Goal: {goal}", []
    for attempt in (1, 2):
        out = ctx.call(role="planner", tier=cfg["chief_tier"], system=planner_system(cfg),
                       prompt=prompt, task_id="planner", meta={"goal": goal}, max_tokens=3000)
        tasks, errs = validate(out, cfg) if "_parse_error" not in out else ([], ["output was not valid JSON"])
        if not errs:
            store.event("plan_made", version=version, tasks=len(tasks), attempt=attempt)
            return build_plan(tasks, goal, as_of, version, cfg)
        store.event("plan_rejected", attempt=attempt, errors=errs)
        prompt = f"Goal: {goal}\nYour previous plan was invalid: {'; '.join(errs)}. Fix it."
    store.event("planner_fallback", errors=errs)
    tasks, _ = validate(TEMPLATE, cfg)
    return build_plan(tasks, goal, as_of, version, cfg)
