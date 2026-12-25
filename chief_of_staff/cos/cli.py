"""Command line: run | change | rerun | show | routes."""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

from .chief import Chief
from .llm import AnthropicLLM, MockLLM
from .router import Router, load_config
from .store import RunStore

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HTML = PKG_ROOT.parent / "index.html"


def _chief(args, run_id: str) -> Chief:
    cfg = load_config(args.config)
    llm = MockLLM() if args.backend == "mock" else AnthropicLLM()
    store = RunStore(Path(args.runs_dir), run_id)
    if llm.is_mock:
        print("** backend=mock: LLM steps are SIMULATED (offline, no cost, not real research) **")
    return Chief(cfg, llm, store, html_path=args.html, as_of=args.as_of or date.today().isoformat(),
                 injections=args.inject, force_tier=args.force_tier)


def _summary(chief: Chief, plan) -> None:
    c = Counter(t.status for t in plan.tasks.values())
    print(f"\nrun {chief.store.run_id}: " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    print(f"LLM calls={chief.ledger.calls}  est. cost=${chief.ledger.usd:.4f}"
          + ("  (simulated tokens)" if chief.llm.is_mock else ""))
    print(f"report: {chief.store.dir / 'report.md'}")
    props = list((chief.store.dir / 'proposals').glob('*.json'))
    if props:
        print(f"{len(props)} band proposals awaiting approval in {chief.store.dir / 'proposals'} (index.html untouched)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cos", description="Chief of Staff prototype for the Bursa dashboard")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, needs_run=False):
        p.add_argument("--backend", choices=["mock", "anthropic"], default="mock")
        p.add_argument("--config", default=None)
        p.add_argument("--runs-dir", default=str(PKG_ROOT / "runs"))
        p.add_argument("--html", default=str(DEFAULT_HTML))
        p.add_argument("--as-of", default=None, help="ISO date to treat as today (default: today)")
        p.add_argument("--inject", action="append", metavar="TYPE:KIND:N",
                       help="mock only: first N attempts of TYPE fail (KIND: transient|tool|bad|flaw)")
        p.add_argument("--force-tier", choices=["cheap", "mid", "top"], help="override routing: start every LLM task here")

    p = sub.add_parser("run", help="plan and execute a goal"); p.add_argument("goal"); p.add_argument("--run-id"); common(p)
    p = sub.add_parser("change", help="apply a changed requirement to an existing run"); p.add_argument("run_id"); p.add_argument("amendment"); common(p)
    p = sub.add_parser("rerun", help="re-execute an existing run after the world changed (new date / edited index.html)"); p.add_argument("run_id"); common(p)
    p = sub.add_parser("show", help="print a run's report"); p.add_argument("run_id"); p.add_argument("--runs-dir", default=str(PKG_ROOT / "runs"))
    p = sub.add_parser("routes", help="print the routing table"); p.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "routes":
        cfg = load_config(args.config)
        print(f"{'task':18}{'mode':6}{'risk':8}{'worker model':20}{'reviewer model':20}{'review':26}gate")
        for r in Router(cfg).table():
            print(f"{r['task']:18}{r['mode']:6}{r['risk']:8}{r['model']:20}{r['reviewer']:20}{r['review']:26}{r['gate']}")
        print("\nprices (USD per 1M tokens, as of %s):" % cfg["pricing_as_of"])
        for tier, t in cfg["tiers"].items():
            print(f"  {tier:6}{t['model']:20}in ${t['usd_per_mtok']['in']:<6} out ${t['usd_per_mtok']['out']}")
        return 0
    if args.cmd == "show":
        print((Path(args.runs_dir) / args.run_id / "report.md").read_text(encoding="utf-8"))
        return 0

    run_id = getattr(args, "run_id", None) or time.strftime("run-%Y%m%d-%H%M%S")
    chief = _chief(args, run_id)
    try:
        if args.cmd == "run":
            plan = chief.run(args.goal)
        elif args.cmd == "change":
            plan = chief.change(args.amendment)
        else:
            plan = chief.change("")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _summary(chief, plan)
    return 0
