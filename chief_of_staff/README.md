# Chief of Staff prototype

An orchestrator that plans a goal into a task graph, routes each task to the cheapest model that can do it,
reviews the output with a *different* model, escalates on failure, hands incidents to a fixer, and reuses
cached work when requirements or data change. Pointed here at the Bursa dashboard in `../index.html`.

**It never edits `index.html`.** It produces an audit report and *proposals* (new valuation bands) that wait for a human.

## Run it

Python 3.10+ and Node (used to read the dashboard's JS data block). No packages needed for the mock backend.

```bash
cd chief_of_staff
python3 -m cos routes                                   # the routing table
python3 -m cos run "audit the dashboard data"           # offline mock backend
python3 -m cos run "prices only"                        # skips the LLM research stage
python3 -m cos run "audit" --force-tier cheap           # watch escalation cheap -> mid -> top
python3 -m cos run "audit" --inject research:transient:3 --inject report:flaw:1   # failure drills (mock only)
python3 -m cos change <run-id> "research the top 7 stalest counters"             # requirement change
python3 -m cos rerun <run-id>                           # world changed (new date / edited index.html)
python3 -m unittest discover -s tests -t .              # 29 tests
```

Output lands in `runs/<run-id>/`: `report.md`, `proposals/*.json`, `plan.json` (+ `plans/v*.json` history),
`events.jsonl` (full audit trail), `ledger.json`, `cache/`.

### Real models

```bash
pip install anthropic
python3 -m cos run "audit the dashboard data" --backend anthropic
```

Credentials come from the SDK's normal resolution: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`.
The run is capped by `policies.run_budget` in `routing.json` ($1.00 / 80 calls by default).

## How it works

| Layer | Where | Rule |
|---|---|---|
| Routing config | `routing.json` | Tier per task type, reviewer tier, review stages, human gate, budgets. Change models here, not in code. |
| Router | `cos/router.py` | Start at the route's tier; high risk adds one rung; escalate one rung per failure; reviewer is never the worker's model. |
| Planner | `cos/planner.py` | Model proposes a task graph; code validates it (known types, acyclic, <=25 tasks) and falls back to a fixed template. |
| Chief | `cos/chief.py` | Runs the graph in parallel, spawns follow-ups, owns retries/escalation/budget, writes the report. |
| Workers | `cos/workers.py` | Code where code can do it (extract, stale-price check, consistency check); LLMs only for triage, research, reassess, report. |
| Review + Fixer | `cos/review.py` | Schema, then acceptance checks in code, then an independent LLM reviewer. Fixer is consulted once per task. |
| State | `cos/store.py` | Everything on disk. Results cached by fingerprint of (config, task, params, inputs). |

Escalation ladder per task: transient retry with backoff -> fallback to a stronger model -> reviewer critique and revise ->
circuit breaker on a repeated identical defect -> next tier -> fixer (once) -> human.

Change handling: a changed requirement produces plan v2; a changed `index.html` changes the data fingerprint of only the
affected counters. Unchanged tasks are reused from cache, changed ones are redone, orphans are reported as superseded.

## What is real and what is not

- The **mock backend is simulated**: deterministic, offline, free. Its "research" numbers are fabricated and every output says so. It exists to exercise routing, review and recovery, not to produce market data.
- The **Anthropic backend has not been run against the live API** (no network to it where this was built). It is tested with fake clients and by serialising a request through the official SDK against a mock transport.
- Prices in `routing.json` are a snapshot (`pricing_as_of`); check them before relying on cost figures.
- Not financial advice. Proposals are model output about a stock dashboard; check sources before acting.
- Not implemented: an `approve`/`apply` command, scheduling, server-side `fallbacks` on refusal, an eval set.

## Next steps

1. `cos apply <run> <counter>` that edits `index.html` on a branch after you approve a proposal.
2. Run the audit on a schedule (GitHub Action) and open an issue with `report.md`.
3. Build a small eval set of known-good/known-bad research outputs, then tune the tiers in `routing.json` against it.
4. Replace the dashboard's browser-side CORS-proxy price fetch with a server-side fetch the Chief can verify.
