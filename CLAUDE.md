# Invest

Two parts:

- `index.html`: the Bursa Portfolio live-signal dashboard. One static file, no build step, no backend, no tests.
- `chief_of_staff/`: a Python tool that audits the dashboard and proposes changes. See `chief_of_staff/README.md`.

## Rules

- **Never edit `index.html` from the Chief of Staff or on the strength of its output alone.** The tool only writes proposals (`chief_of_staff/runs/<id>/proposals/`). A person approves each one before any band, price or signal changes.
- The dashboard's BUY/CHEAP/OVERVALUED signals come from hand-typed prices in `VERIFIED_PRICES` and hand-set bands in `COUNTERS`. Do not trust a signal whose price is older than a week; the audit report lists these.
- Never present mock-backend output as market data. It is simulated and labelled `SIMULATED`.
- Nothing here is financial advice. Do not add wording to the dashboard that implies it is.
- Do not commit `chief_of_staff/runs/`, API keys, or `.env` files.

## Chief of Staff

- Model choice, review stages, budgets and the human gate live in `chief_of_staff/routing.json`. Change them there, not in code. Model IDs and prices in that file are a snapshot (`pricing_as_of`); verify before relying on them.
- Run from `chief_of_staff/`:
  - `python3 -m cos routes` prints the routing table.
  - `python3 -m cos run "audit the dashboard data"` runs the offline mock backend.
  - `python3 -m unittest discover -s tests -t .` runs the tests (offline; needs Python 3.10+ and Node).
- `--backend anthropic` calls the real API and costs money. It is capped by `policies.run_budget`. It has not been run live yet, so check the first real run by hand.
- `--inject` (failure drills) works only with the mock backend.
- Keep the order of checks: schema, then code acceptance checks, then the LLM reviewer. A reviewer must not be the same model as the worker. Do not make LLM output the source of truth for numbers that code can compute.
- Add a test for any change to routing, review, escalation or caching behaviour.
