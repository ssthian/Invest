"""Tests run offline against the mock backend and the real index.html. `python3 -m unittest discover -s tests -t .`"""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from cos.chief import Chief
from cos.llm import AnthropicLLM, MockLLM, classify_exception, parse_json
from cos.models import FatalLLMError, Task, TransientError
from cos.planner import TEMPLATE, validate
from cos.router import Router, load_config
from cos.store import RunStore

HTML = Path(__file__).resolve().parents[2] / "index.html"
HAS_NODE = shutil.which("node") is not None
AS_OF = "2026-12-25"


def make_chief(tmp, run_id="t", html=HTML, llm=None, **kw):
    cfg = kw.pop("cfg", None) or load_config()
    return Chief(cfg, llm or MockLLM(), RunStore(Path(tmp), run_id), html_path=html, as_of=AS_OF,
                 log=lambda m: None, sleep=lambda s: None, **kw)


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.r = Router(self.cfg)

    def test_tiers_by_task(self):
        self.assertEqual(self.r.tier_for(Task(id="a", type="triage", goal=""), 0), "cheap")
        self.assertEqual(self.r.tier_for(Task(id="a", type="research", goal=""), 0), "mid")
        self.assertEqual(self.r.tier_for(Task(id="a", type="reassess", goal=""), 0), "top")

    def test_escalation_stops_at_top(self):
        t = Task(id="a", type="triage", goal="")
        self.assertEqual([self.r.tier_for(t, i) for i in range(5)], ["cheap", "mid", "top", "top", "top"])
        self.assertFalse(self.r.can_escalate(t, self.r.max_level(t)))

    def test_high_risk_bumps_one_rung(self):
        t = Task(id="a", type="triage", goal="", risk="high")
        self.assertEqual(self.r.tier_for(t, 0), "mid")

    def test_reviewer_never_same_model_as_worker(self):
        for name, route in self.cfg["routes"].items():
            if route["mode"] != "llm" or "llm" not in route["review"]:
                continue
            t = Task(id="a", type=name, goal="")
            w = self.r.tier_for(t, 0)
            self.assertNotEqual(self.r.model_id(self.r.reviewer_tier(t, w)), self.r.model_id(w), name)

    def test_force_tier(self):
        r = Router(self.cfg, "cheap")
        self.assertEqual(r.tier_for(Task(id="a", type="reassess", goal=""), 0), "cheap")

    def test_config_is_valid_and_has_no_secrets(self):
        txt = (Path(__file__).resolve().parents[1] / "routing.json").read_text()
        self.assertNotIn("sk-", txt)
        for route in self.cfg["routes"].values():
            self.assertIn(route["mode"], ("code", "llm"))


@unittest.skipUnless(HAS_NODE and HTML.exists(), "needs node and the dashboard file")
class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sha = hashlib.sha256(HTML.read_bytes()).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_audit(self, goal="audit the dashboard data", run_id="t", **kw):
        c = make_chief(self.tmp, run_id, **kw)
        return c, c.run(goal)

    def test_end_to_end(self):
        c, plan = self.run_audit()
        statuses = {t.status for t in plan.tasks.values()}
        self.assertTrue(statuses <= {"done", "needs_approval"}, statuses)
        ex = plan.tasks["T1"].result
        self.assertEqual(len(ex["counters"]), 17)
        self.assertEqual(len(plan.tasks["T2"].result["stale"]), 17)  # every price is >7 days old at AS_OF
        self.assertTrue((c.store.dir / "report.md").read_text().startswith("# Dashboard audit"))
        self.assertIn("SIMULATED", (c.store.dir / "report.md").read_text())
        self.assertEqual(hashlib.sha256(HTML.read_bytes()).hexdigest(), self.sha, "index.html must never be modified")

    def test_proposals_need_approval_and_are_not_applied(self):
        c, plan = self.run_audit()
        props = list((c.store.dir / "proposals").glob("*.json"))
        self.assertEqual(len(props), 5)
        self.assertEqual(json.loads(props[0].read_text())["status"], "PROPOSED, NOT APPLIED")
        self.assertTrue(all(t.status == "needs_approval" for t in plan.tasks.values() if t.type == "reassess"))

    def test_prices_only_skips_llm_research(self):
        c, plan = self.run_audit("prices only", "p")
        self.assertFalse([t for t in plan.tasks.values() if t.type in ("research", "reassess")])

    def test_force_cheap_forces_escalation_to_right_tier(self):
        c, plan = self.run_audit(run_id="f", force_tier="cheap")
        self.assertTrue(all(t.status in ("done", "needs_approval") for t in plan.tasks.values()))
        self.assertEqual({plan.tasks[i].tier for i in plan.tasks if plan.tasks[i].type == "reassess"}, {"top"})
        self.assertEqual({plan.tasks[i].tier for i in plan.tasks if plan.tasks[i].type == "research"}, {"mid"})

    def test_transient_errors_retry_then_succeed(self):
        c, plan = self.run_audit(run_id="tr", injections=["triage:transient:2"])
        t = plan.tasks["T4"]
        self.assertEqual(t.status, "done")
        self.assertEqual(t.tier, "cheap")  # recovered by retry, no tier change
        self.assertEqual([h["outcome"] for h in t.history], ["transient", "transient", "ok"])

    def test_persistent_transient_falls_back_to_stronger_model(self):
        c, plan = self.run_audit(run_id="fb", injections=["triage:transient:3"])
        t = plan.tasks["T4"]
        self.assertEqual(t.status, "done")
        self.assertEqual(t.tier, "mid")

    def test_tool_error_goes_to_fixer_then_recovers(self):
        c, plan = self.run_audit(run_id="te", injections=["check_prices:tool:2"])
        self.assertEqual(plan.tasks["T2"].status, "done")
        self.assertTrue(any(e["kind"] == "fixer_decision" for e in c.store.events()))

    def test_flawed_output_is_caught_by_reviewer_and_revised(self):
        c, plan = self.run_audit(run_id="fl", injections=["report:flaw:1"])
        t = plan.tasks["T9"]
        self.assertEqual(t.status, "done")
        self.assertIn("review_failed:llm", [h["outcome"] for h in t.history])

    def test_unrecoverable_failure_needs_human_and_still_reports(self):
        c = make_chief(self.tmp, "nf", html="/nonexistent/index.html")
        plan = c.run("audit the dashboard data")
        self.assertEqual(plan.tasks["T1"].status, "needs_human")
        self.assertEqual(plan.tasks["T4"].status, "blocked")
        self.assertIn("needs_human", (c.store.dir / "report.md").read_text())

    def test_budget_cap_stops_spending(self):
        cfg = load_config()
        cfg["policies"]["run_budget"] = {"max_usd": 1.0, "max_llm_calls": 5}
        c = make_chief(self.tmp, "bud", cfg=cfg)
        plan = c.run("audit the dashboard data")
        self.assertLessEqual(c.ledger.calls, 5)
        self.assertTrue(any(t.status == "needs_human" and "budget" in t.note for t in plan.tasks.values()))

    def test_circuit_breaker_stops_identical_failures(self):
        c, plan = self.run_audit(run_id="cb", injections=["report:flaw:9"])
        t = plan.tasks["T9"]
        reviews = [h for h in t.history if h["outcome"].startswith("review_failed")]
        self.assertLess(len(reviews), 9)
        self.assertIn(t.status, ("needs_human", "done"))

    def test_change_requirement_reuses_cached_work(self):
        c, _ = self.run_audit(run_id="ch")
        c2 = make_chief(self.tmp, "ch")
        plan = c2.change("research the top 7 stalest counters")
        self.assertEqual(plan.version, 2)
        research = [t for t in plan.tasks.values() if t.type == "research"]
        self.assertEqual(len(research), 7)
        self.assertEqual(sum(t.reused for t in research), 5)  # the 5 existing research results were reused

    def test_world_change_redoes_only_affected_counter(self):
        c, plan1 = self.run_audit(run_id="wc")
        edited = Path(self.tmp) / "edited.html"
        html = HTML.read_text(encoding="utf-8")
        self.assertIn("price:9.03,", html)
        edited.write_text(html.replace("price:9.03,", "price:8.10,"), encoding="utf-8")
        c2 = make_chief(self.tmp, "wc", html=edited)
        plan = c2.change("")
        reused = {t.id for t in plan.tasks.values() if t.type == "research" and t.reused}
        self.assertTrue({"R:KIPREIT", "R:KOSSAN", "R:MRDIY", "R:WPRTS"} <= reused)

    def test_cannot_start_same_run_twice(self):
        self.run_audit(run_id="dup")
        with self.assertRaises(ValueError):
            make_chief(self.tmp, "dup").run("again")

    def test_inject_rejected_on_real_backend(self):
        with self.assertRaises(ValueError):
            make_chief(self.tmp, "x", llm=AnthropicLLM(client=NS()), injections=["triage:transient:1"])


class PlannerTests(unittest.TestCase):
    cfg = load_config()

    def test_template_is_valid(self):
        tasks, errs = validate(TEMPLATE, self.cfg)
        self.assertEqual(errs, [])

    def test_rejects_bad_plans(self):
        bad = [{"tasks": [{"id": "a", "type": "nope"}]},
               {"tasks": [{"id": "a", "type": "research"}, {"id": "r", "type": "report"}]},
               {"tasks": [{"id": "a", "type": "extract", "depends_on": ["b"]}, {"id": "b", "type": "extract", "depends_on": ["a"]},
                          {"id": "r", "type": "report"}]},
               {"tasks": [{"id": "a", "type": "extract"}]}, "garbage", {}]
        for spec in bad:
            self.assertTrue(validate(spec, self.cfg)[1], spec)

    @unittest.skipUnless(HAS_NODE and HTML.exists(), "needs node")
    def test_garbage_planner_output_falls_back_to_template(self):
        class Garbage(MockLLM):
            def complete(self, **kw):
                if kw.get("role") == "planner":
                    from cos.llm import LLMResponse
                    return LLMResponse("I would be happy to help! No JSON here.", 10, 10, kw["model"])
                return super().complete(**kw)
        tmp = tempfile.mkdtemp()
        try:
            plan = make_chief(tmp, "g", llm=Garbage()).run("audit")
            self.assertEqual(plan.tasks["T1"].type, "extract")
            self.assertTrue(all(t.status in ("done", "needs_approval") for t in plan.tasks.values()))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class LLMAdapterTests(unittest.TestCase):
    def fake_client(self, responses):
        calls = []
        def create(**kw):
            calls.append(kw)
            return responses.pop(0)
        return NS(messages=NS(create=create)), calls

    def resp(self, text="{}", stop="end_turn"):
        return NS(content=[NS(type="text", text=text)], stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5))

    def test_parse_json_variants(self):
        self.assertEqual(parse_json('{"a":1}'), {"a": 1})
        self.assertEqual(parse_json('```json\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(parse_json('Sure! {"a":1} hope that helps'), {"a": 1})

    def test_request_shape(self):
        cl, calls = self.fake_client([self.resp('{"ok":true}')])
        out = AnthropicLLM(cl).complete(model="m", system="s", prompt="p", effort="high", tools=[{"type": "t"}])
        self.assertEqual(calls[0]["output_config"], {"effort": "high"})
        self.assertEqual(calls[0]["tools"], [{"type": "t"}])
        self.assertNotIn("thinking", calls[0])
        self.assertNotIn("temperature", calls[0])
        self.assertEqual((out.in_tokens, out.out_tokens), (10, 5))

    def test_pause_turn_continues(self):
        cl, calls = self.fake_client([self.resp("", "pause_turn"), self.resp("done")])
        out = AnthropicLLM(cl).complete(model="m", system="s", prompt="p")
        self.assertEqual(len(calls), 2)
        self.assertEqual(out.text, "done")
        self.assertEqual(calls[1]["messages"][-1]["role"], "assistant")

    def test_refusal_is_fatal(self):
        cl, _ = self.fake_client([self.resp("", "refusal")])
        with self.assertRaises(FatalLLMError):
            AnthropicLLM(cl).complete(model="m", system="s", prompt="p")

    def test_exception_classification(self):
        for code in (429, 500, 503, 529):
            e = Exception("x"); e.status_code = code
            self.assertIsInstance(classify_exception(e), TransientError)
        e = Exception("x"); e.status_code = 400
        self.assertNotIsInstance(classify_exception(e), TransientError)
        class APIConnectionError(Exception): pass
        self.assertIsInstance(classify_exception(APIConnectionError("net")), TransientError)


if __name__ == "__main__":
    unittest.main()
