"""
Offline checks. No model, no network.   python tests/test_checks.py

The FakeModel below replays hand-written plans to test the plumbing only.
Its output is never a graded run and nothing it produces is kept.
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "starter"))

import askdw                                                    # noqa: E402
import evaluate                                                 # noqa: E402
from llm import LLM, Reply                                      # noqa: E402

E, V = askdw.engine, askdw.V
wh = E.load_warehouse(askdw.DATA)
contract = V.load_contract(askdw.DATA)
gold = {g["QID"]: g for g in askdw.gold()}
MAR, FEB, END = "2026-03", "2026-02", "2026-03-31"


def plan(measure, group=(), filters=(), as_of=None, month=MAR, compare=None):
    return {"measure": measure, "period": {"month": month},
            "compare_to": {"month": compare} if compare else None, "group_by": list(group),
            "filters": [{"field": f, "op": "=", "value": v} for f, v in filters],
            "as_of": as_of, "order_by": None, "limit": None}


PROV, LANE, CUST = "DimCustomer.HQProvince", "DimRoute.RouteName", "DimCustomer.CustomerName"
PLANS = {
    "Q01": plan("total_cost"),
    "Q02": plan("total_kg", filters=[("DimMode.ModeName", "Rail")]),
    "Q03": plan("cost_per_kg"),
    "Q04": plan("cost_per_kg", ["DimMode.ModeName"]),
    "Q05": plan("total_kg", [PROV], as_of=END),
    "Q06": plan("total_kg", filters=[("DimCustomer.Sector", "Electronics")], as_of=END),
    "Q07": plan("total_cost", filters=[(CUST, "Keamari Cold Storage")], as_of=END),
    "Q08": plan("total_kg", filters=[(PROV, "Punjab")], as_of=END),
    "Q13": plan("cost_per_kg", [LANE], compare=FEB),
    "Q14": plan("cost_per_kg", filters=[(LANE, "Lahore -> Gujranwala")], compare=FEB),
    "Q15": plan("cost_per_kg", [CUST], as_of=END, compare=FEB),
    "Q16": plan("cost_per_kg", [LANE], month=FEB),
}


class FakeModel(LLM):
    def text(self, system, user, label="", schema=None, retries=2):
        q = next((g for g in gold.values() if g["Question"] in user), None)
        if label == "route":
            out = {"class": q["ExpectedClass"], "reason": "test", "missing": None}
        elif label in ("plan", "repair"):
            out = dict(PLANS[q["QID"]])
            if label == "plan" and q["QID"] == "Q05":
                out["as_of"] = None                      # exercise the repair loop
        elif label == "critique":
            out = {"supported": False, "violations": []}  # exercise the fallback card
        else:
            out = "card"
        reply = Reply(text=out if isinstance(out, str) else json.dumps(out), model="test")
        reply.label = label
        self.calls.append(reply)
        return reply


def run():
    fails = []

    def ok(name, cond):
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails.append(name)

    ok("six measures", len(wh["measures"]) == 6)
    ok("seven rules", len(V.GIVEN_RULES) + len(V.YOUR_RULES) == 7)
    value = lambda p: E.execute(p, wh)["rows"][0]["value"]
    ok("delayed_rate 10.4167", f"{value(plan('delayed_rate')):.4f}" == "10.4167")
    ok("unknown_key_rate 1.7500", f"{value(plan('unknown_key_rate')):.4f}" == "1.7500")
    ok("shipment_count 1200", value(plan("shipment_count")) == 1200)
    for q in ("Q05", "Q06", "Q07", "Q08"):
        bare = dict(PLANS[q], as_of=None)
        ok(f"{q} without as_of is caught by R5",
           [v.code for v in V.validate(bare, contract, wh["measures"])] == ["R5_AS_OF_REQUIRED"])
    late = dict(PLANS["Q08"], as_of="2026-05-04")
    ok("today's date caught by R6",
       [v.code for v in V.validate(late, contract, wh["measures"])] == ["R6_AS_OF_OUTSIDE_PERIOD"])
    ok("February customers caught by R7", "R7_NO_CUSTOMER_AXIS" in
       [v.code for v in V.validate(PLANS["Q15"], contract, wh["measures"])])
    ok("malformed plan does not crash",
       V.validate({"measure": "total_kg", "period": "March"}, contract, wh["measures"]) != [])

    llm = FakeModel(provider="test")
    records = []
    for qid, g in gold.items():
        rec = askdw.ask(g["Question"], llm, wh, contract, planner="v4")
        rec.update({"qid": qid, "run": 1, "planner": "v4", "provider": "test",
                    "model": "test", "date": "-"})
        records.append(rec)
        ok(f"{qid} pipeline gives the gold outcome", evaluate.correct(rec, g))
    lanes = {r["RouteName"] for r in wh["dims"]["DimRoute"].values() if r["RouteName"] != "Unknown"}
    ok("lane filter used by Q14 is a real lane", "Lahore -> Gujranwala" in lanes
       or "Lahore → Gujranwala" in lanes)
    written = " ".join(json.dumps({k: v for k, v in r.items() if k != "question"},
                                  ensure_ascii=False) for r in records)
    ok("no lane named in any output", not any(n in written for n in lanes))
    with tempfile.TemporaryDirectory() as tmp:
        evaluate.report(gold, records, os.path.join(tmp, "r.md"))
        ok("report builds", os.path.getsize(os.path.join(tmp, "r.md")) > 500)
    print(f"\n{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run())
