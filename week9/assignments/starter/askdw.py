"""
askdw.py - ask the PakFreight warehouse a question in English.

    question
      -> CALL 1  route      which of six classes
      -> CALL 2  plan       JSON against the contract
           validate()       code, between the plan and the engine
           -> CALL 2R       repair, at most MAX_REPAIRS times
      -> engine.execute()   no model touches a number
      -> evidence gate      code: is there enough data to say this at all?
      -> CALL 3  narrate    answer card from the result only
      -> CALL 4  critique   does the result carry every claim

    python askdw.py --provider ollama --model llama3.2 --qid Q06 --planner v4
    python askdw.py --provider anthropic --all --planner v4 --runs 3
"""

import argparse
import copy
import csv
import json
import os
import re
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import engine                                                   # noqa: E402
import validate as V                                            # noqa: E402
from llm import LLM                                             # noqa: E402

DATA = os.environ.get("ASKDW_DATA", os.path.join(os.path.dirname(HERE), "data"))
PROMPTS = os.path.join(HERE, "prompts")
MAX_REPAIRS = 2
CLASSES = ["answerable", "answerable_as_of", "ambiguous", "unsupportable",
           "out_of_grain", "no_such_attribute"]

ROUTE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["class", "reason", "missing"],
    "properties": {"class": {"type": "string", "enum": CLASSES},
                   "reason": {"type": "string"},
                   "missing": {"type": ["string", "null"]}},
}

CRITIQUE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["supported", "violations"],
    "properties": {
        "supported": {"type": "boolean"},
        "violations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["claim", "why"],
            "properties": {"claim": {"type": "string"}, "why": {"type": "string"}}}},
    },
}


def prompt(name):
    with open(os.path.join(PROMPTS, name + ".md"), encoding="utf-8") as fh:
        # HTML comments are notes for the reader, not instructions for the model
        return re.sub(r"<!--.*?-->", "", fh.read(), flags=re.S).strip()


def gold():
    with open(os.path.join(DATA, "questions_gold.csv"), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def system_prefix(wh):
    """
    Schema card + plan schema: byte-identical on every call, so it can be cached.
    The measure list is rebuilt from measures.yaml so it cannot drift from it.
    """
    with open(os.path.join(DATA, "schema_card.json"), encoding="utf-8") as fh:
        card = json.load(fh)
    card["measures"] = [
        {"name": n, "expr": m["expr"], "kind": m["kind"], "unit": m["unit"],
         "grain": m["grain"], "groupable_by": m["by"]}
        for n, m in wh["measures"].items()]
    card.pop("measures_not_yet_defined", None)
    with open(os.path.join(DATA, "plan_schema.json"), encoding="utf-8") as fh:
        schema = json.load(fh)
    return ("SCHEMA CARD\n" + json.dumps(card, separators=(",", ":"))
            + "\n\nPLAN SCHEMA\n" + json.dumps(schema, separators=(",", ":")) + "\n\n")


def api_schema(node):
    """
    plan_schema.json uses keywords that constrained-output APIs reject
    (pattern, maxItems, minimum...). Strip them for the request only;
    validate.py still checks every one of those limits.
    """
    drop = {"$schema", "title", "pattern", "maxItems", "minItems", "minimum", "maximum"}
    if isinstance(node, list):
        return [api_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: api_schema(v) for k, v in node.items() if k not in drop}
    if "enum" in out and isinstance(out.get("type"), list):
        out.pop("type")
    return out


# ------------------------------------------------------------------ calls
def plan_call(question, llm, wh, contract, planner, prefix, route=None):
    user = f"Question: {question}"
    if route:
        user += f"\nRouter class: {route['class']}. Router note: {route.get('reason', '')}"
    return llm.json(system=prefix + prompt("plan_" + planner), user=user,
                    schema=api_schema(contract["plan_schema"]), label="plan")


def check(reply, contract, wh):
    if not isinstance(reply.data, dict):
        return [V.Violation("R0_NOT_AN_OBJECT",
                            reply.raw_json_error or "the model did not return a JSON object",
                            "reply with the plan object only")]
    return V.validate(reply.data, contract, wh["measures"])


def evidence_gate(plan, result, wh, route_class):
    """
    Code, not prompt: can the loaded data carry this claim at all?
    Applies to any comparison, and to anything the router called unsupportable.
    """
    if not (plan.get("compare_to") or route_class == "unsupportable"):
        if result["empty"]:
            return "NO_ROWS_MATCHED"
        if all(r["value"] is None for r in result["rows"]):
            return "BELOW_VOLUME_FLOOR"
        return None

    months = [plan["period"]["month"]]
    if plan.get("compare_to"):
        months.append(plan["compare_to"]["month"])
    if route_class == "unsupportable":
        # the claim is about something too thin to carry, so test every month
        months = sorted(wh["facts"])

    fields = V.referenced_fields(plan)
    if any(f.startswith("DimCustomer.") for f in fields):
        if any(all(r["CustomerKey"] == engine.UNKNOWN for r in wh["facts"][m]) for m in months):
            return "NO_OVERLAP"

    usable = None
    for month in months:
        probe = dict(plan, period={"month": month}, compare_to=None, limit=None)
        res = engine.execute(probe, wh)
        labels = {tuple(r.get(g) for g in plan["group_by"])
                  for r in res["rows"] if r["value"] is not None}
        usable = labels if usable is None else usable & labels
    if not usable:
        lane = any(f.startswith("DimRoute.") for f in fields)
        if lane or not result["empty"]:
            return "BELOW_VOLUME_FLOOR"
        return "NO_ROWS_MATCHED"
    # the router says unsupportable and code cannot confirm it: publish nothing
    return "ROUTER_UNSUPPORTABLE" if route_class == "unsupportable" else None


def fmt(value, measure):
    if value is None:
        return None
    if measure == "cost_per_kg":
        return f"{value:.4f}"
    if measure.endswith("_rate"):
        return f"{value:.4f}"
    return str(int(value))


def narrator_payload(plan, result):
    """Everything the narrator may see. No question wording, no schema card."""
    m = result["measure"]

    def rows(res):
        return [{**{g: r[g] for g in result["group_by"]},
                 "value": fmt(r["value"], m), "rows": r["n"], "kg": r["kg"]}
                for r in res["rows"]]

    axes = result["coverage"]["unknown_member_by_axis"]
    lane = axes.get("DimRoute", {"rows": 0, "kg": 0})
    status = axes.get("DimStatus", {"rows": 0, "kg": 0})
    uses_customer = any(f.startswith("DimCustomer.") for f in V.referenced_fields(plan))
    out = {
        "measure": m, "unit": result["unit"], "period": result["period"],
        "filters": result["filters"], "group_by": result["group_by"],
        "as_of": plan["as_of"] if uses_customer else "not needed (no versioned attribute used)",
        "result": rows(result), "rows_in_answer": result["coverage"]["rows_in_answer"],
        "rows_in_period": result["coverage"]["period_rows"],
        "not_covered": (
            f"Across the whole period: {lane['rows']} rows ({lane['kg']} kg) have no resolvable "
            f"lane; separately, {status['rows']} rows ({status['kg']} kg) have no recognised "
            f"status."),
    }
    if "compare_to" in result:
        out["compare_to"] = {"period": result["compare_to"]["period"],
                             "result": rows(result["compare_to"])}
    return out


def code_card(p):
    """The fallback card, built without a model, when the critic rejects the prose."""
    parts = []
    for r in p["result"]:
        label = ", ".join(str(r[g]) for g in p["group_by"])
        value = "not shown (too few rows)" if r["value"] is None else f"{r['value']} {p['unit']}"
        parts.append(f"{label}: {value}" if label else value)
    if "compare_to" in p:
        before = "; ".join(
            f"{', '.join(str(r[g]) for g in p['group_by']) or 'all'}: {r['value'] or 'not shown'}"
            for r in p["compare_to"]["result"])
        parts.append(f"{p['compare_to']['period']} for comparison: {before}")
    filters = ", ".join(f"{f['field']} {f['op']} {f['value']}" for f in p["filters"]) or "none"
    return "\n".join([
        "Answer: " + "; ".join(parts),
        f"Measure: {p['measure']}",
        f"Filters and grouping: period {p['period']}; filters: {filters}; "
        f"grouped by: {', '.join(p['group_by']) or 'nothing'}",
        f"Resolved as of: {p['as_of']}",
        f"Rows: {p['rows_in_answer']}",
        f"Not covered: {p['not_covered']}"])


REFUSALS = {
    "BELOW_VOLUME_FLOOR": "There are too few shipments in at least one month to support this, "
                          "so nothing is being ranked or named.",
    "NO_OVERLAP": "February has no customer on any row, so customers cannot be compared "
                  "between February and March.",
    "OUT_OF_GRAIN": "The warehouse holds one row per shipment with one date, which cannot "
                    "produce this.",
    "NO_SUCH_ATTRIBUTE": "The warehouse does not hold what this question needs.",
    "NO_ROWS_MATCHED": "No rows matched those filters. That is not the same as a total of zero.",
    "ROUTER_UNSUPPORTABLE": "The question was judged unsupportable, so no figure is published.",
}


def clarification(question, route, wh):
    if re.search(r"\b(this|last|next) (week|month|quarter|year)\b|\btoday\b|\byesterday\b",
                 question, re.I):
        return "RELATIVE_DATE", ("That relative date is not a loaded period. "
                                 "Which period: February 2026 or March 2026?")
    missing = str(route.get("missing") or "") + " " + str(route.get("reason") or "")
    if re.search(r"\bmeasure\b", missing, re.I):
        return "NO_MEASURE", (f"Which measure ({', '.join(wh['measures'])}) "
                              f"and which period?")
    return "NO_PERIOD", "Which period: February 2026 or March 2026?"


# =============================================================== the pipeline
def ask(question, llm, wh, contract, planner="v4", log=None):
    record = {"question": question, "route": None, "plan": None, "violations": [],
              "repairs": 0, "result": None, "answer": None, "critique": None,
              "outcome": None, "refusal_reason": None, "spend": None}
    first_call = len(llm.calls)
    prefix = system_prefix(wh)

    def done(outcome, reason=None, answer=None):
        record.update(outcome=outcome, refusal_reason=reason,
                      answer=answer or REFUSALS.get(reason))
        calls = llm.calls[first_call:]
        record["spend"] = {
            "calls": len(calls),
            "input_tokens": sum(c.input_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "cache_read_tokens": sum(c.cache_read_tokens for c in calls),
            "usd": round(sum(c.usd for c in calls), 6)}
        return record

    # CALL 1: route
    reply = llm.json(system=prefix + prompt("route"), user=question,
                     schema=ROUTE_SCHEMA, label="route")
    route = reply.data if isinstance(reply.data, dict) else {}
    record["route"] = route
    cls = route.get("class")
    if cls not in CLASSES:
        return done("failed", "BAD_ROUTE")
    if cls == "ambiguous":
        code, text = clarification(question, route, wh)
        return done("clarified", code, "clarify: " + text)
    if cls in ("out_of_grain", "no_such_attribute"):
        code = cls.upper()
        extra = f" Missing: {route['missing']}." if route.get("missing") else ""
        return done("refused", code, REFUSALS[code] + extra)

    # CALL 2 (+ 2R): plan, validate, repair
    reply = plan_call(question, llm, wh, contract, planner, prefix, route)
    while True:
        bad = check(reply, contract, wh)
        record["violations"] += [{"attempt": record["repairs"], "code": v.code,
                                  "message": v.message} for v in bad]
        if not bad:
            break
        if any(v.code == "R7_NO_CUSTOMER_AXIS" for v in bad):
            return done("refused", "NO_OVERLAP")           # no repair can fix it
        if record["repairs"] >= MAX_REPAIRS:
            if any(v.code == "R2_NO_SUCH_FIELD" for v in bad):
                return done("refused", "NO_SUCH_ATTRIBUTE")
            return done("failed", "UNREPAIRABLE_PLAN",
                        "No answer: a valid plan could not be produced.")
        record["repairs"] += 1
        user = (f"Question: {question}\nRejected plan: "
                f"{json.dumps(reply.data) if reply.data else reply.text[:800]}\n"
                "Violations:\n" + "\n".join(str(v) for v in bad))
        reply = llm.json(system=prefix + prompt("repair"), user=user,
                         schema=api_schema(contract["plan_schema"]), label="repair")
    plan = reply.data
    record["plan"] = plan

    # execute: no model
    try:
        result = engine.execute(plan, wh)
        reason = evidence_gate(plan, result, wh, cls)
    except (engine.PlanError, KeyError, TypeError) as exc:
        return done("failed", "ENGINE_ERROR", f"No answer: {exc}")
    if reason:
        # keep lane names out of everything a refusal writes down
        redacted = copy.deepcopy(plan)
        for f in redacted["filters"]:
            if f["field"].startswith("DimRoute."):
                f["value"] = "<redacted>"
        record["plan"] = redacted
        record["route"] = {"class": cls}
        return done("refused", reason)

    payload = narrator_payload(plan, result)
    record["result"] = payload

    # CALL 3: narrate (no question, no schema card)
    card = llm.text(system=prompt("narrate"), user=json.dumps(payload), label="narrate").text.strip()

    # CALL 4: critique
    verdict = llm.json(system=prompt("critique"),
                       user="RESULT:\n" + json.dumps(payload) + "\n\nTEXT:\n" + card,
                       schema=CRITIQUE_SCHEMA, label="critique").data
    record["critique"] = verdict
    record["narration"] = card
    if not (isinstance(verdict, dict) and verdict.get("supported") is True and card):
        record["card_source"] = "code fallback (critic rejected or unreadable)"
        return done("answered", answer=code_card(payload))
    record["card_source"] = "model"
    return done("answered", answer=card)


# ---------------------------------------------------------------- extra modes
def run_ablation(llm, wh, contract, planner):
    """Plan call only, question only, no router and no repair: the prompt alone."""
    prefix = system_prefix(wh)
    for g in gold():
        before = len(llm.calls)
        reply = plan_call(g["Question"], llm, wh, contract, planner, prefix)
        bad = check(reply, contract, wh)
        rec = {"mode": "ablation", "qid": g["QID"], "planner": planner,
               "plan": reply.data, "violations": [v.code for v in bad],
               "value": None, "empty": None}
        if not bad:
            try:
                res = engine.execute(reply.data, wh)
                m = res["measure"]
                rec["empty"] = res["empty"]
                if res["group_by"]:
                    rec["value"] = {str(r[res["group_by"][0]]): fmt(r["value"], m)
                                    for r in res["rows"]}
                else:
                    rec["value"] = fmt(res["rows"][0]["value"], m)
            except (engine.PlanError, KeyError, TypeError) as exc:
                rec["violations"] = [f"ENGINE_ERROR: {exc}"]
        # no lane is named in anything this system writes down
        p = rec["plan"]
        if isinstance(p, dict) and "DimRoute." in json.dumps(p):
            for f in p.get("filters") or []:
                if isinstance(f, dict) and str(f.get("field")).startswith("DimRoute."):
                    f["value"] = "<redacted>"
            if rec["value"] is not None:
                rec["value"] = "<redacted: lane result>"
        c = llm.calls[before:]
        rec["spend"] = {"calls": len(c), "input_tokens": sum(x.input_tokens for x in c),
                        "output_tokens": sum(x.output_tokens for x in c),
                        "cache_read_tokens": sum(x.cache_read_tokens for x in c),
                        "usd": round(sum(x.usd for x in c), 6)}
        yield rec


def meta(args, llm):
    return {"provider": args.provider, "model": llm.model,
            "date": datetime.now().strftime("%Y-%m-%d")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--provider", default="mock", choices=["anthropic", "ollama", "mock"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--planner", default="v4", help="which prompts/plan_vN.md to use")
    ap.add_argument("--qid", help="run one question from questions_gold.csv")
    ap.add_argument("--all", action="store_true", help="run all 24")
    ap.add_argument("--out", default="runs.jsonl")
    ap.add_argument("--runs", type=int, default=1, help="repeat, for the stability column")
    args = ap.parse_args(argv)

    if args.provider == "ollama" and not args.model:
        args.model = "llama3.2"
    llm = LLM(provider=args.provider, **({"model": args.model} if args.model else {}))
    wh = engine.load_warehouse(DATA)
    contract = V.load_contract(DATA)

    if args.all:
        questions = [(g["QID"], g["Question"]) for g in gold()]
    elif args.qid:
        questions = [(g["QID"], g["Question"]) for g in gold() if g["QID"] == args.qid]
    elif args.question:
        questions = [("ad-hoc", args.question)]
    else:
        ap.error("give a question, --qid or --all")

    with open(args.out, "a", encoding="utf-8") as fh:
        for run in range(1, args.runs + 1):
            for qid, q in questions:
                rec = ask(q, llm, wh, contract, planner=args.planner)
                rec.update({"mode": "pipeline", "qid": qid, "run": run,
                            "planner": args.planner, **meta(args, llm)})
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                print(f"{qid}  {rec['outcome']:9}  {rec['refusal_reason'] or ''}")
                if len(questions) == 1:
                    print(rec["answer"])
    print(json.dumps(llm.spend(), indent=2))


if __name__ == "__main__":
    main()
