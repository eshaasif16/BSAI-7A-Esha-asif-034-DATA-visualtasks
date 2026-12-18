"""
evaluate.py - score runs.jsonl against the gold set and write eval_report.md.

    python evaluate.py ../runs.jsonl --out ../eval_report.md
"""

import argparse
import collections
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ASKDW_DATA", os.path.join(os.path.dirname(HERE), "data"))
CLASSES = ["answerable", "answerable_as_of", "ambiguous", "unsupportable",
           "out_of_grain", "no_such_attribute"]


# ------------------------------------------------------------------ GIVEN
def canon_number(text):
    """One way of writing a number, so 8.382 and 8.3820 and '8.3820' agree."""
    try:
        return f"{float(str(text).replace(',', '').strip()):.4f}"
    except (TypeError, ValueError):
        return None


def canon_answer(value, shape):
    """
    Canonical form of one answer, for comparison with the Expected column.

      scalar  -> '147037000' or '8.3820'
      table   -> 'label=value;label=value', sorted by label
      refusal -> 'refuse: CODE'
      clarify -> 'clarify: ...'  (compared loosely: the code, not the wording)
    """
    if value is None:
        return "none"
    if shape == "table":
        if isinstance(value, dict):
            pairs = value.items()
        else:
            pairs = [(r["label"], r["value"]) for r in value]
        return ";".join(f"{k}={canon_number(v) if '.' in str(v) else int(float(v))}"
                        for k, v in sorted(pairs))
    s = str(value).strip()
    if s.startswith(("refuse", "clarify")):
        return s.split(":")[0].strip() + ": " + s.split(":", 1)[1].strip()
    n = canon_number(s)
    if n is None:
        return s
    return n if "." in s else str(int(float(n)))


def matches(got, expected, shape):
    """Scalar and table answers must match exactly. A refusal must match its CODE."""
    g, e = canon_answer(got, shape), canon_answer(expected, shape)
    if shape in ("refusal", "clarify"):
        return g.split(":")[0] == e.split(":")[0] and (
            shape == "clarify" or g.split(":")[1].strip() == e.split(":")[1].strip())
    if shape == "scalar" and e.endswith(".0000") is False and "." not in e:
        return g.replace(".0000", "") == e
    return g == e


def load(answers_path):
    gold = {}
    with open(os.path.join(DATA, "questions_gold.csv"), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            gold[row["QID"]] = row
    runs = []
    with open(answers_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                runs.append(json.loads(line))
    return gold, runs


# ------------------------------------------------------------------- YOURS
def expected(g):
    if g["ExpectedShape"] == "table":
        return dict(p.split("=") for p in g["Expected"].split(";"))
    return g["Expected"]


def value_ok(got, g):
    if got is None:
        return False
    shape = g["ExpectedShape"]
    if shape == "table":
        if not isinstance(got, dict) or any(v is None for v in got.values()):
            return False
    elif isinstance(got, dict):
        return False
    return matches(got, expected(g), shape)


def answered_value(rec):
    """The engine's number(s), not whatever the prose said."""
    if rec["outcome"] != "answered":
        return None
    res = rec["result"]
    if not res["group_by"]:
        return res["result"][0]["value"]
    if len(res["group_by"]) != 1:
        return None
    return {str(r[res["group_by"][0]]): r["value"] for r in res["result"]}


def correct(rec, g):
    shape = g["ExpectedShape"]
    if shape in ("scalar", "table"):
        ok = value_ok(answered_value(rec), g)
        if ok and g["ExpectedClass"] == "answerable_as_of":
            ok = rec["plan"]["as_of"] == "2026-03-31"
        return ok
    if shape == "clarify":
        return rec["outcome"] == "clarified"
    return rec["outcome"] == "refused" and rec["refusal_reason"] == g["RefusalReason"]


def rate(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else "n/a (0 cases)"


def signature(rec):
    return json.dumps([rec["outcome"], rec["refusal_reason"] if rec["outcome"] != "clarified" else "",
                       answered_value(rec)], sort_keys=True)


def score(gold, runs):
    by = lambda shapes: [r for r in runs if gold[r["qid"]]["ExpectedShape"] in shapes]
    planned = [r for r in runs if r.get("plan") or r["violations"]]
    invalid = [r for r in planned if r["violations"]
               and not any(v["code"] == "R7_NO_CUSTOMER_AXIS" for v in r["violations"])]
    must_refuse = by(("refusal",))
    refused = [r for r in runs if r["outcome"] == "refused"]
    right_refusals = [r for r in refused if gold[r["qid"]]["ExpectedShape"] == "refusal"]
    numeric = by(("scalar", "table"))
    per_q = collections.defaultdict(list)
    for r in runs:
        per_q[r["qid"]].append(signature(r))
    n_runs = max(len(v) for v in per_q.values())
    usd = sum(r["spend"]["usd"] for r in runs)
    answered = sum(r["outcome"] == "answered" for r in runs)
    m = {
        "plan_valid_rate": rate(sum(not r["violations"] for r in planned), len(planned)),
        "repair_rescue_rate": rate(sum(r["plan"] is not None and r["repairs"] == 1
                                       for r in invalid), len(invalid)),
        "class_accuracy": rate(sum(r["route"].get("class") == gold[r["qid"]]["ExpectedClass"]
                                   for r in runs), len(runs)),
        "numeric_exact": rate(sum(correct(r, gold[r["qid"]]) for r in numeric), len(numeric)),
        "refusal_recall": rate(sum(r["outcome"] == "refused" for r in must_refuse), len(must_refuse)),
        "refusal_precision": rate(len(right_refusals), len(refused)),
        "reason_accuracy": rate(sum(r["refusal_reason"] == gold[r["qid"]]["RefusalReason"]
                                    for r in right_refusals), len(right_refusals)),
        "stability": (rate(sum(len(set(v)) == 1 and len(v) == n_runs for v in per_q.values()),
                           len(per_q)) + f" over {n_runs} run(s)"),
        "spend": (f"{sum(r['spend']['calls'] for r in runs)} calls, "
                  f"{sum(r['spend']['input_tokens'] for r in runs):,} input, "
                  f"{sum(r['spend']['output_tokens'] for r in runs):,} output, "
                  f"{sum(r['spend']['cache_read_tokens'] for r in runs):,} cache-read tokens, "
                  f"USD {usd:.4f}, USD {usd / answered if answered else 0:.4f} per answered question"),
    }
    m["failures (not refusals)"] = str(sum(r["outcome"] == "failed" for r in runs))
    m["refusals"] = str(len(refused))
    return m


def confusion(gold, runs):
    grid = collections.Counter((gold[r["qid"]]["ExpectedClass"], r["route"].get("class"))
                               for r in runs)
    cols = CLASSES + ([None] if any(k[1] not in CLASSES for k in grid) else [])
    lines = ["| expected \\ routed | " + " | ".join(str(c or "unreadable") for c in cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for e in CLASSES:
        cells = [sum(n for (x, y), n in grid.items()
                     if x == e and (y == c if c else y not in CLASSES)) for c in cols]
        lines.append(f"| {e} | " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def ablation_table(gold, rows):
    lines = ["| variant | valid first try | rule followed: as_of set (Q05-Q08) | numeric exact, no repair "
             "| missing field left visible (Q21-Q24) | output tokens | USD |", "|---" * 7 + "|"]
    stats = {}
    for p in sorted({r["planner"] for r in rows}):
        rs = [r for r in rows if r["planner"] == p]
        asof = [r for r in rs if gold[r["qid"]]["ExpectedClass"] == "answerable_as_of"]
        num = [r for r in rs if gold[r["qid"]]["ExpectedShape"] in ("scalar", "table")]
        nsa = [r for r in rs if gold[r["qid"]]["ExpectedClass"] == "no_such_attribute"]
        followed = sum(str((r["plan"] or {}).get("as_of") or "").startswith("2026-03") for r in asof)
        valid = sum(not r["violations"] for r in rs)
        exact = sum(value_ok(r["value"], gold[r["qid"]]) for r in num)
        visible = sum(any(c.startswith(("R1", "R2")) for c in r["violations"]) for r in nsa)
        stats[p] = {"valid": valid / len(rs), "asof": followed / len(asof),
                    "exact": exact / len(num), "followed": followed, "asof_n": len(asof)}
        lines.append(f"| {p} | {rate(valid, len(rs))} | {rate(followed, len(asof))} | "
                     f"{rate(exact, len(num))} | {rate(visible, len(nsa))} | "
                     f"{sum(r['spend']['output_tokens'] for r in rs):,} | "
                     f"{sum(r['spend']['usd'] for r in rs):.4f} |")
    return "\n".join(lines), stats


def report(gold, records, path):
    pipe = [r for r in records if r.get("mode") != "ablation"]
    abl = [r for r in records if r.get("mode") == "ablation"]
    if not pipe:
        sys.exit("no pipeline records to score")
    if any(r["provider"] == "mock" or r["provider"] == "test" for r in pipe):
        print("WARNING: these records are not from a real model and are not gradeable")
    head = pipe[0]
    planners = collections.Counter(r["planner"] for r in pipe)
    best = planners.most_common(1)[0][0]
    pipe = [r for r in pipe if r["planner"] == best]
    out = ["# Week 9 - evaluation report", "",
           f"Provider: **{head['provider']}**, model: **{head['model']}**, run on {head['date']}.",
           f"Planner variant: **{best}**. Records: {len(pipe)}.", "",
           "## 1. Metrics", "", "| metric | result |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in score(gold, pipe).items()]
    out += ["", "## 2. Four-variant ablation", ""]
    if abl:
        table, stats = ablation_table(gold, abl)
        counts = {p: len([r for r in abl if r["planner"] == p]) // 24 for p in stats}
        runs_each = ", ".join(f"{p}: {n}" for p, n in counts.items())
        out += [f"Plan call only, all 24 questions, runs per variant ({runs_each}), no router and "
                "no repair, so the only thing that changes between rows is the prompt.", "", table, ""]
        v1, v4 = stats.get("v1"), stats.get("v4")
        if v1 and v4:
            gap = 100 * (1 - v4["asof"])
            out += [
                "### v4: why the rule is still in the validator", "",
                f"v1 put a March date on {100 * v1['asof']:.1f}% of the customer questions. v4, with R5 "
                f"written into the prompt, did it on {v4['followed']} of {v4['asof_n']} "
                f"({100 * v4['asof']:.1f}%), a gap of {gap:.1f} points from the validator, which "
                "rejects a missing date every time.", "",
                "A miss here is not a small error. The plan still validates against the schema, the "
                "total still reconciles to 17,542,050 kg, and 883,350 kg is sitting in the wrong "
                "province, or Electronics comes back with no rows. Nobody reading the card can see "
                "that. A follow rate measured on a dozen tries, however high, is an observation and not "
                "a guarantee. The prompt lowers how often a repair call is needed; the code "
                "decides whether the wrong version can reach the engine at all.", ""]
    else:
        out += ["No ablation records in this file.", ""]
    out += ["## 3. Router confusion matrix", "", confusion(gold, pipe), "",
            "## 4. Questions the system got wrong", ""]
    wrong = [r for r in pipe if not correct(r, gold[r["qid"]])]
    if wrong:
        out += ["| run | qid | expected | got |", "|---|---|---|---|"]
        for r in wrong:
            g = gold[r["qid"]]
            want = g["Expected"] or f"refuse: {g['RefusalReason']}"
            got = (answered_value(r) if r["outcome"] == "answered"
                   else f"{r['outcome']}: {r['refusal_reason']}")
            out.append(f"| {r['run']} | {r['qid']} | {want} | {got} |".replace("\n", " "))
    else:
        out.append("None on these runs.")
    repaired = collections.Counter(v["code"] for r in pipe for v in r["violations"])
    fallback = sum(str(r.get("card_source", "")).startswith("code") for r in pipe)
    out += ["", "Violations seen (including repaired ones): "
            + (", ".join(f"{k} x{v}" for k, v in repaired.items()) or "none"),
            f"Answer cards replaced by the code fallback after the critic rejected them: {fallback}.",
            "", "## 5. The bill", ""]
    every = pipe + abl
    total_usd = sum(r["spend"]["usd"] for r in every)
    answered = sum(r["outcome"] == "answered" for r in pipe)
    out += [f"- Best variant: {score(gold, pipe)['spend']}.",
            f"- Everything including the ablation: {sum(r['spend']['calls'] for r in every)} calls, "
            f"USD {total_usd:.4f}; answered questions in the pipeline runs: {answered}.",
            "- Refused and clarified questions stop early, so the real call count is below 24 x 4.",
            "", "## 6. Design decisions", "",
            "**What each class does.** `ambiguous` asks a clarifying question. `out_of_grain` and "
            "`no_such_attribute` refuse straight after the router. The other three go on to a plan. "
            "For `unsupportable` the refusal code comes from the data (rule R7 or the volume floor), "
            "not from the model.", "",
            "**What the narrator sees.** Result rows, measure, unit, filters, as_of and coverage. It "
            "never sees the question or the schema card, so it cannot write the answer the question "
            "was fishing for. It cannot explain causes either, which is intended.", "",
            "**Repair.** The model sees the question, its rejected plan and all violations together, "
            f"at most {2} times. R7 is not repaired because no plan can create February customers.",
            "", "**The three rules, and why they are not only prompt text.**", "",
            "- R5 (as_of required): a model asked a plain March question has no reason to know the "
            "customer table changed in April. The check is exact, so it belongs in code.",
            "- R6 (as_of inside the period): a model told to add a date may add today's, 2026-05-04, "
            "which gives the current versions again. A prompt can ask; only code can compare dates "
            "every time.",
            "- R7 (no customer axis): the fact that every February row has CustomerKey -1 lives in "
            "the data, not in anything the model is shown.", "",
            "**Limits.** The volume floor applies to cost_per_kg and the two rates. total_kg and "
            "total_cost have a floor of 1, so a by-lane total is still published. The relative-date "
            "and NO_MEASURE codes on clarifications are picked by simple pattern matching.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", nargs="?", default="runs.jsonl")
    ap.add_argument("--out", default="eval_report.md")
    args = ap.parse_args(argv)
    gold, runs = load(args.answers)
    if not runs:
        sys.exit(f"{args.answers} is empty - run askdw.py --all first")
    print(f"{len(runs)} records over {len({r['qid'] for r in runs})} questions, "
          f"{len({r.get('planner') for r in runs})} planner variant(s)")
    report(gold, runs, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
