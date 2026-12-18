
"""
The whole graded run in one command (from the assignments folder):

    python run_all.py --provider ollama --model llama3.2
    python run_all.py --provider anthropic --model claude-haiku-5-5

Writes runs.jsonl, eval_report.md, critic_results.json and fills honesty.md.
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "starter"))

import askdw  # noqa: E402
import evaluate  # noqa: E402

MODE_TABLE = """| Mode | Feb share of kg | Mar share of kg | Feb PKR/kg | Mar PKR/kg |
|---|---|---|---|---|
| Marine | 35.69% | 24.79% | 7.8354 | 7.5337 |
| Rail | 51.02% | 51.01% | 8.7553 | 9.4187 |
| Road | 13.29% | 24.20% | 7.8674 | 7.0659 |
| All modes | 100% | 100% | 8.3090 | 8.3820 |
Measure: cost_per_kg = total freight cost / total kilograms. March rows: 1200."""


def narrations():
    with open(os.path.join(askdw.DATA, "narrations.md"), encoding="utf-8") as fh:
        text = fh.read()
    found = re.findall(r"^## (N\d)\s*\n\s*>\s*(.+?)$", text, flags=re.M)
    assert len(found) == 3, "could not read the three narrations"
    return found


def province_table(wh):
    rows = {}
    for label, as_of in (
        ("as of 2026-03-31", "2026-03-31"),
        ("current versions", None),
    ):
        res = askdw.engine.execute(
            {
                "measure": "total_kg",
                "period": {"month": "2026-03"},
                "group_by": ["DimCustomer.HQProvince"],
                "filters": [],
                "as_of": as_of,
            },
            wh,
        )
        rows[label] = {
            r["DimCustomer.HQProvince"]: r["value"]
            for r in res["rows"]
        }
    return "March kilograms by customer HQ province: " + json.dumps(rows)


def critique(llm, wh):
    results = []
    cases = [(n, t, "mode table", MODE_TABLE) for n, t in narrations()]
    cases.append(
        ("N3", dict(narrations())["N3"], "province table", province_table(wh))
    )

    for name, text, table_name, table in cases:
        data = llm.json(
            system=askdw.prompt("critique"),
            user=f"RESULT:\n{table}\n\nTEXT:\n{text}",
            schema=askdw.CRITIQUE_SCHEMA,
            label="critique",
        ).data

        results.append({
            "narration": name,
            "given": table_name,
            "verdict": data,
        })
        print(name, table_name, data)

    return results


def fill_honesty(results, provider, model):
    lines = [
        f"Model: {provider} / {model}.",
        "",
        "| narration | table given | critic said supported? | what it objected to |",
        "|---|---|---|---|",
    ]

    for r in results:
        v = r["verdict"] if isinstance(r["verdict"], dict) else {}
        why = "; ".join(
            f"{x.get('claim')}: {x.get('why')}"
            for x in v.get("violations", [])
        ) or "-"

        lines.append(
            f"| {r['narration']} | {r['given']} | "
            f"{v.get('supported', 'unreadable')} | "
            f"{why.replace('|', '/')} |".replace("\n", " ")
        )

    missed = [
        f"{r['narration']} ({r['given']})"
        for r in results
        if r["narration"] != "N1"
        and isinstance(r["verdict"], dict)
        and r["verdict"].get("supported") is True
    ]

    false_alarm = any(
        r["narration"] == "N1"
        and isinstance(r["verdict"], dict)
        and r["verdict"].get("supported") is False
        for r in results
    )

    lines += [
        "",
        "**Let through by the critic:** "
        + (
            ", ".join(missed)
            if missed
            else "none of N2 or N3 on this single run"
        )
        + (
            ". It also rejected N1, which the table does support."
            if false_alarm
            else "."
        ),
    ]

    path = os.path.join(ROOT, "honesty.md")

    with open(path, encoding="utf-8") as fh:
        doc = fh.read()

    block = (
        "<!-- CRITIC START -->\n"
        + "\n".join(lines)
        + "\n<!-- CRITIC END -->"
    )

    doc = re.sub(
        r"<!-- CRITIC START -->.*?<!-- CRITIC END -->",
        lambda m: block,
        doc,
        flags=re.S,
    )

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--provider",
        required=True,
        choices=["ollama", "anthropic"],
    )
    ap.add_argument("--model")
    ap.add_argument(
        "--runs",
        type=int,
        default=3,
        help="runs of the best variant, and of v4 in the ablation",
    )
    ap.add_argument(
        "--ablation-runs",
        type=int,
        default=1,
        help="runs of v1-v3 in the ablation (the task needs one)",
    )

    args = ap.parse_args()

    if args.provider == "ollama" and not args.model:
        args.model = "llama3.2"

    llm = askdw.LLM(
        provider=args.provider,
        **({"model": args.model} if args.model else {}),
    )

    wh = askdw.engine.load_warehouse(askdw.DATA)
    contract = askdw.V.load_contract(askdw.DATA)

    runs_path = os.path.join(ROOT, "runs.jsonl")

    # RESUME: read existing records instead of deleting or moving them.
    existing_records = []

    if os.path.exists(runs_path):
        with open(runs_path, encoding="utf-8") as existing_fh:
            existing_records = [
                json.loads(line)
                for line in existing_fh
                if line.strip()
            ]

    # Identify fully completed ablation runs.
    ablation_counts = {}

    for r in existing_records:
        if r.get("mode") == "ablation":
            key = (r.get("planner"), r.get("run"))
            ablation_counts[key] = ablation_counts.get(key, 0) + 1

    expected_ablation_records = len(askdw.gold())

    completed_ablation = {
        key
        for key, count in ablation_counts.items()
        if count >= expected_ablation_records
    }

    # Identify pipeline questions already saved for each run.
    completed_pipeline = {
        (r.get("run"), r.get("qid"))
        for r in existing_records
        if r.get("mode") == "pipeline"
    }

    print("Existing records:", len(existing_records))
    print("Completed ablation runs:", len(completed_ablation))
    print("Completed pipeline questions:", len(completed_pipeline))

    # Run the critic and update honesty.md.
    results = critique(llm, wh)

    with open(
        os.path.join(ROOT, "critic_results.json"),
        "w",
        encoding="utf-8",
    ) as fh:
        json.dump(results, fh, indent=2)

    fill_honesty(results, args.provider, llm.model)

    # Append new records without overwriting previous results.
    with open(runs_path, "a", encoding="utf-8") as fh:

        def write(rec):
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()

        # 1. Ablation: four variants, plan call only.
        for planner in ("v1", "v2", "v3", "v4"):
            number_of_runs = (
                args.runs if planner == "v4" else args.ablation_runs
            )

            for run in range(1, number_of_runs + 1):

                if (planner, run) in completed_ablation:
                    print(
                        f"Skipping completed ablation {planner}, run {run}"
                    )
                    continue

                print(f"ablation {planner}, run {run}")

                for rec in askdw.run_ablation(
                    llm, wh, contract, planner
                ):
                    write({
                        **rec,
                        "run": run,
                        "provider": args.provider,
                        "model": llm.model,
                    })

        # 2. Select the best variant from the measurements.
        gold, records = evaluate.load(runs_path)
        _, stats = evaluate.ablation_table(gold, records)

        best = max(
            sorted(stats, reverse=True),
            key=lambda p: (
                stats[p]["exact"],
                stats[p]["valid"],
                stats[p]["asof"],
            ),
        )

        print("best variant:", best)

        # 3. Full pipeline: resume only unfinished questions.
        for run in range(1, args.runs + 1):
            for g in askdw.gold():

                if (run, g["QID"]) in completed_pipeline:
                    print(
                        f"Skipping completed {g['QID']}, run {run}"
                    )
                    continue

                rec = askdw.ask(
                    g["Question"],
                    llm,
                    wh,
                    contract,
                    planner=best,
                )

                rec.update({
                    "mode": "pipeline",
                    "qid": g["QID"],
                    "run": run,
                    "planner": best,
                    "provider": args.provider,
                    "model": llm.model,
                    "date": askdw.datetime.now().strftime("%Y-%m-%d"),
                })

                write(rec)
                completed_pipeline.add((run, g["QID"]))

                print(
                    f"run {run} {g['QID']} "
                    f"{rec['outcome']} "
                    f"{rec['refusal_reason'] or ''}"
                )

    # Generate the final evaluation report.
    gold, records = evaluate.load(runs_path)

    evaluate.report(
        gold,
        records,
        os.path.join(ROOT, "eval_report.md"),
    )

    print(json.dumps(llm.spend(), indent=2))
    print("Done. Now read eval_report.md and honesty.md before you submit.")


if __name__ == "__main__":
    main()
