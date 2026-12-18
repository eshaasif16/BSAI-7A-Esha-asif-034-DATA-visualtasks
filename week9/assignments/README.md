# Week 9 - Ask the Warehouse

```
assignments/
  data/            course data; measures.yaml now has all six measures
    dims/
  starter/         askdw.py, validate.py, engine.py, llm.py, evaluate.py
    prompts/       route, plan_v1..v4, repair, narrate, critique
  tests/           offline checks (no model needed)
  run_all.py       the whole graded run in one command
  honesty.md       written; the critic table fills in when you run
  NEEDS_YOU.md     what is left for you
  QUICKCHECK_NOTES.md
```

## Run

```bash
cd week9/assignments
pip install -r starter/requirements.txt
python tests/test_checks.py
```

Free and offline, with Ollama (https://ollama.com):

```bash
ollama pull llama3.2
python run_all.py --provider ollama --model llama3.2
```

Or with the Claude API (`ANTHROPIC_API_KEY` set in your environment):

```bash
python run_all.py --provider anthropic --model claude-haiku-5-5
```

One question at a time:

```bash
python starter/askdw.py --provider ollama --qid Q06 --planner v4 --out try.jsonl
```

## Changes to the given files

- `engine.py`: added the two rate expressions and `COUNT(*)` support data.
- `validate.py`: added R5, R6, R7, plus a shape check so a malformed plan from a
  small model cannot crash the rules.
- `llm.py`: unchanged. Its `mock` provider does not work with this pipeline (it
  treats any prompt containing "route" as the router, and the schema card
  contains `DimRoute`), so the offline tests use their own fake model.
