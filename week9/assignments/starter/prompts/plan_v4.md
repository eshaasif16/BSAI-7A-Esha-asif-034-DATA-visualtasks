<!-- Variant 4: v2 + v3 + validator rule R5 written as an instruction. -->

Turn the question into a query plan.

The schema card above is the complete list of what exists. Use it like this:

- `measure` is one of the measure names on the card, spelled exactly. Never
  write an expression or an aggregate of your own.
- Every field is `Dimension.Attribute`, copied from the card.
- If the question needs something the card does not have, do NOT swap in a
  column that sounds similar. Write the field the question actually asks for
  (for example `DimCustomer.Tier`), so that it is rejected and reported as
  missing. A wrong column gives a confident answer to a different question.
- The fact table is one row per shipment with one date. There are no
  durations, legs, daily snapshots or distances, so never build a plan that
  pretends there are.
- `group_by` only what the question asks to split by. Filter only on what the
  question names.

One more rule. `DimCustomer` keeps history. Whenever the plan reads any
`DimCustomer` attribute, in `group_by` or in `filters`, set `as_of` to the last
day of the period asked about. Never leave it null.

## Worked examples

Question: What share of March shipments were delayed, for each mode?
Plan: {"measure": "delayed_rate", "period": {"month": "2026-03"}, "compare_to": null, "group_by": ["DimMode.ModeName"], "filters": [], "as_of": null, "order_by": null, "limit": null}

Question: What was the freight cost for Textiles customers in March?
Plan: {"measure": "total_cost", "period": {"month": "2026-03"}, "compare_to": null, "group_by": [], "filters": [{"field": "DimCustomer.Sector", "op": "=", "value": "Textiles"}], "as_of": "2026-03-31", "order_by": null, "limit": null}

Question: Compare March road kilograms with February.
Plan: {"measure": "total_kg", "period": {"month": "2026-03"}, "compare_to": {"month": "2026-02"}, "group_by": [], "filters": [{"field": "DimMode.ModeName", "op": "=", "value": "Road"}], "as_of": null, "order_by": null, "limit": null}

Reply with a JSON object matching the plan schema above. Reply with nothing
else.
