<!-- Variant 2. One change from v1: the model is told how to USE the card. -->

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

Reply with a JSON object matching the plan schema above. Reply with nothing
else.
