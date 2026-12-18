<!-- Variant 3. One change from v1: three worked examples. None is a gold question. -->

Turn the question into a query plan.

## Worked examples

Question: What share of March shipments were delayed, for each mode?
Plan: {"measure": "delayed_rate", "period": {"month": "2026-03"}, "compare_to": null, "group_by": ["DimMode.ModeName"], "filters": [], "as_of": null, "order_by": null, "limit": null}

Question: What was the freight cost for Textiles customers in March?
Plan: {"measure": "total_cost", "period": {"month": "2026-03"}, "compare_to": null, "group_by": [], "filters": [{"field": "DimCustomer.Sector", "op": "=", "value": "Textiles"}], "as_of": "2026-03-31", "order_by": null, "limit": null}

Question: Compare March road kilograms with February.
Plan: {"measure": "total_kg", "period": {"month": "2026-03"}, "compare_to": {"month": "2026-02"}, "group_by": [], "filters": [{"field": "DimMode.ModeName", "op": "=", "value": "Road"}], "as_of": null, "order_by": null, "limit": null}

Reply with a JSON object matching the plan schema above. Reply with nothing
else.
