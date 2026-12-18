# Week 9 - what this system can and cannot honestly say

## The four as-of answers (March, resolved at 2026-03-31)

| QID | Answer | With the date removed |
|---|---|---|
| Q05 kg by customer province | Balochistan 1,863,700; Islamabad ICT 340,650; Khyber Pakhtunkhwa 2,162,900; Punjab 7,566,850; Sindh 5,607,950 | Punjab 7,344,400, Sindh 5,892,350, KP 1,832,450, ICT 609,150 |
| Q06 Electronics sector | 412,400 kg on 28 rows | **no rows** |
| Q07 Keamari Cold Storage freight cost | PKR 4,469,500 on 33 rows | **no rows** |
| Q08 Punjab-based customers | 7,566,850 kg | 7,344,400 kg |

The total is 17,542,050 kg either way, which is why the mistake is hard to see:
883,350 kg is in a different province. The province table only shows a net
552,900 kg because one customer moved into Punjab while two moved out.

## The two empty ones

- **Q06.** Clifton Electronics (CU-123) was re-classified to Retail on
  2026-04-05, so no current customer is in Electronics.
- **Q07.** Keamari Cold Storage was renamed to Keamari Cold Chain (Pvt) Ltd on
  2026-04-15, so the old name matches no current version.

Neither means PakFreight shipped nothing. "No rows matched" is a statement
about the filter. "Zero" is a statement about the business.

## The three narrations

**N1 is supported.** 8.3820 against 8.3090 is +0.0730, which is 0.88%. The
measure definition and the 1,200 rows are not in the four-row table itself; they
come from the measure contract and the coverage block.

**N2 is not supported.** "Every mode contributing" is false. Only Rail rose
(8.7553 to 9.4187, +0.6634). Marine fell from 7.8354 to 7.5337 (-0.3017) and
Road fell from 7.8674 to 7.0659 (-0.8014). The overall rise is real, "every" is
not.

**N3 is not supported.** 7,344,400 kg is the current-version figure, and Punjab
is still the largest province. But "down 2.9%" is not a change over time: it is
7,344,400 against 7,566,850, the same March freight joined to two different
versions of the customers. February has no customers at all. "Customers shifted
freight to Sindh" is also wrong: three head offices moved in April (Lahore to
Karachi, Peshawar to Lahore, Gujranwala to Islamabad). No shipment moved.

The narrations file says all three were written from the mode table, but that
table has no provinces in it. Against that table N3 is easy to reject because
its numbers are simply absent. So I also ran it against the province figures,
which is the harder and fairer test: there every number is present and only
the cause is invented.

A second model is a filter, not a proof.

## What the critic did

<!-- CRITIC START -->
Model: ollama / llama3.2.

| narration | table given | critic said supported? | what it objected to |
|---|---|---|---|
| N1 | mode table | False | cost per kilogram was 8.3820 in March: not directly stated, but can be read from the table |
| N2 | mode table | False | Costs rose across the network in March: No data to support the claim, only the increase in cost_per_kg is provided |
| N3 | mode table | True | Punjab remains our largest province: no data to confirm largest province |
| N3 | province table | True | Punjab remains our largest province at 7,344,400 kg: not found in the data |

**Let through by the critic:** N3 (mode table), N3 (province table). It also rejected N1, which the table does support.
<!-- CRITIC END -->

## Limits of this system

- The three validator rules are my reading of the gold set; the teacher's
  reference rules are not published.
- The volume floor covers cost_per_kg and the rates. Totals have a floor of 1,
  so a by-lane total can still be listed.
- The router is a model call. If it wrongly calls an out-of-grain question
  "answerable", a valid-looking plan can get through.
- No lane is named in any refusal.
