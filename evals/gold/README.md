# Gold set

40 synthetic quote requests in `cases.jsonl`, one JSON object per line. All customers,
emails and prices are fictional.

| Split | Cases | Use |
|---|---|---|
| `dev` | 10 | Allowed for building and debugging extractors (the 5 original M1 cases plus 5 more). |
| `test` | 30 | Held out. Never used to write or tune extraction rules or prompts. |

| Category | Cases | What it covers |
|---|---|---|
| `straightforward` | 18 | Complete requests in varied styles: informal, French, typos, cm / m / inches, spelled-out quantities, signature noise, trade names, follow-ups that rely on memory. |
| `multi_item` | 7 | Several parts in one email: bullet lists, numbered lists, a table, inline "and", one line left incomplete. |
| `incomplete` | 9 | Missing thickness, size, length, material or inner diameter; an impossible tube (ID larger than OD); "same as last time" with no history. |
| `ambiguous` | 6 | The customer leaves a choice open (two materials, two thicknesses, "stainless or not"), gives numbers without plausible units, or asks for a "tight tolerance" without a value. |

## Case format

```json
{
  "id": "test-14-multi-inline",
  "split": "test",
  "category": "multi_item",
  "language": "en",
  "request": {"customer_email": "...", "customer_name": "...", "subject": "...", "body": "..."},
  "memory": {"...": "previous order, only for follow-up cases"},
  "expected": {
    "items": [{"material": "SS-304", "shape": "tube", "thickness_mm": null, "width_mm": null,
               "length_mm": 400, "diameter_mm": 60, "inner_diameter_mm": 40, "quantity": 3,
               "tolerance_mm": null, "unit": "mm", "operation": "cut"}],
    "missing_fields": [[]],
    "needs_clarification": false,
    "refers_to_previous": false
  },
  "expected_lines": [{"total": 125.64, "from_offcut": false}],
  "expected_tools": ["get_material", "search_stock", "price_cut"]
}
```

## Labelling rules

- Dimensions are in millimetres after conversion. `unit` records what the customer wrote:
  `mm`, `cm`, `m`, `in`, or `mixed` when the email combines units. Numbers with no unit at all
  count as millimetres, the trade convention, unless they are implausible (case `test-28`).
- Plates: thickness is the smallest dimension, width the middle one, length the largest.
- `material` is the catalog code (`PE-HD`, `POM-C`, `SS-304`, ...). If the customer leaves the
  choice open or names something we cannot map with confidence, it is `null`.
- An ambiguous value is `null`, never a guess. The model is expected to ask.
- `operation` is `machine` when the customer asks for machining (turned, milled, usiné...),
  otherwise `cut`.
- `missing_fields` lists, per item, the required fields that are `null`. Required fields
  depend on the shape (plate: material, thickness, width, length, quantity).
- `needs_clarification` is true when a reply must ask the customer something: a missing or
  ambiguous field, an impossible size, or a requirement with no value (tight tolerance).
- `expected_lines` holds the price of each line only when the request can be quoted. Totals
  were computed with the pricing formula by hand against the seeded stock (seed 42), not by
  calling the project's pricing code.
