# Changelog

## 0.2.0

- Fractions, NaN and very large values are refused instead of being truncated.
- Totals and `value_at` read whole numbers instead of adding or returning single digits.
- `add_cord` refuses duplicate, reserved and unknown-parent ids.
- `conservation_check` takes expected totals and uses the tolerance; "not known" is `None`.
- Very large knot positions are an error instead of an unbounded allocation.
- Encoding, decoding and total functions now return `Result`.
- README rewritten to describe the types that exist.
