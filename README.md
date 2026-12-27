# lau-quipu

A quipu-themed store of integers as base-10 digit knots on a tree of named cords; it is not a tensor library and does no tensor arithmetic.

## The concept in 60 seconds

A **quipu** is a system of knotted cords used by the Inca to record data. A main cord holds subsidiary cords, and knots record numbers.

This crate implements that as a data structure:

- **Cords** hold numbers, one per knot position
- **Knots** are base-10 digits; several knots at one position make a multi-digit number, with a marker knot for the minus sign
- **Hierarchy** records which cord hangs from which
- **Encoding** accepts integers up to 2^53 in magnitude; fractions, NaN and infinity are errors
- **Conservation checks** compare a quipu's total with the total you expect

## Quick start

```rust
use lau_quipu::{Cord, CordId, CordType, Quipu, QuipuError};
use std::collections::HashMap;

fn main() -> Result<(), QuipuError> {
    let mut quipu = Quipu::new(HashMap::new(), 0);

    let mut population = Cord::new(CordId::new("population"), "white", CordType::Secondary);
    population.encode(&[100.0, 30.0, 5.0])?;
    quipu.add_cord(&CordId::new("primary"), population)?;

    assert_eq!(quipu.total_value()?, 135.0);
    assert!(quipu.is_conserved(135.0, 0.0)?);
    assert_eq!(quipu.decode_tensor()?["population"], vec![100.0, 30.0, 5.0]);
    Ok(())
}
```

## Key types

| Type | What it is |
|------|-----------|
| `Quipu` | A primary cord and the cords hanging from it |
| `Cord` | A sequence of knots with a colour, parent and children |
| `Knot` | A knot type, position, value and optional label |
| `QuipuRegistry` | Named quipus with statistics and total checks |

The types implement `serde` `Serialize` and `Deserialize`.

## Contributing

[Open an issue](https://github.com/SuperInstance/lau-quipu/issues) or PR. Interesting directions:

- Color encoding as type metadata
- Fractional values
- Visualization of quipu structure
