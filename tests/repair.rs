use lau_quipu::*;
use std::collections::HashMap;

fn root() -> CordId {
    CordId::new("primary")
}

fn cord(name: &str, values: &[f64]) -> Cord {
    let mut c = Cord::new(CordId::new(name), "white", CordType::Secondary);
    c.encode(values).unwrap();
    c
}

#[test]
fn fractions_are_refused_not_dropped() {
    let mut c = Cord::new(CordId::new("a"), "white", CordType::Secondary);
    assert_eq!(c.encode(&[1.7]), Err(QuipuError::NotAnInteger(1.7)));
    assert!(Knot::encode_value(f64::NAN).is_err());
    assert!(Knot::encode_value(1e300).is_err());
}

#[test]
fn totals_are_sums_of_numbers_not_digits() {
    let mut seed = 7u64;
    for _ in 0..200 {
        let values: Vec<f64> = (0..5)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 33) % 20001) as f64 - 10000.0
            })
            .collect();
        let c = cord("a", &values);
        assert_eq!(c.decode().unwrap(), values);
        assert_eq!(c.total_value().unwrap(), values.iter().sum::<f64>());
        assert_eq!(c.value_at(2).unwrap(), Some(values[2]));
    }
}

#[test]
fn duplicate_reserved_and_orphan_cords_are_refused() {
    let mut q = Quipu::new(HashMap::new(), 0);
    q.add_cord(&root(), cord("a", &[1.0])).unwrap();
    assert!(q.add_cord(&root(), cord("a", &[2.0])).is_err());
    assert!(q.add_cord(&root(), cord("primary", &[2.0])).is_err());
    assert!(q
        .add_cord(&CordId::new("nobody"), cord("b", &[2.0]))
        .is_err());
    assert_eq!(q.total_value().unwrap(), 1.0);
}

#[test]
fn decoded_tensor_encodes_back() {
    let mut q = Quipu::new(HashMap::new(), 0);
    let mut data = HashMap::from([("primary".to_string(), vec![4.0])]);
    data.insert("a".to_string(), vec![-12.0]);
    q.encode_tensor(&data).unwrap();
    assert_eq!(q.decode_tensor().unwrap(), data);
    assert_eq!(q.total_value().unwrap(), -8.0);
}

#[test]
fn registry_check_uses_expected_and_tolerance() {
    let mut reg = QuipuRegistry::new();
    let mut q = Quipu::new(HashMap::new(), 0);
    q.add_cord(&root(), cord("a", &[25.0, -3.0])).unwrap();
    reg.register("x", q);
    let expected = HashMap::from([("x".to_string(), 23.0)]);
    assert_eq!(reg.conservation_check(&expected, 0.5), [("x", Some(false))]);
    assert_eq!(reg.conservation_check(&expected, 1.0), [("x", Some(true))]);
    assert_eq!(reg.conservation_check(&HashMap::new(), 1.0), [("x", None)]);
}

#[test]
fn hostile_positions_and_values_are_errors() {
    let mut c = Cord::new(CordId::new("a"), "white", CordType::Secondary);
    c.add_knot(Knot::new(KnotType::Single, u32::MAX));
    assert_eq!(c.decode(), Err(QuipuError::TooLarge));
    let mut c = Cord::new(CordId::new("a"), "white", CordType::Secondary);
    c.add_knot(Knot::new(KnotType::LongKnot(f64::NAN), 0));
    assert!(c.decode().is_err());
    assert!(serde_json::to_string(&c).is_err());
}
