use field_p4est::transfer_recursive;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / 8.0
}

fn octants() -> Vec<([f64; 3], [f64; 3])> {
    (0..8)
        .map(|i| {
            let center = [1, 2, 4].map(|bit| if i & bit == 0 { 0.25 } else { 0.75 });
            (center, [0.5; 3])
        })
        .collect()
}

#[test]
fn missing_leaf() {
    let point = [0.25, 0.5, 0.75];
    let result = transfer_recursive(&[], &[], point, [0.5; 3], &mean).unwrap_err();
    assert!(result.contains(&format!("{point:?}")), "got {result:?}");
}

#[test]
fn missing_octant() {
    let geom = octants();
    let result = transfer_recursive(&geom[..7], &[1.0; 7], [0.5; 3], [1.0; 3], &mean).unwrap_err();
    assert!(result.contains("[0.75, 0.75, 0.75]"), "got {result:?}");
}

#[test]
fn transfer_bits() {
    let geom = octants();
    let values = [-0.0, 1e16, 1.0, -1e16, 0.1, 0.2, 0.3, 0.4];
    for size in [0.25, 0.5] {
        let copy = transfer_recursive(&geom, &values, [0.25; 3], [size; 3], &mean).unwrap();
        assert_eq!(copy.to_bits(), (-0.0f64).to_bits());
    }
    let coarse = transfer_recursive(&geom, &values, [0.5; 3], [1.0; 3], &mean).unwrap();
    assert_eq!(coarse.to_bits(), mean(&values).to_bits());
}
