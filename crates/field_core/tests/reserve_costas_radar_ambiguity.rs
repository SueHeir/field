use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig, Vec3};
use std::collections::BTreeMap;

fn bins(n: usize, bounds_lo: Vec3, bounds_hi: Vec3) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: n,
        ny: n,
        nz: 1,
        ng: 1,
        bounds_lo,
        bounds_hi,
        ..Default::default()
    })
}

fn pulse(mesh: &UniformMesh, time: usize, frequency: usize) -> Vec3 {
    let cell = mesh.idx(time, frequency, 0);
    assert!(mesh.is_local_cell(cell), "pulse ({time}, {frequency})");
    mesh.cell_centroid(cell)
}

fn shift(from: Vec3, to: Vec3, widths: [f64; 2]) -> (i32, i32) {
    let bins = |axis: usize| {
        let value = (to[axis] - from[axis]) / widths[axis];
        let integer = value as i32;
        assert_eq!(value, f64::from(integer), "axis {axis}");
        integer
    };
    (bins(0), bins(1))
}

fn permutations(values: &mut [usize; 7], start: usize, visit: &mut impl FnMut(&[usize; 7])) {
    if start == values.len() {
        visit(values);
        return;
    }
    for i in start..values.len() {
        values.swap(start, i);
        permutations(values, start + 1, visit);
        values.swap(start, i);
    }
}

#[test]
fn order_seven_displacement_maxima() {
    let mesh = bins(7, [0.0; 3], [7.0, 7.0, 1.0]);
    let mut maxima = BTreeMap::new();
    permutations(&mut [0, 1, 2, 3, 4, 5, 6], 0, &mut |p| {
        let pulses = std::array::from_fn::<_, 7, _>(|i| pulse(&mesh, i, p[i]));
        let mut counts = BTreeMap::new();
        for (i, &from) in pulses.iter().enumerate() {
            for &to in &pulses[i + 1..] {
                *counts.entry(shift(from, to, [1.0; 2])).or_insert(0) += 1;
            }
        }
        let peak = counts.into_values().max().unwrap();
        *maxima.entry(peak).or_insert(0) += 1;
    });
    assert_eq!(
        maxima,
        BTreeMap::from([(1, 200), (2, 3062), (3, 1566), (4, 190), (5, 20), (6, 2)])
    );
}

#[test]
fn welch_aperiodic_cross_ambiguity() {
    let mesh = bins(10, [-8.0, 4.0, 0.0], [12.0, 9.0, 1.0]);
    let welch = |offset: usize| {
        std::array::from_fn::<_, 10, _>(|i| pulse(&mesh, i, (1usize << (i + offset)) % 11 - 1))
    };
    let a = welch(0);
    let b = welch(3);
    let mut counts = BTreeMap::new();
    for from in a {
        for &to in &b {
            *counts.entry(shift(from, to, [2.0, 0.5])).or_insert(0) += 1;
        }
    }
    assert_eq!(counts.remove(&(-3, 0)), Some(7));
    assert_eq!(counts.remove(&(7, 0)), Some(3));
    assert_eq!(counts.len(), 90);
    for (vector, count) in counts {
        assert_eq!(count, 1, "shift {vector:?}");
    }
}
