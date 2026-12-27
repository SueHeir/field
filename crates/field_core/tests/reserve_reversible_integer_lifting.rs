use field_core::{face_divergence, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn sign(p: usize) -> f64 {
    if p.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

fn adjacent_sums(s: &[i32]) -> Vec<i32> {
    let m = s.len();
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: m,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [m as f64, 1.0, 1.0],
        ..Default::default()
    });
    let divergence = face_divergence(&mesh, |face| {
        let normal = face.area_normal[0];
        if normal == 0.0 {
            return 0.0;
        }
        let p = face.centroid[0] as usize;
        sign(p) * f64::from(s[p % m]) * normal
    });
    (0..m)
        .map(|i| {
            let cell = mesh.idx(i, 0, 0);
            assert!(mesh.is_local_cell(cell));
            let sum = sign(i + 1) * divergence[cell];
            assert_eq!(sum, f64::from(s[i]) + f64::from(s[(i + 1) % m]));
            sum as i32
        })
        .collect()
}

fn updates(detail: &[i32]) -> Vec<i32> {
    let mut preceding = detail.to_vec();
    preceding.rotate_right(1);
    adjacent_sums(&preceding)
        .into_iter()
        .map(|sum| (sum + 2).div_euclid(4))
        .collect()
}

#[test]
fn recursive_analysis_matches_all_bands() {
    let mut low = vec![-7, 3, 0, -4, 9, -2, 4, -9];
    for expected in [&[7, -8, -8, -7][..], &[1, 1], &[12]] {
        let even: Vec<_> = low.iter().step_by(2).copied().collect();
        let detail: Vec<_> = low
            .iter()
            .skip(1)
            .step_by(2)
            .zip(adjacent_sums(&even))
            .map(|(&odd, sum)| odd - sum.div_euclid(2))
            .collect();
        assert_eq!(detail, expected);
        low = even
            .into_iter()
            .zip(updates(&detail))
            .map(|(e, update)| e + update)
            .collect();
    }
    assert_eq!(low, [0]);
}

fn synthesize(packed: [i32; 4]) -> [i32; 4] {
    let (low, detail) = packed.split_at(2);
    let even: Vec<_> = low
        .iter()
        .zip(updates(detail))
        .map(|(&a, update)| a - update)
        .collect();
    let sums = adjacent_sums(&even);
    let mut samples = [0; 4];
    for i in 0..2 {
        samples[2 * i] = even[i];
        samples[2 * i + 1] = detail[i] + sums[i].div_euclid(2);
    }
    samples
}

#[test]
fn separable_synthesis_recovers_original_rows() {
    let mut rows = [
        [2, 4, -5, -3],
        [3, 0, 4, -3],
        [4, -8, 9, 16],
        [-5, 4, 7, -7],
    ];
    for x in 0..4 {
        let column = synthesize(rows.map(|row| row[x]));
        for (row, value) in rows.iter_mut().zip(column) {
            row[x] = value;
        }
    }
    assert_eq!(
        rows.map(synthesize),
        [[5, -3, 8, 1], [2, 0, -9, 7], [4, 3, 2, -2], [-1, 6, 9, -8]]
    );
}
