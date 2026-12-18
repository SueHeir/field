use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, AdaptiveMesh, FvMesh};

type Matrix = [[i64; 8]; 8];

fn flux_matrix() -> Matrix {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    });
    assert_eq!(mesh.n_local_cells(), 9);
    let mut fine = [None; 8];
    let mut coarse = None;
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let [x, y, z] = mesh.cell_centroid(c);
        if mesh.cell_level(c) == 0 {
            assert!(x < 1.0 && coarse.replace(c).is_none());
        } else {
            assert_eq!(mesh.cell_level(c), 1);
            assert!(x > 1.0);
            let bit = 4 * usize::from(x > 1.5) + 2 * usize::from(y > 0.5) + usize::from(z > 0.5);
            assert!(fine[bit].replace(c).is_none());
        }
    }
    let fine = fine.map(|c| c.expect("missing fine leaf"));
    let coarse = coarse.expect("missing ground");
    let mut m = [[0; 8]; 8];
    for (j, &source) in fine.iter().enumerate() {
        let mut u = vec![0.0; mesh.n_cells_total()];
        u[source] = 1.0;
        mesh.for_each_face(&mut |f| {
            assert!(mesh.is_local_cell(f.owner));
            if !mesh.is_local_cell(f.other) {
                u[f.other] = u[f.owner];
            }
        });
        assert_eq!(u[coarse], 0.0);
        let lu = two_point_laplacian(&mesh, &u);
        for (i, &c) in fine.iter().enumerate() {
            let flux = -6.0 * mesh.cell_volume(c) * lu[c];
            assert!(
                flux.is_finite() && (flux - flux.round()).abs() <= 1e-12,
                "M[{i},{j}] = {flux}"
            );
            m[i][j] = flux.round() as i64;
        }
    }
    m
}

fn rank_mod(mut m: Matrix, p: i64) -> usize {
    let mut rank = 0;
    for col in 0..8 {
        let Some(i) = (rank..8).find(|&i| m[i][col] % p != 0) else {
            continue;
        };
        m.swap(rank, i);
        let pivot = m[rank];
        for row in &mut m[rank + 1..] {
            let factor = row[col];
            for (entry, a) in row.iter_mut().zip(pivot) {
                *entry = (pivot[col] * *entry - factor * a).rem_euclid(p);
            }
        }
        rank += 1;
    }
    rank
}

#[test]
fn grounded_cube_modular_ranks() {
    let m = flux_matrix();
    // 6A/d gives 3 on cube edges and 2 on the four edges to ground.
    // Mod 2, M = I + X + Y + Z for commuting bit flips, so M² = 0
    // and the cross-layer identity gives rank exactly four.
    // For odd p, transverse Walsh modes k = 0,1,1,2 give blocks
    // [[5+6k,-3],[-3,3+6k]] with determinants 6,90,90,246.
    // Each singular block has rank one (even mod 3, its first diagonal survives).
    assert_eq!([2, 3, 5, 7, 41].map(|p| rank_mod(m, p)), [4, 4, 6, 8, 7]);
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[test]
fn near_and_far_unit_source_orders() {
    let m = flux_matrix();
    assert_eq!(rank_mod(m, 7), 8);
    // Full rank mod 7 implies uniqueness over Q. If Mv = n e and Mw = t e,
    // then n w = t v. For integral w and primitive v this forces n | t.
    for (source, order, v) in [
        (0, 1230, [234, 135, 135, 111, 178, 150, 150, 137]),
        (4, 3690, [534, 450, 450, 411, 1058, 705, 705, 607]),
    ] {
        assert_eq!(v.into_iter().fold(0, gcd), 1);
        let product = m.map(|row| row.into_iter().zip(v).map(|(a, b)| a * b).sum::<i64>());
        let mut expected = [0; 8];
        expected[source] = order;
        assert_eq!(product, expected);
    }
}
