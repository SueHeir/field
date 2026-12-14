use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, FvMesh};

const H: f64 = 0.5;
const PROJECTED_DISTANCE: f64 = (1.0 + H) / 2.0;

// Dividing the face area by the child volume gives 1/h. Each child
// meets three zero coarse neighbors; an internal sign flip jumps by -2u.
const OUTER_LOSS: f64 = 3.0 / (H * PROJECTED_DISTANCE);
const FLIP_LOSS: f64 = 2.0 / (H * H);

fn check_mode(
    mode: impl Fn(f64, f64) -> f64,
    child_factor: f64,
    coarse_response: impl Fn([f64; 3]) -> f64,
) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 3,
        ncz: 3,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0; 3],
        depth: vec![([1, 1, 1], 1)],
    });
    let owned: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    assert_eq!(owned.len(), 34);

    let mut u = vec![0.0; mesh.n_cells_total()];
    let mut children = 0;
    for &c in &owned {
        let center = mesh.cell_centroid(c);
        if center.iter().all(|&v| (v - 1.5).abs() == 0.25) {
            children += 1;
            u[c] = mode((center[0] - 1.5).signum(), (center[1] - 1.5).signum());
        }
    }
    assert_eq!(children, 8);

    let lu = two_point_laplacian(&mesh, &u);
    for c in owned {
        let center = mesh.cell_centroid(c);
        let expected = if u[c] == 0.0 {
            coarse_response(center)
        } else {
            child_factor * u[c]
        };
        let actual = lu[c];
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-12,
            "cell {c} at {center:?}: got {actual}, expected {expected}"
        );
    }
}

#[test]
fn xy_parity_is_a_compact_eigenmode() {
    // Every outer face averages over at least one alternating sign.
    check_mode(|sx, sy| sx * sy, -OUTER_LOSS - 2.0 * FLIP_LOSS, |_| 0.0);
}

#[test]
fn x_parity_leaks_only_to_the_two_x_neighbors() {
    // Only the x faces have nonzero means. Coarse area and volume are both one.
    check_mode(
        |sx, _| sx,
        -OUTER_LOSS - FLIP_LOSS,
        |center| match center {
            [0.5, 1.5, 1.5] => -1.0 / PROJECTED_DISTANCE,
            [2.5, 1.5, 1.5] => 1.0 / PROJECTED_DISTANCE,
            _ => 0.0,
        },
    );
}
