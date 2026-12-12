use field_core::{StructuredMesh, UniformMesh, UniformMeshConfig};

const EDGES: [[f64; 5]; 3] = [
    [0.0, 0.5, 1.5, 4.5, 8.0],
    [-3.0, -1.0, 5.0, 7.0, 8.0],
    [1.0, 1.75, 4.25, 5.75, 9.0],
];

fn corners() -> impl Iterator<Item = [usize; 3]> {
    (0..8).map(|n| [n & 1, (n >> 1) & 1, n >> 2])
}

fn partition(pos: [usize; 3]) -> UniformMesh {
    let cfg = UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        bounds_lo: EDGES.map(|e| e[0]),
        bounds_hi: EDGES.map(|e| e[4]),
        x_edges: Some(EDGES[0].to_vec()),
        y_edges: Some(EDGES[1].to_vec()),
        z_edges: Some(EDGES[2].to_vec()),
    };
    UniformMesh::from_config_decomposed(&cfg, [2; 3], pos.map(|p| p as i32))
}

fn polynomial([x, y, z]: [f64; 3]) -> f64 {
    1.0 + 2.0 * x - y + 3.0 * z + x * y - 2.0 * x * z + 4.0 * y * z + 5.0 * x * y * z
}

#[test]
fn shared_corner_brackets_and_reconstructs_on_every_partition() {
    let low = EDGES.map(|e| (e[1] + e[2]) / 2.0);
    let high = EDGES.map(|e| (e[2] + e[3]) / 2.0);
    for pos in corners() {
        let mesh = partition(pos);
        for point in [[1.25, 5.5, 3.75], [2.75, 3.0, 4.625]] {
            let (raw, t) = mesh.locate(point).expect("inside shared center box");
            // Global cell 1, shifted by the partition offset and one ghost layer.
            assert_eq!(raw, pos.map(|p| 1 + 1 - 2 * p), "partition {pos:?}");
            let expected = [0, 1, 2].map(|a| (point[a] - low[a]) / (high[a] - low[a]));
            assert_eq!(t, expected, "partition {pos:?}, point {point:?}");

            let mut value = 0.0;
            for corner in corners() {
                let sample = [0, 1, 2].map(|a| [low[a], high[a]][corner[a]]);
                let weight: f64 = [0, 1, 2]
                    .map(|a| [1.0 - t[a], t[a]][corner[a]])
                    .into_iter()
                    .product();
                value += weight * polynomial(sample);
            }
            assert_eq!(
                value,
                polynomial(point),
                "partition {pos:?}, point {point:?}"
            );
        }
    }
}

#[test]
fn rejects_points_past_each_internal_ghost_center_inside_the_global_domain() {
    for pos in corners() {
        let mesh = partition(pos);
        for axis in 0..3 {
            let mut point = [1.25, 5.5, 3.75];
            let e = EDGES[axis];
            let outer_edge = if pos[axis] == 0 { e[3] } else { e[1] };
            let ghost_center = (e[2] + outer_edge) / 2.0;
            point[axis] = (ghost_center + outer_edge) / 2.0;
            assert_eq!(
                mesh.locate(point),
                None,
                "partition {pos:?}, axis {axis}, point {point:?}"
            );
        }
    }
}
