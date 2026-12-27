use field_core::{face_divergence_pair, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

#[test]
fn catenary_tension_balances_arc_weight() {
    let edges = [-2.0, -1.5, -0.25, 0.5, 2.0];
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [edges[0], 0.0, 0.0],
        bounds_hi: [edges[4], 1.0, 1.0],
        x_edges: Some(edges.to_vec()),
        ..Default::default()
    });
    let (a, b, w) = (2.0, 0.25, 3.0);
    let (horizontal, vertical) = face_divergence_pair(&mesh, |face| {
        let normal = face.area_normal[0];
        if normal == 0.0 {
            return (0.0, 0.0);
        }
        let u = (face.centroid[0] - b) / a;
        let y = a * u.cosh();
        let slope = u.sinh();
        let tension = w * y;
        let norm = slope.hypot(1.0);
        (normal * tension / norm, normal * tension * slope / norm)
    });

    let arc_weight =
        |left: f64, right: f64| w * a * (((right - b) / a).sinh() - ((left - b) / a).sinh());
    let mut total = 0.0;
    for (i, interval) in edges.windows(2).enumerate() {
        let c = mesh.idx(i, 0, 0);
        assert!(mesh.is_local_cell(c));
        let force = vertical[c] * mesh.cell_volume(c);
        let expected = arc_weight(interval[0], interval[1]);
        assert!(
            horizontal[c].abs() < 1e-11,
            "cell {i}: horizontal divergence {}",
            horizontal[c]
        );
        assert!(
            (force - expected).abs() < 1e-11,
            "cell {i}: {force} vs {expected}"
        );
        total += force;
    }
    let expected = arc_weight(edges[0], edges[4]);
    assert!(
        (total - expected).abs() < 1e-11,
        "total: {total} vs {expected}"
    );
}

#[test]
fn spring_work_is_negative_energy_derivative() {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 3,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, 1.0, 1.0],
        ..Default::default()
    });
    let points: [[f64; 2]; 5] = [
        [0.0, 0.0],
        [1.0, -1.0],
        [2.0, -1.5],
        [3.0, -0.75],
        [4.0, 0.0],
    ];
    let k = [2.0, 3.0, 5.0, 7.0];
    let rest = 0.75;
    let (fx, fy) = face_divergence_pair(&mesh, |face| {
        let normal = face.area_normal[0];
        if normal == 0.0 {
            return (0.0, 0.0);
        }
        let i = face.centroid[0] as usize;
        let dx = points[i + 1][0] - points[i][0];
        let dy = points[i + 1][1] - points[i][1];
        let length = dx.hypot(dy);
        let tension = k[i] * (length - rest);
        (
            normal * tension * dx / length,
            normal * tension * dy / length,
        )
    });

    let energy = |direction: &[f64; 6], step: f64| {
        let mut displaced = points;
        for (joint, delta) in displaced[1..4].iter_mut().zip(direction.as_chunks::<2>().0) {
            joint[0] += step * delta[0];
            joint[1] += step * delta[1];
        }
        displaced
            .windows(2)
            .zip(k)
            .map(|(bond, stiffness)| {
                let length = (bond[1][0] - bond[0][0]).hypot(bond[1][1] - bond[0][1]);
                0.5 * stiffness * (length - rest).powi(2)
            })
            .sum::<f64>()
    };

    let mut directions = [[0.0; 6]; 7];
    for (i, d) in directions[..6].iter_mut().enumerate() {
        d[i] = 1.0;
    }
    directions[6] = [0.5, -0.25, -0.5, 0.75, 0.25, -0.5];
    let h = 1e-5;
    for d in directions {
        let mut work = 0.0;
        for (i, delta) in d.as_chunks::<2>().0.iter().enumerate() {
            let c = mesh.idx(i, 0, 0);
            assert!(mesh.is_local_cell(c));
            work += fx[c] * delta[0] + fy[c] * delta[1];
        }
        let derivative = (energy(&d, h) - energy(&d, -h)) / (2.0 * h);
        assert!(
            (work + derivative).abs() < 1e-8,
            "direction {d:?}: work {work}, derivative {derivative}"
        );
    }
}
