use field_amr::{ForestMesh, ForestSpec};
use field_core::{face_divergence, Face, FvMesh};

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn sweep(
    direction: f64,
    incident: f64,
    material: impl Fn(f64, f64) -> (f64, f64),
    expected_heating: [f64; 3],
) -> Vec<([f64; 3], f64)> {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 2)],
    });
    let mut cells: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    assert_eq!(cells.len(), 66);
    cells.sort_by(|&a, &b| {
        (direction * mesh.cell_centroid(a)[0]).total_cmp(&(direction * mesh.cell_centroid(b)[0]))
    });

    let endpoints = |face: &Face| {
        if direction * face.area_normal[0] > 0.0 {
            (face.owner, face.other)
        } else {
            (face.other, face.owner)
        }
    };
    let mut incoming = vec![Vec::new(); mesh.n_cells_total()];
    mesh.for_each_face(&mut |face| {
        let area = face.area_normal[0].abs();
        if area > 0.0 {
            let (up, down) = endpoints(face);
            incoming[down].push((up, area));
        }
    });

    let mut out = vec![f64::NAN; mesh.n_cells_total()];
    let intensity = |up: usize, values: &[f64]| {
        if mesh.is_local_cell(up) {
            values[up]
        } else {
            incident
        }
    };
    for c in cells {
        let [x, y, _] = mesh.cell_centroid(c);
        let [dx, dy, dz] = mesh.cell_size_at(c);
        let (source, k) = material(x, y);
        let mut power = 0.0;
        let mut area = 0.0;
        for &(up, a) in &incoming[c] {
            power += a * intensity(up, &out);
            area += a;
        }
        close(area, dy * dz);
        let input = power / area;
        out[c] = source + (input - source) * 2.0_f64.powf(-k * dx);
        assert!(out[c].is_finite());
    }

    let mut samples = Vec::new();
    let mut heating = face_divergence(&mesh, |face| {
        let signed_area = direction * face.area_normal[0];
        if signed_area == 0.0 {
            return 0.0;
        }
        let (up, _) = endpoints(face);
        let value = intensity(up, &out);
        samples.push((face.centroid, value));
        signed_area * value
    });
    for value in &mut heating {
        *value = -*value;
        assert!(value.is_finite());
    }
    let mut base = vec![0.0; mesh.n_base_cells_total()];
    mesh.restrict_to_base(&heating, &mut base);
    let [_, ny, nz] = mesh.base_dims();
    for (i, expected) in expected_heating.into_iter().enumerate() {
        close(base[((i + 1) * ny + 1) * nz + 1], expected);
    }
    samples
}

#[test]
fn forward_parallel_channels_mix_at_the_coarse_leaf() {
    // Equal-area channels average transmissions (1/2 + 1/8)/2, not
    // transmission at the mean opacity, 2^(-2). Thus 8 reaches 5/2 before the last slab.
    let samples = sweep(
        1.0,
        16.0,
        |x, y| {
            let k = if x < 1.0 {
                1.0
            } else if x >= 2.0 {
                2.0
            } else if y < 0.5 {
                1.0
            } else {
                3.0
            };
            (0.0, k)
        },
        [8.0, 11.0 / 2.0, 15.0 / 8.0],
    );
    let mut counts = [0; 2];
    let mut outlets = 0;
    for ([x, y, _], value) in samples {
        if x == 2.0 {
            let channel = usize::from(y >= 0.5);
            close(value, [4.0, 1.0][channel]);
            counts[channel] += 1;
        } else if x == 3.0 {
            close(value, 5.0 / 8.0);
            outlets += 1;
        }
    }
    assert_eq!(counts, [8, 8]);
    assert_eq!(outlets, 1);
}

#[test]
fn reverse_emitting_slabs_give_signed_heating() {
    let samples = sweep(
        -1.0,
        0.0,
        |x, _| {
            if x < 1.0 {
                (2.0, 1.0)
            } else if x < 1.5 {
                (6.0, 2.0)
            } else if x < 2.0 {
                (0.0, 4.0)
            } else {
                (4.0, 1.0)
            }
        },
        [5.0 / 8.0, -5.0 / 4.0, -2.0],
    );

    // Whole-slab maps from right to left: I/2 + 2, I/4, I/2 + 3, I/2 + 1.
    for (plane, expected, count) in [
        (2.0, 2.0, 16),
        (1.5, 0.5, 16),
        (1.0, 13.0 / 4.0, 16),
        (0.0, 21.0 / 8.0, 1),
    ] {
        let mut seen = 0;
        for &([x, _, _], value) in &samples {
            if x == plane {
                close(value, expected);
                seen += 1;
            }
        }
        assert_eq!(seen, count, "x={plane}");
    }
}
