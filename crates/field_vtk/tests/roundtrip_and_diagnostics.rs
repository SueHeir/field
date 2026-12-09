use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use field_vtk::array::{base64_decode, base64_encode};
use field_vtk::prelude::*;
use field_vtk::{
    read_pvd_file, read_pvti_file, read_pvtp_file, read_vti_bytes, read_vti_file, read_vtp_bytes,
    read_vtp_file, vtk_index, DataValues, PvtiFile, PvtiPiece, PvtpFile, VtkError,
};

fn unique_test_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "field_vtk_test_{tag}_{}_{}",
        std::process::id(),
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

#[test]
fn base64_roundtrip_all_remainders() {
    for len in 0..32 {
        let input: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
        let enc = base64_encode(&input);
        let dec = base64_decode(&enc).expect("decode base64");
        assert_eq!(dec, input, "failed at len={len}");
    }
}

#[test]
fn vti_roundtrip_raw_and_base64_all_types() {
    for encoding in [BinaryEncoding::RawAppended, BinaryEncoding::Base64Inline] {
        let nx = 4;
        let ny = 3;
        let nz = 2;
        let n_cells = nx * ny * nz;
        let n_pts = (nx + 1) * (ny + 1) * (nz + 1);

        let mut grid = VtiGrid::new_cells(nx, ny, nz, [-1.5, 0.25, 2.0], [0.5, 0.25, 0.125])
            .expect("create VtiGrid");

        let pressure: Vec<f64> = (0..n_cells).map(|i| 101325.0 + 1.25 * i as f64).collect();
        let velocity: Vec<[f64; 3]> = (0..n_cells)
            .map(|i| [i as f64 * 0.1, -(i as f64) * 0.2, 3.5])
            .collect();
        let stress: Vec<[f64; 9]> = (0..n_cells)
            .map(|i| {
                let f = i as f64;
                [f, 0.1, 0.2, 0.1, f + 1.0, 0.3, 0.2, 0.3, f + 2.0]
            })
            .collect();
        let mat_id: Vec<i32> = (0..n_cells).map(|i| (i % 3) as i32 - 1).collect();
        let mask: Vec<u8> = (0..n_cells).map(|i| (i % 2) as u8).collect();
        let pt_temp: Vec<f32> = (0..n_pts).map(|i| 300.0 + 0.5 * i as f32).collect();

        grid.add_cell_scalar_f64("p & <q> \"ref\"", pressure)
            .unwrap();
        grid.add_cell_vector_f64("U", &velocity).unwrap();
        grid.add_cell_data(DataArray::tensor_f64("sigma", &stress))
            .unwrap();
        grid.add_cell_data(DataArray::scalar_i32("material_id", mat_id))
            .unwrap();
        grid.add_cell_data(DataArray::scalar_u8("fluid_mask", mask))
            .unwrap();
        grid.add_point_data(DataArray::scalar_f32("T_node", pt_temp))
            .unwrap();
        grid.add_time_value(0.125);

        let mut buf = Vec::new();
        grid.write_to(&mut buf, encoding).expect("write vti");
        if encoding == BinaryEncoding::Base64Inline {
            // Inline Base64 must be strictly valid UTF-8 XML.
            assert!(std::str::from_utf8(&buf).is_ok());
        }

        let parsed = read_vti_bytes(&buf).expect("parse vti");
        assert_eq!(parsed, grid, "round-trip mismatch for {encoding:?}");
    }
}

#[test]
fn vtp_particle_cloud_empty_and_lines_roundtrip() {
    for encoding in [BinaryEncoding::RawAppended, BinaryEncoding::Base64Inline] {
        // 1. Standard particle cloud (DEM / SPH / PD)
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.5, -0.25],
            [2.0, 1.5, 0.75],
            [3.0, -1.0, 2.25],
        ];
        let mut cloud = VtpCloud::new(positions);
        cloud
            .add_point_scalar_f64("radius", vec![0.01, 0.02, 0.015, 0.025])
            .unwrap();
        cloud
            .add_point_vector_f64(
                "velocity",
                &[
                    [1.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, -3.0],
                    [1.0, 2.0, 3.0],
                ],
            )
            .unwrap();
        cloud
            .add_point_data(DataArray::scalar_u64("atom_id", vec![10, 20, 30, 40]))
            .unwrap();
        cloud.add_time_value(1.5);

        let mut buf = Vec::new();
        cloud.write_to(&mut buf, encoding).unwrap();
        let parsed = read_vtp_bytes(&buf).unwrap();
        assert_eq!(parsed, cloud);

        // 2. Empty particle cloud (e.g. an MPI rank with 0 local particles)
        let mut empty = VtpCloud::new(Vec::new());
        empty.add_point_scalar_f64("damage", Vec::new()).unwrap();
        let mut buf_empty = Vec::new();
        empty.write_to(&mut buf_empty, encoding).unwrap();
        let parsed_empty = read_vtp_bytes(&buf_empty).unwrap();
        assert_eq!(parsed_empty, empty);

        // 3. Bond / force-chain line network
        let pts = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]];
        let lines = vec![(0, 1), (1, 2)];
        let mut bond_net = VtpCloud::with_lines(pts, lines).unwrap();
        bond_net
            .add_point_scalar_f64("displacement", vec![0.0, 0.01, 0.02])
            .unwrap();
        bond_net
            .add_cell_scalar_f64("bond_stretch", vec![0.01, 0.014])
            .unwrap();

        let mut buf_lines = Vec::new();
        bond_net.write_to(&mut buf_lines, encoding).unwrap();
        let parsed_lines = read_vtp_bytes(&buf_lines).unwrap();
        assert_eq!(parsed_lines, bond_net);
    }
}

#[test]
fn simulated_multirank_vti_and_vtp_collections_roundtrip() {
    let dir = unique_test_dir("sim_multirank");
    let num_ranks = 4usize;
    let nx_per_rank = 3usize;
    let ny = 4usize;
    let nz = 2usize;
    let whole = Extent3D::from_cells(nx_per_rank * num_ranks, ny, nz);
    let origin = [0.0, 0.0, 0.0];
    let spacing = [0.5, 0.5, 0.5];

    let extents: Vec<Extent3D> = (0..num_ranks)
        .map(|r| Extent3D::new(r * nx_per_rank, (r + 1) * nx_per_rank, 0, ny, 0, nz).unwrap())
        .collect();

    let mut writers: Vec<ParallelWriter> = (0..num_ranks)
        .map(|r| ParallelWriter::new(&dir, "flow", r, num_ranks).unwrap())
        .collect();

    for step in 0..3 {
        let time = step as f64 * 0.1;
        for r in 0..num_ranks {
            let ext = extents[r];
            let mut grid = VtiGrid::new_piece(whole, ext, origin, spacing).unwrap();
            let mut phi = Vec::with_capacity(ext.num_cells());
            for iz in ext.z0..ext.z1 {
                for iy in ext.y0..ext.y1 {
                    for ix in ext.x0..ext.x1 {
                        phi.push(time + ix as f64 + 10.0 * iy as f64 + 100.0 * iz as f64);
                    }
                }
            }
            grid.add_cell_scalar_f64("phi", phi).unwrap();
            writers[r]
                .write_vti_step(step, time, &grid, &extents, BinaryEncoding::RawAppended)
                .unwrap();
        }
    }

    // Verify .pvd -> .pvti -> all per-rank .vti pieces
    let pvd = read_pvd_file(dir.join("flow.pvd")).unwrap();
    assert_eq!(pvd.len(), 3);
    for (step, entry) in pvd.entries.iter().enumerate() {
        assert!((entry.timestep - step as f64 * 0.1).abs() < 1e-15);
        let pvti: PvtiFile = read_pvti_file(dir.join(&entry.file)).unwrap();
        assert_eq!(pvti.whole_extent, whole);
        assert_eq!(pvti.pieces.len(), num_ranks);
        assert_eq!(pvti.cell_data.len(), 1);
        assert_eq!(pvti.cell_data[0].name, "phi");

        for (r, piece) in pvti.pieces.iter().enumerate() {
            assert_eq!(piece.extent, extents[r]);
            let piece_grid = read_vti_file(dir.join(&piece.source)).unwrap();
            assert_eq!(piece_grid.whole_extent, whole);
            assert_eq!(piece_grid.piece_extent, extents[r]);
            let vals = piece_grid.cell_data[0].as_f64().unwrap();
            assert_eq!(vals.len(), extents[r].num_cells());
            // Check first cell of this rank
            let expected_first = entry.timestep + extents[r].x0 as f64;
            assert!((vals[0] - expected_first).abs() < 1e-14);
        }
    }

    // Also test multi-rank .vtp / .pvtp / .pvd
    let mut p_writers: Vec<ParallelWriter> = (0..num_ranks)
        .map(|r| ParallelWriter::new(&dir, "particles", r, num_ranks).unwrap())
        .collect();
    for (r, writer) in p_writers.iter_mut().enumerate() {
        let mut cloud = VtpCloud::new(vec![[r as f64, 0.0, 0.0], [r as f64 + 0.5, 1.0, 0.0]]);
        cloud
            .add_point_scalar_f64("rank", vec![r as f64, r as f64])
            .unwrap();
        writer
            .write_vtp_step(0, 0.0, &cloud, BinaryEncoding::Base64Inline)
            .unwrap();
    }
    let p_pvd = read_pvd_file(dir.join("particles.pvd")).unwrap();
    assert_eq!(p_pvd.len(), 1);
    let pvtp: PvtpFile = read_pvtp_file(dir.join(&p_pvd.entries[0].file)).unwrap();
    assert_eq!(pvtp.piece_sources.len(), num_ranks);
    let mut total_particles = 0;
    for src in &pvtp.piece_sources {
        let c = read_vtp_file(dir.join(src)).unwrap();
        total_particles += c.num_points();
    }
    assert_eq!(total_particles, num_ranks * 2);

    // Silence unused import warning for PvtiPiece
    let _ = PvtiPiece {
        extent: whole,
        source: String::new(),
    };
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn structured_probes_exact_on_trilinear_field_and_mpi_merge() {
    let nx = 8;
    let ny = 6;
    let nz = 4;
    let origin = [1.0, -2.0, 0.5];
    let spacing = [0.25, 0.5, 0.25];
    let view = StructuredGridView::new(nx, ny, nz, origin, spacing).unwrap();

    // Analytic trilinear function: exact under trilinear interpolation!
    let f = |x: f64, y: f64, z: f64| {
        1.0 + 2.0 * x - 3.0 * y + 4.0 * z + 0.5 * x * y - 0.25 * x * z + 0.75 * y * z
            - 0.1 * x * y * z
    };

    let mut values = vec![0.0; nx * ny * nz];
    let mut vecs = vec![[0.0; 3]; nx * ny * nz];
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let x = origin[0] + (ix as f64 + 0.5) * spacing[0];
                let y = origin[1] + (iy as f64 + 0.5) * spacing[1];
                let z = origin[2] + (iz as f64 + 0.5) * spacing[2];
                let idx = vtk_index(ix, iy, iz, nx, ny);
                values[idx] = f(x, y, z);
                vecs[idx] = [x, -2.0 * y, 3.0 * z];
            }
        }
    }

    // Interior test point strictly between cell centers
    let pt = [1.63, -0.71, 0.91];
    let sampled = view
        .sample_scalar(&values, pt, InterpolationMode::Trilinear)
        .expect("inside domain");
    assert!((sampled - f(pt[0], pt[1], pt[2])).abs() < 1e-12);

    let sampled_v = view
        .sample_vector(&vecs, pt, InterpolationMode::Trilinear)
        .expect("inside domain");
    assert!((sampled_v[0] - pt[0]).abs() < 1e-12);
    assert!((sampled_v[1] - (-2.0 * pt[1])).abs() < 1e-12);
    assert!((sampled_v[2] - (3.0 * pt[2])).abs() < 1e-12);

    // Point outside domain returns None
    assert!(view
        .sample_scalar(&values, [10.0, 0.0, 0.0], InterpolationMode::Trilinear)
        .is_none());

    // Line probe across two split MPI subdomains (left half x in [0..4], right half x in [4..8])
    let line = LineProbe::uniform([1.15, -0.5, 0.85], [2.85, -0.5, 0.85], 11).unwrap();
    let left_ext = Extent3D::new(0, 4, 0, ny, 0, nz).unwrap();
    let right_ext = Extent3D::new(4, 8, 0, ny, 0, nz).unwrap();
    let left_view = StructuredGridView::with_extent(origin, spacing, left_ext).unwrap();
    let right_view = StructuredGridView::with_extent(origin, spacing, right_ext).unwrap();

    let extract_sub = |ext: Extent3D| {
        let mut sub = Vec::with_capacity(ext.num_cells());
        for iz in ext.z0..ext.z1 {
            for iy in ext.y0..ext.y1 {
                for ix in ext.x0..ext.x1 {
                    sub.push(values[vtk_index(ix, iy, iz, nx, ny)]);
                }
            }
        }
        sub
    };
    let left_vals = extract_sub(left_ext);
    let right_vals = extract_sub(right_ext);

    let s_left = line
        .sample_structured_scalars(&left_view, &[("phi", &left_vals)], InterpolationMode::Trilinear)
        .unwrap();
    let s_right = line
        .sample_structured_scalars(
            &right_view,
            &[("phi", &right_vals)],
            InterpolationMode::Trilinear,
        )
        .unwrap();
    let merged = s_left.merge_mpi(&s_right).unwrap();

    for (i, &p) in merged.points.iter().enumerate() {
        let v = merged.fields[0].1[i].expect("every point covered by some rank");
        // Points strictly inside either half's interior cell-center hull are exact;
        // the seam half-cell has O(dx) boundary clamping, so check exactness away from seam
        if (p[0] - 2.0).abs() > 0.15 {
            assert!((v - f(p[0], p[1], p[2])).abs() < 1e-12);
        }
    }

    // Export line sample to CSV and VTP and verify VTP round-trip
    let mut csv = Vec::new();
    merged.write_csv(&mut csv).unwrap();
    let csv_str = String::from_utf8(csv).unwrap();
    assert!(csv_str.starts_with("s,x,y,z,phi\n"));

    let line_vtp = merged.to_vtp().unwrap();
    let mut vtp_bytes = Vec::new();
    line_vtp
        .write_to(&mut vtp_bytes, BinaryEncoding::RawAppended)
        .unwrap();
    let parsed_vtp = read_vtp_bytes(&vtp_bytes).unwrap();
    assert_eq!(parsed_vtp.lines.len(), 10);
    assert_eq!(parsed_vtp.num_points(), 11);

    // PointProbeSet OpenFOAM table formatting
    let mut probe_set = PointProbeSet::new(
        "phi",
        vec![
            PointProbeSpec {
                name: "p0".into(),
                position: pt,
            },
            PointProbeSpec {
                name: "outside".into(),
                position: [99.0, 0.0, 0.0],
            },
        ],
    );
    let row = probe_set.sample_structured(0.5, &view, &values, InterpolationMode::Trilinear);
    assert!((row[0].unwrap() - f(pt[0], pt[1], pt[2])).abs() < 1e-12);
    assert!(row[1].is_none());

    let mut table = Vec::new();
    probe_set.write_openfoam_table(&mut table).unwrap();
    let table_str = String::from_utf8(table).unwrap();
    assert!(table_str.contains("# Probe 0"));
    assert!(table_str.contains("nan"));
}

#[test]
fn particle_cloud_probes_constant_reproduction() {
    let mut positions = Vec::new();
    for iz in 0..3 {
        for iy in 0..3 {
            for ix in 0..3 {
                positions.push([ix as f64 * 0.1, iy as f64 * 0.1, iz as f64 * 0.1]);
            }
        }
    }
    let cloud = ParticleCloudView::new(&positions);
    let constant = vec![42.5; positions.len()];
    let vec_const = vec![[1.0, -2.0, 3.0]; positions.len()];

    let s = cloud.sample_kernel(&constant, [0.12, 0.08, 0.14], 0.25).unwrap();
    assert!((s - 42.5).abs() < 1e-13);

    let v = cloud
        .sample_kernel_vector(&vec_const, [0.12, 0.08, 0.14], 0.25)
        .unwrap();
    assert!((v[0] - 1.0).abs() < 1e-13);
    assert!((v[1] + 2.0).abs() < 1e-13);
    assert!((v[2] - 3.0).abs() < 1e-13);

    assert!(cloud.sample_kernel(&constant, [10.0, 10.0, 10.0], 0.25).is_none());
    assert_eq!(cloud.sample_nearest(&constant, [0.0, 0.0, 0.0], Some(0.05)), Some(42.5));
}

#[test]
fn function_objects_diagnostics_and_merges() {
    // FieldMinMax + merge
    let a = FieldMinMax::from_scalars(&[1.0, 5.0, -2.0], Some(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])).unwrap();
    let b = FieldMinMax::from_scalars(&[3.0, -7.0, 4.0], Some(&[[3.0, 0.0, 0.0], [4.0, 0.0, 0.0], [5.0, 0.0, 0.0]])).unwrap();
    let m = a.merge(&b);
    assert_eq!(m.min, -7.0);
    assert_eq!(m.min_location, Some([4.0, 0.0, 0.0]));
    assert_eq!(m.max, 5.0);
    assert_eq!(m.max_location, Some([1.0, 0.0, 0.0]));
    assert_eq!(m.count, 6);
    assert!((m.mean() - (4.0 / 6.0)).abs() < 1e-14);

    // VolumeIntegral + merge
    let v1 = VolumeIntegral::from_uniform_volume(&[2.0, 4.0], 0.5).unwrap();
    let v2 = VolumeIntegral::from_volumes(&[6.0], &[1.0]).unwrap();
    let vm = v1.merge(&v2);
    assert!((vm.volume - 2.0).abs() < 1e-15);
    assert!((vm.integral - 9.0).abs() < 1e-15);
    assert!((vm.volume_average() - 4.5).abs() < 1e-15);

    // SurfaceForce + ForceCoeffs
    // Flat plate facing -x (normal into body = +x) with area 2.0, dp = 10.0, shear = [0, 3.0, 0]
    let sf = SurfaceForce::integrate(
        &[[0.0, 1.0, 0.0]],
        &[[1.0, 0.0, 0.0]],
        &[2.0],
        &[110.0],
        Some(&[[0.0, 3.0, 0.0]]),
        100.0,
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    assert_eq!(sf.pressure_force, [20.0, 0.0, 0.0]);
    assert_eq!(sf.viscous_force, [0.0, 6.0, 0.0]);
    assert_eq!(sf.total_force(), [20.0, 6.0, 0.0]);
    // r x F = [0, 1, 0] x [20, 6, 0] = [0, 0, -20]
    assert_eq!(sf.moment, [0.0, 0.0, -20.0]);

    let cfg = ForceCoeffsConfig {
        rho_ref: 2.0,
        u_ref: 2.0, // q_inf = 0.5 * 2 * 4 = 4
        area_ref: 2.0, // denom_f = 8
        length_ref: 2.5, // denom_m = 20
        drag_dir: [1.0, 0.0, 0.0],
        lift_dir: [0.0, 1.0, 0.0],
    };
    let coeffs = sf.coefficients(&cfg).unwrap();
    assert!((coeffs.cd - 2.5).abs() < 1e-14);
    assert!((coeffs.cl - 0.75).abs() < 1e-14);
    assert!((coeffs.cm - (-1.0)).abs() < 1e-14);

    // ResidualTracker
    let mut tracker = ResidualTracker::new("p");
    tracker.record_slice(0, 0.0, &[1.0, -1.0]);
    assert!(!tracker.is_converged(1e-6, 1e-4));
    tracker.record_slice(1, 0.1, &[1e-5, -1e-5]);
    assert!(tracker.is_converged(1e-6, 1e-4));
    let mut csv = Vec::new();
    tracker.write_csv(&mut csv).unwrap();
    assert!(String::from_utf8(csv).unwrap().contains("step,time,l1,l2,linf"));

    // TimeSeriesLogger
    let dir = unique_test_dir("logger");
    let log_path = dir.join("diag.csv");
    {
        let mut logger = TimeSeriesLogger::create(&log_path, &["time", "cd", "cl"]).unwrap();
        logger.write_row(&[0.0, 1.2, 0.0]).unwrap();
        logger.write_row(&[0.1, 1.15, 0.05]).unwrap();
    }
    let content = fs::read_to_string(&log_path).unwrap();
    assert_eq!(content.lines().count(), 3);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn error_validation_catches_bad_inputs() {
    let mut grid = VtiGrid::new_cells(2, 2, 2, [0.0; 3], [1.0; 3]).unwrap();
    assert!(matches!(
        grid.add_cell_scalar_f64("bad", vec![1.0; 7]),
        Err(VtkError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        VtiGrid::new_cells(2, 2, 2, [0.0; 3], [0.0, 1.0, 1.0]),
        Err(VtkError::InvalidGeometry(_))
    ));
    assert!(matches!(
        Extent3D::new(5, 3, 0, 1, 0, 1),
        Err(VtkError::InvalidExtent(_))
    ));
    assert!(matches!(
        DataArray::new("bad_comp", 3, DataValues::F64(vec![1.0, 2.0])),
        Err(VtkError::DimensionMismatch { .. })
    ));
    assert!(read_vti_bytes(b"<VTKFile type=\"Wrong\"></VTKFile>").is_err());
}
