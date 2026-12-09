//! Genuine MPI multi-rank verification test for `field_vtk`.
//!
//! Runs cleanly both under `cargo test --workspace` (1 rank) and under
//! `mpirun -np 2` / `mpirun -np 4` to verify:
//! - Per-rank `.vti` structured-grid pieces from a `field_core::UniformMesh`
//!   domain decomposition + rank-0 `.pvti` master + `.pvd` collection
//! - Per-rank `.vtp` particle clouds + rank-0 `.pvtp` master + `.pvd` collection
//! - Bit-exact round-trip parsing of all ranks' pieces by rank 0 after an MPI barrier

use std::fs;
use std::path::PathBuf;

use field_core::uniform::{factor_decomposition, rank_position};
use field_core::{extent_offset, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use field_vtk::prelude::*;
use field_vtk::{read_pvd_file, read_pvti_file, read_pvtp_file, read_vti_file, read_vtp_file};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};

fn analytic_field(x: f64, y: f64, z: f64, t: f64) -> f64 {
    10.0 + 2.5 * x - 1.5 * y + 3.0 * z + 0.5 * t
}

fn main() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank() as usize;
    let size = comm.size() as usize;

    // Broadcast a shared run directory name from rank 0 so all ranks write into
    // the exact same directory under $TMPDIR (never hardcoded /tmp).
    let run_id: u64 = if rank == 0 {
        std::process::id() as u64
    } else {
        0
    };
    let run_id_f = comm.all_reduce_sum_f64(run_id as f64) as u64;
    let out_dir: PathBuf = std::env::temp_dir().join(format!("field_vtk_mpi_{size}r_{run_id_f}"));
    if rank == 0 {
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&out_dir).expect("rank 0 create out_dir");
    }
    comm.barrier();

    // -----------------------------------------------------------------------
    // 1. Decomposed UniformMesh -> per-rank .vti + .pvti + .pvd
    // -----------------------------------------------------------------------
    let cfg = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 4,
        ng: 1,
        bounds_lo: [0.0, -1.0, 0.5],
        bounds_hi: [2.0, 2.0, 1.5],
        ..Default::default()
    };
    let global_dims = [cfg.nx, cfg.ny, cfg.nz];
    let spacing = [
        (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / cfg.nx as f64,
        (cfg.bounds_hi[1] - cfg.bounds_lo[1]) / cfg.ny as f64,
        (cfg.bounds_hi[2] - cfg.bounds_lo[2]) / cfg.nz as f64,
    ];
    let decomp = factor_decomposition(size as i32, global_dims).expect("factor_decomposition");
    let pos = rank_position(rank as i32, decomp);
    let mesh = UniformMesh::from_config_decomposed(&cfg, decomp, pos);

    let (local_dims, local_offset) = extent_offset(global_dims, decomp, pos);
    assert_eq!(local_dims, mesh.dims());

    let whole_extent = Extent3D::from_cells(cfg.nx, cfg.ny, cfg.nz);
    let my_extent = Extent3D::new(
        local_offset[0],
        local_offset[0] + local_dims[0],
        local_offset[1],
        local_offset[1] + local_dims[1],
        local_offset[2],
        local_offset[2] + local_dims[2],
    )
    .expect("valid local extent");

    // Compute all ranks' extents deterministically from factor_decomposition.
    let all_extents: Vec<Extent3D> = (0..size)
        .map(|r| {
            let p = rank_position(r as i32, decomp);
            let (d, o) = extent_offset(global_dims, decomp, p);
            Extent3D::new(o[0], o[0] + d[0], o[1], o[1] + d[1], o[2], o[2] + d[2]).unwrap()
        })
        .collect();

    let mut vti_writer = ParallelWriter::new(&out_dir, "mesh_field", rank, size).unwrap();
    for step in 0..2 {
        let time = step as f64 * 0.25;
        let mut grid = VtiGrid::new_piece(whole_extent, my_extent, cfg.bounds_lo, spacing).unwrap();
        let mut phi = Vec::with_capacity(my_extent.num_cells());
        let mut rank_arr = Vec::with_capacity(my_extent.num_cells());

        // VTK ImageData order: x fastest, then y, then z.
        for k in 0..local_dims[2] {
            for j in 0..local_dims[1] {
                for i in 0..local_dims[0] {
                    let c = mesh.idx(i, j, k);
                    let cen = mesh.cell_centroid(c);
                    phi.push(analytic_field(cen[0], cen[1], cen[2], time));
                    rank_arr.push(rank as i32);
                }
            }
        }
        grid.add_cell_scalar_f64("phi", phi).unwrap();
        grid.add_cell_data(DataArray::scalar_i32("mpi_rank", rank_arr))
            .unwrap();
        grid.add_time_value(time);

        vti_writer
            .write_vti_step(step, time, &grid, &all_extents, BinaryEncoding::RawAppended)
            .unwrap();
    }

    // -----------------------------------------------------------------------
    // 2. Distributed particle clouds -> per-rank .vtp + .pvtp + .pvd
    // -----------------------------------------------------------------------
    let mut vtp_writer = ParallelWriter::new(&out_dir, "particles", rank, size).unwrap();
    let n_local_pts = 3 + rank;
    let pts: Vec<[f64; 3]> = (0..n_local_pts)
        .map(|i| [rank as f64 + 0.1 * i as f64, i as f64 * 0.25, 0.5])
        .collect();
    let mut cloud = VtpCloud::new(pts);
    cloud
        .add_point_scalar_f64("mass", vec![1.5 + rank as f64; n_local_pts])
        .unwrap();
    cloud
        .add_point_data(DataArray::scalar_u64(
            "gid",
            (0..n_local_pts).map(|i| (rank * 100 + i) as u64).collect(),
        ))
        .unwrap();
    vtp_writer
        .write_vtp_step(0, 0.0, &cloud, BinaryEncoding::RawAppended)
        .unwrap();

    // Wait for every rank to flush its files before rank 0 validates them.
    comm.barrier();

    if rank == 0 {
        // Validate .pvd -> .pvti (or .vti when size == 1) -> all cells exact
        let pvd = read_pvd_file(out_dir.join("mesh_field.pvd")).expect("read mesh_field.pvd");
        assert_eq!(pvd.len(), 2);
        for (step, entry) in pvd.entries.iter().enumerate() {
            let time = step as f64 * 0.25;
            assert!((entry.timestep - time).abs() < 1e-15);

            let piece_files: Vec<(Extent3D, String)> = if size == 1 {
                vec![(whole_extent, entry.file.clone())]
            } else {
                let pvti = read_pvti_file(out_dir.join(&entry.file)).expect("read .pvti");
                assert_eq!(pvti.whole_extent, whole_extent);
                assert_eq!(pvti.pieces.len(), size);
                pvti.pieces
                    .into_iter()
                    .map(|p| (p.extent, p.source))
                    .collect()
            };

            let mut total_cells_seen = 0usize;
            for (expected_ext, src) in piece_files {
                let g = read_vti_file(out_dir.join(&src)).expect("read .vti piece");
                assert_eq!(g.whole_extent, whole_extent);
                assert_eq!(g.piece_extent, expected_ext);
                let phi = g.cell_data[0].as_f64().expect("phi Float64");
                let mut idx = 0;
                for iz in expected_ext.z0..expected_ext.z1 {
                    for iy in expected_ext.y0..expected_ext.y1 {
                        for ix in expected_ext.x0..expected_ext.x1 {
                            let x = cfg.bounds_lo[0] + (ix as f64 + 0.5) * spacing[0];
                            let y = cfg.bounds_lo[1] + (iy as f64 + 0.5) * spacing[1];
                            let z = cfg.bounds_lo[2] + (iz as f64 + 0.5) * spacing[2];
                            let expected = analytic_field(x, y, z, time);
                            assert!(
                                (phi[idx] - expected).abs() < 1e-12,
                                "mismatch at ({ix},{iy},{iz}): got {}, expected {}",
                                phi[idx],
                                expected
                            );
                            idx += 1;
                        }
                    }
                }
                total_cells_seen += idx;
            }
            assert_eq!(total_cells_seen, whole_extent.num_cells());
        }

        // Validate particle .pvd -> .pvtp (or .vtp) -> all particles accounted for
        let p_pvd = read_pvd_file(out_dir.join("particles.pvd")).expect("read particles.pvd");
        assert_eq!(p_pvd.len(), 1);
        let vtp_files: Vec<String> = if size == 1 {
            vec![p_pvd.entries[0].file.clone()]
        } else {
            let pvtp = read_pvtp_file(out_dir.join(&p_pvd.entries[0].file)).expect("read .pvtp");
            assert_eq!(pvtp.piece_sources.len(), size);
            pvtp.piece_sources
        };
        let mut total_pts = 0usize;
        for src in vtp_files {
            let c = read_vtp_file(out_dir.join(&src)).expect("read .vtp piece");
            total_pts += c.num_points();
        }
        let expected_pts: usize = (0..size).map(|r| 3 + r).sum();
        assert_eq!(total_pts, expected_pts);

        let _ = fs::remove_dir_all(&out_dir);
        println!(
            "field_vtk MPI multi-rank test PASSED ({size} rank(s), {} cells, {total_pts} particles)",
            whole_extent.num_cells()
        );
    }

    comm.barrier();
    finalize_mpi();
}
