#![cfg(feature = "mpi_backend")]

use field_core::{DecompositionError, UniformMesh, UniformMeshConfig};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use std::process::Command;

#[test]
fn mesh_inputs_across_ranks() {
    const CHILD: &str = "FIELD_MESH_INPUT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for n in [2, 4] {
            let output = Command::new("mpirun")
                .args(["--timeout", "60", "--oversubscribe", "-np", &n.to_string()])
                .arg(std::env::current_exe().unwrap())
                .arg("--nocapture")
                .env(CHILD, "1")
                .output()
                .expect("launch mpirun");
            let stdout = String::from_utf8(output.stdout).unwrap();
            print!("{stdout}");
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            let marker = format!("rank-test size={n}");
            assert_eq!(stdout.lines().filter(|line| *line == marker).count(), n);
            for fault in [0, n - 1] {
                assert!(stdout.contains(&format!("rank {fault}: mesh requires ng >= 1")));
            }
        }
        return;
    }

    let comm = MpiCommBackend::new(get_mpi_world());
    let size = comm.size();
    println!("rank-test size={size}");
    let rank = comm.rank();
    let mut cfg = UniformMeshConfig { nx: size as usize, ng: 1, ..Default::default() };
    let build = |c: &UniformMeshConfig| {
        UniformMesh::try_from_config_decomposed(c, [size, 1, 1], [rank, 0, 0])
    };
    for fault in [0, size - 1] {
        cfg.ng = if rank == fault { 0 } else { 1 };
        let err = build(&cfg).err();
        let refused = comm.all_reduce_sum_f64(f64::from(err.is_some()));
        assert_eq!(refused, 1.0);
        assert_eq!(err, (rank == fault).then_some(DecompositionError::ZeroGhostLayers));
        if let Some(e) = err {
            println!("rank {rank}: {e}");
        }
    }

    cfg.ng = 1;
    cfg.nx -= 1;
    let empty = matches!(build(&cfg), Err(DecompositionError::ZeroCellAxis { axis: 0, .. }));
    assert_eq!(comm.all_reduce_sum_f64(f64::from(empty)), 1.0);
    assert_eq!(empty, rank == size - 1);

    cfg.x_edges = Some((0..=cfg.nx).map(|i| 2.0 * i as f64 / cfg.nx as f64).collect());
    let mismatch = matches!(build(&cfg), Err(DecompositionError::EdgeBoundsMismatch { axis: 0, .. }));
    assert_eq!(comm.all_reduce_sum_f64(f64::from(mismatch)), f64::from(size));
    finalize_mpi();
}
