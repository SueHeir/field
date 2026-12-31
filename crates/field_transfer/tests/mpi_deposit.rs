#![cfg(feature = "mpi_backend")]

use field_core::{FvMesh, HaloPeriodicity, HaloTopology, UniformMesh, UniformMeshConfig};
use field_transfer::scatter_and_fold;
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use std::process::Command;

#[test]
fn corner_deposit_across_ranks() {
    const CHILD: &str = "FIELD_TRANSFER_DEPOSIT_CHILD";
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
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let marker = format!("rank-test size={n}");
            assert_eq!(stdout.lines().filter(|line| *line == marker).count(), n);
            for rank in 0..n {
                for fault in [None, Some(0), Some(n - 1)] {
                    let message = format!("rank {rank}: FaceOnly refused, fault={fault:?}");
                    assert_eq!(stdout.lines().filter(|line| *line == message).count(), 2);
                }
            }
        }
        return;
    }

    let comm = MpiCommBackend::new(get_mpi_world());
    let size = comm.size();
    println!("rank-test size={size}");
    let rank = comm.rank();
    let cfg = UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        ..Default::default()
    };
    let ny = size / 2;
    let build = |topology| {
        UniformMesh::try_from_config_decomposed_periodic(
            &cfg,
            [2, ny, 1],
            [rank / ny, rank % ny, 0],
            topology,
            HaloPeriodicity::ALL,
        )
        .unwrap()
    };
    let full = build(HaloTopology::Full26);
    let face = build(HaloTopology::FaceOnly);
    let corner = [0.53, if ny == 2 { 0.53 } else { 0.03 }, 0.03];
    for (source, point) in [(size - 1, corner), (0, [0.03; 3])] {
        let count = usize::from(rank == source);
        let positions = &[point][..count];
        let values = &[1.0][..count];
        let (cells, stats) = scatter_and_fold(&full, positions, values, &comm);
        assert_eq!(stats.applied, count);
        let local = (0..cells.len())
            .filter(|&c| full.is_local_cell(c))
            .map(|c| cells[c])
            .sum();
        let total = comm.all_reduce_sum_f64(local);
        assert!(
            (total - 1.0).abs() <= 1e-14,
            "point {point:?}: owned total {total}"
        );
        for fault in [None, Some(0), Some(size - 1)] {
            let mesh = if fault.is_none() || fault == Some(rank) {
                &face
            } else {
                &full
            };
            let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scatter_and_fold(mesh, positions, values, &comm)
            }));
            let err = refusal.expect_err("FaceOnly accepted");
            let message = err.downcast_ref::<String>().unwrap();
            assert!(message.contains("HaloTopology::Full26") && message.contains("FaceOnly"));
            println!("rank {rank}: FaceOnly refused, fault={fault:?}");
        }
        for fault in [0, size - 1] {
            let short = if rank == fault { &[0.0; 2][..] } else { values };
            let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                scatter_and_fold(&full, positions, short, &comm)
            }));
            let err = refusal.expect_err("uneven lists accepted");
            let message = err.downcast_ref::<String>().unwrap();
            assert!(message.contains("one value per position; not so on 1 rank(s)"));
        }
    }
    finalize_mpi();
}
