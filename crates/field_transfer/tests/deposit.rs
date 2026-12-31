use field_core::{FvMesh, HaloPeriodicity, HaloTopology, UniformMesh, UniformMeshConfig};
use field_transfer::scatter_and_fold;
use grass_mpi::SingleProcessComm;

fn corner(topology: HaloTopology) -> f64 {
    let cfg = UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        ..Default::default()
    };
    let mesh = UniformMesh::from_config_periodic(&cfg, topology, HaloPeriodicity::ALL);
    let (cells, stats) = scatter_and_fold(&mesh, &[[0.03; 3]], &[1.0], &SingleProcessComm::new());
    assert_eq!(stats.applied, 1);
    (0..cells.len())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| cells[c])
        .sum()
}

#[test]
fn periodic_corner_full26() {
    let total = corner(HaloTopology::Full26);
    assert!((total - 1.0).abs() <= 1e-14, "owned total {total}");
}

#[test]
#[should_panic(expected = "HaloTopology::Full26")]
fn periodic_corner_refuses_face_only() {
    let total = corner(HaloTopology::FaceOnly);
    panic!("FaceOnly accepted: owned total {total}");
}
