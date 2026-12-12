use field_core::{
    halo_exchange_reverse_all, FieldData, FieldRegistry, FvMesh, HaloPeriodicity, HaloTopology,
    StructuredMesh, UniformMesh, UniformMeshConfig,
};
use grass_mpi::SingleProcessComm;

#[derive(FieldData)]
struct Scalar {
    #[reverse]
    values: Vec<f64>,
}

fn mesh(topology: HaloTopology) -> UniformMesh {
    let cfg = UniformMeshConfig {
        nx: 4,
        ny: 5,
        nz: 6,
        ng: 2,
        ..Default::default()
    };
    UniformMesh::from_config_periodic(&cfg, topology, HaloPeriodicity::ALL)
}

fn check_reverse(mesh: &UniformMesh, mut values: Vec<f64>, additions: &[f64]) {
    let [nx, ny, nz] = mesh.dims();
    let mut owners = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let cell = mesh.idx(i, j, k);
                values[cell] = 1000.0 + cell as f64;
                owners.push((cell, values[cell] + additions[cell]));
            }
        }
    }
    let mut registry = FieldRegistry::new();
    registry.register(Scalar { values });
    halo_exchange_reverse_all(mesh.halo_plan(), &registry, &SingleProcessComm::new());
    let result = registry.get::<Scalar>().unwrap();
    for (cell, expected) in owners {
        assert_eq!(result.values[cell], expected, "owner raw index {cell}");
    }
}

#[test]
fn full26_adds_every_ghost_to_its_modulo_owner() {
    let mesh = mesh(HaloTopology::Full26);
    let [nx, ny, nz] = mesh.dims();
    let ng = mesh.n_ghost();
    let values: Vec<f64> = (0..mesh.n_cells_total())
        .map(|raw| (raw + 1) as f64)
        .collect();
    let mut additions = vec![0.0; values.len()];
    for i in 0..nx + 2 * ng {
        for j in 0..ny + 2 * ng {
            for k in 0..nz + 2 * ng {
                if (ng..ng + nx).contains(&i)
                    && (ng..ng + ny).contains(&j)
                    && (ng..ng + nz).contains(&k)
                {
                    continue;
                }
                let owner = mesh.idx((i + nx - ng) % nx, (j + ny - ng) % ny, (k + nz - ng) % nz);
                additions[owner] += values[mesh.idx_raw(i, j, k)];
            }
        }
    }
    check_reverse(&mesh, values, &additions);
}

#[test]
fn face_only_counts_face_slabs_without_edges_or_corners() {
    let mesh = mesh(HaloTopology::FaceOnly);
    let [nx, ny, nz] = mesh.dims();
    let ng = mesh.n_ghost();
    let slabs = |p: usize, n: usize| usize::from(p < ng) + usize::from(p >= n - ng);
    let mut additions = vec![0.0; mesh.n_cells_total()];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                additions[mesh.idx(i, j, k)] = (slabs(i, nx) + slabs(j, ny) + slabs(k, nz)) as f64;
            }
        }
    }
    check_reverse(&mesh, vec![1.0; mesh.n_cells_total()], &additions);
}
