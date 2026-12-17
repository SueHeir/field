use field_core::{
    halo_exchange_forward, FieldData, FvMesh, HaloPeriodicity, HaloTopology, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_mpi::SingleProcessComm;
use std::f64::consts::{PI, TAU};

const NX: usize = 31;
const NY: usize = 23;
type Spin = [f64; 3];

#[derive(FieldData)]
struct Spins {
    #[forward]
    x: Vec<f64>,
    #[forward]
    y: Vec<f64>,
    #[forward]
    z: Vec<f64>,
}

fn dot(a: Spin, b: Spin) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn analytic(i: usize, j: usize, k: f64, m: f64) -> Spin {
    let x = TAU * k * (i as f64 + 0.31) / NX as f64;
    let y = TAU * (j as f64 + 0.27) / NY as f64;
    let v = [x.sin(), y.sin(), m + x.cos() + y.cos()];
    let norm = dot(v, v).sqrt();
    v.map(|t| t / norm)
}

fn area(a: Spin, b: Spin, c: Spin) -> f64 {
    let cross = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];
    2.0 * dot(a, cross).atan2(1.0 + dot(a, b) + dot(b, c) + dot(c, a))
}

fn check_degree(k: f64, m: f64, expected: f64, plaquette: fn(Spin, Spin, Spin, Spin) -> f64) {
    let cfg = UniformMeshConfig {
        nx: NX,
        ny: NY,
        nz: 1,
        ng: 1,
        ..Default::default()
    };
    let mesh = UniformMesh::from_config_periodic(
        &cfg,
        HaloTopology::Full26,
        HaloPeriodicity::on([true, true, false]),
    );
    let lane = || vec![f64::NAN; mesh.n_cells_total()];
    let mut spins = Spins {
        x: lane(),
        y: lane(),
        z: lane(),
    };
    for i in 0..NX {
        for j in 0..NY {
            let p = mesh.idx(i, j, 0);
            [spins.x[p], spins.y[p], spins.z[p]] = analytic(i, j, k, m);
        }
    }
    halo_exchange_forward(mesh.halo_plan(), &mut spins, &SingleProcessComm::new());

    let read = |i: usize, j: usize| {
        let p = mesh.idx_raw(i + 1, j + 1, 1);
        let s = [spins.x[p], spins.y[p], spins.z[p]];
        assert!(
            s.iter().all(|v| v.is_finite()) && (dot(s, s) - 1.0).abs() <= 1e-13,
            "invalid spin at ({i},{j}): {s:?}"
        );
        if i == NX || j == NY {
            let continuation = analytic(i, j, k, m);
            for d in 0..3 {
                assert!(
                    (s[d] - continuation[d]).abs() <= 1e-13,
                    "seam ({i},{j}), component {d}: {} vs {}",
                    s[d],
                    continuation[d]
                );
            }
        }
        s
    };
    let mut total = 0.0;
    for i in 0..NX {
        for j in 0..NY {
            total += plaquette(
                read(i, j),
                read(i + 1, j),
                read(i + 1, j + 1),
                read(i, j + 1),
            );
        }
    }
    let degree = total / (4.0 * PI);
    assert!(
        (degree - expected).abs() <= 1e-11,
        "k={k}, m={m}: degree {degree}, expected {expected}"
    );
}

#[test]
fn single_winding_ac_diagonal() {
    // At m=-1 only (0,0) mod 2π maps north, with sign(cos x cos y) = +1.
    check_degree(1.0, -1.0, 1.0, |a, b, c, d| area(a, b, c) + area(a, c, d));
}

#[test]
fn double_winding_bd_diagonal() {
    let bd = |a, b, c, d| area(a, b, d) + area(b, c, d);
    // Each x winding contributes signs of cos x cos y at north preimages:
    // m=1 admits (0,0), (π,0), (0,π): +1-1-1. At m=3, (π,π) adds +1.
    check_degree(2.0, 1.0, -2.0, bd);
    check_degree(2.0, 3.0, 0.0, bd);
}
