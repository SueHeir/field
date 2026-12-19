use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::TAU;

const N: usize = 12;
const A: [usize; 4] = [0, 1, 4, 6];
const B: [usize; 4] = [0, 1, 3, 7];
type Ring = [f64; N];

fn mesh() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: N,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [N as f64, 1.0, 1.0],
        ..Default::default()
    })
}

fn occupation(sites: [usize; 4]) -> Ring {
    let mut u = [0.0; N];
    for x in sites {
        u[x] = 1.0;
    }
    u
}

fn blur(mesh: &UniformMesh, u: Ring) -> Ring {
    let site = |c| (mesh.cell_centroid(c)[0].floor() as isize).rem_euclid(N as isize) as usize;
    let padded: Vec<_> = (0..mesh.n_cells_total()).map(|c| u[site(c)]).collect();
    let lap = two_point_laplacian(mesh, &padded);
    let mut out = [f64::NAN; N];
    for (c, delta) in lap.into_iter().enumerate() {
        if mesh.is_local_cell(c) {
            out[site(c)] = 4.0 * padded[c] + delta;
        }
    }
    out
}

#[test]
fn once_blurred_power_matches_cyclic_pair_counts() {
    let mesh = mesh();
    let counts = [4, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1];
    for sites in [A, B] {
        let image = blur(&mesh, occupation(sites));
        for k in 0..N {
            let omega = TAU * k as f64 / N as f64;
            let mut re = 0.0;
            let mut im = 0.0;
            for (x, value) in image.iter().enumerate() {
                let (sin, cos) = (omega * x as f64).sin_cos();
                re += value * cos;
                im -= value * sin;
            }
            let power = re * re + im * im;
            let original = counts
                .iter()
                .enumerate()
                .map(|(d, &count)| f64::from(count) * (omega * d as f64).cos())
                .sum::<f64>();
            let expected = (2.0 + 2.0 * omega.cos()).powi(2) * original;
            assert!(
                (power - expected).abs() <= 2e-10,
                "{sites:?} k={k}: power {power}, expected {expected}"
            );
        }
    }
}

fn triple_sum(sites: [usize; 4]) -> u32 {
    let weight = |x: usize, s: usize| match (x + N - s) % N {
        0 => 6u32,
        1 | 11 => 4,
        2 | 10 => 1,
        _ => 0,
    };
    let mut sum = 0;
    for a in sites {
        for b in sites {
            for c in sites {
                for x in 0..N {
                    sum += weight(x, a) * weight(x, b) * weight(x, c);
                }
            }
        }
    }
    sum
}

#[test]
fn twice_blurred_cubes_distinguish_inequivalent_patterns() {
    for shift in 0..N {
        assert!(
            !A.iter().all(|&x| B.contains(&((shift + x) % N))),
            "translation {shift}"
        );
        assert!(
            !A.iter().all(|&x| B.contains(&((shift + N - x) % N))),
            "reflection {shift}"
        );
    }
    let mesh = mesh();
    for (sites, expected) in [(A, 3730), (B, 3946)] {
        let image = blur(&mesh, blur(&mesh, occupation(sites)));
        let squares = image.iter().map(|x| x * x).sum::<f64>();
        let cubes = image.iter().map(|x| x * x * x).sum::<f64>();
        assert_eq!(squares, 466.0, "{sites:?}");
        assert_eq!(cubes, f64::from(expected), "{sites:?}");
        assert_eq!(cubes, f64::from(triple_sum(sites)), "{sites:?}");
    }
}
