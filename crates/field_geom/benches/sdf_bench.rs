//! Zero-dependency release benchmark for `field_geom`:
//!
//! 1. Binary & ASCII STL load throughput.
//! 2. SAH AABB BVH build time across triangle counts (12 to 20,480 triangles).
//! 3. BVH vs brute-force SDF query latency (ns/query) and speedup on box,
//!    cylinder, conical hopper, and subdivided icospheres.
//!
//! Run with:
//!   `cargo bench -p field_geom`

use std::hint::black_box;
use std::time::Instant;

use field_geom::{
    box_mesh, conical_hopper_mesh, cylinder_mesh, icosphere_mesh, read_stl_bytes, to_ascii_stl,
    to_binary_stl, MeshSdf, TriangleMesh, Vec3,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn gen_points(mesh: &TriangleMesh, n: usize, seed: u64) -> Vec<Vec3> {
    let b = mesh.bounds();
    let pad = 0.5 * b.diagonal();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            [
                rng.uniform(b.min[0] - pad, b.max[0] + pad),
                rng.uniform(b.min[1] - pad, b.max[1] + pad),
                rng.uniform(b.min[2] - pad, b.max[2] + pad),
            ]
        })
        .collect()
}

/// `MAC_RUN_HOST` if set, else `<os>-<arch>`; never the machine's own name.
/// `field_core::verify::host_label` is the same rule, but this crate depends on
/// nothing.
fn host_label() -> String {
    match std::env::var("MAC_RUN_HOST") {
        Ok(h) if !h.trim().is_empty() => h.trim().to_string(),
        _ => match (std::env::consts::OS, std::env::consts::ARCH) {
            ("macos", "aarch64") => "macos-arm64".to_string(),
            (os, arch) => format!("{os}-{arch}"),
        },
    }
}

fn main() {
    let host = host_label();
    println!(
        "# field_geom benchmark (host={}, arch={}, os={})",
        host,
        std::env::consts::ARCH,
        std::env::consts::OS
    );

    let cases: Vec<(&str, TriangleMesh, usize, usize)> = vec![
        ("box_12", box_mesh([-1.0; 3], [1.0; 3]), 50_000, 10_000),
        ("cylinder_256", cylinder_mesh([0.0; 3], 1.0, 1.5, 64), 50_000, 2_000),
        (
            "hopper_256",
            conical_hopper_mesh([0.0, 0.0], 0.0, 1.2, 0.25, 0.85, 64),
            50_000,
            2_000,
        ),
        ("sphere_320", icosphere_mesh([0.0; 3], 1.0, 2), 50_000, 2_000),
        ("sphere_1280", icosphere_mesh([0.0; 3], 1.0, 3), 50_000, 1_000),
        ("sphere_5120", icosphere_mesh([0.0; 3], 1.0, 4), 50_000, 300),
        ("sphere_20480", icosphere_mesh([0.0; 3], 1.0, 5), 25_000, 100),
    ];

    println!();
    println!(
        "{:<14} {:>7} {:>7} {:>10} {:>12} {:>12} {:>9}",
        "mesh", "tris", "nodes", "build_ms", "bvh_ns/q", "bf_ns/q", "speedup"
    );
    println!("{}", "-".repeat(78));

    for (name, mesh, n_bvh, n_bf) in &cases {
        let t0 = Instant::now();
        let sdf = MeshSdf::from_mesh(mesh).unwrap();
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;

        let pts_bvh = gen_points(mesh, *n_bvh, 0xA1B2_C3D4);
        let t1 = Instant::now();
        let mut acc = 0.0f64;
        for &p in &pts_bvh {
            acc += sdf.signed_distance(black_box(p));
        }
        let bvh_ns = t1.elapsed().as_secs_f64() * 1e9 / (*n_bvh as f64);
        black_box(acc);

        let pts_bf = &pts_bvh[..(*n_bf).min(pts_bvh.len())];
        let t2 = Instant::now();
        let mut acc_bf = 0.0f64;
        for &p in pts_bf {
            acc_bf += sdf.query_brute_force(black_box(p)).signed_distance;
        }
        let bf_ns = t2.elapsed().as_secs_f64() * 1e9 / (pts_bf.len() as f64);
        black_box(acc_bf);

        println!(
            "{:<14} {:>7} {:>7} {:>10.3} {:>12.1} {:>12.1} {:>8.1}x",
            name,
            sdf.triangle_count(),
            sdf.node_count(),
            build_ms,
            bvh_ns,
            bf_ns,
            bf_ns / bvh_ns
        );
    }

    // STL parse throughput on sphere_5120 (5,120 triangles).
    let sphere_5120 = &cases[5].1;
    let bin_bytes = to_binary_stl(sphere_5120, "bench sphere_5120");
    let ascii_str = to_ascii_stl(sphere_5120, "bench_sphere_5120");

    let n_iter_bin = 50;
    let tb0 = Instant::now();
    for _ in 0..n_iter_bin {
        let m = read_stl_bytes(black_box(&bin_bytes)).unwrap();
        black_box(m.triangle_count());
    }
    let bin_ms = tb0.elapsed().as_secs_f64() * 1e3 / (n_iter_bin as f64);

    let n_iter_ascii = 10;
    let ta0 = Instant::now();
    for _ in 0..n_iter_ascii {
        let m = read_stl_bytes(black_box(ascii_str.as_bytes())).unwrap();
        black_box(m.triangle_count());
    }
    let ascii_ms = ta0.elapsed().as_secs_f64() * 1e3 / (n_iter_ascii as f64);

    println!();
    println!(
        "STL parse (5,120 tris): binary = {:.3} ms ({:.1} ktris/s), ASCII = {:.3} ms ({:.1} ktris/s)",
        bin_ms,
        5.12 / (bin_ms * 1e-3),
        ascii_ms,
        5.12 / (ascii_ms * 1e-3),
    );
}
