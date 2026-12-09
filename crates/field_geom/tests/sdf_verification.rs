//! Comprehensive unit & analytical verification tests for `field_geom`:
//! - Binary/ASCII STL parsing, auto-detection, round-trip, and error handling.
//! - Mesh topology, watertightness, volume, surface area, and vertex welding.
//! - BVH vs brute-force exact equivalence.
//! - Analytical watertight SDF accuracy & convergence on Box, Sphere, Cylinder,
//!   and Conical Hopper (frustum + pointed cone).

use field_geom::{
    box_mesh, conical_hopper_mesh, cylinder_mesh, detect_stl_format, icosphere_mesh,
    read_ascii_stl, read_binary_stl, read_stl_bytes, to_ascii_stl, to_binary_stl, Box3,
    ConicalHopper, Cylinder, MeshSdf, MeshSdfError, SignMethod, SignedDistanceField, Sphere,
    StlError, StlFormat, TriangleMesh, Vec3,
};

/// Deterministic xorshift64* PRNG so tests are 100% reproducible with zero deps.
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
    fn point_in_box(&mut self, lo: Vec3, hi: Vec3) -> Vec3 {
        [
            self.uniform(lo[0], hi[0]),
            self.uniform(lo[1], hi[1]),
            self.uniform(lo[2], hi[2]),
        ]
    }
}

fn dist3(a: Vec3, b: Vec3) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

// ─── STL I/O & Format Detection ──────────────────────────────────────────────

#[test]
fn stl_binary_and_ascii_round_trip() {
    let bx = Box3::new([-1.25, 0.5, -0.75], [2.5, 3.0, 1.5]);
    let mesh = bx.to_mesh();

    // Binary STL round-trip (coordinates are exact f32 dyadic rationals here).
    let bin = to_binary_stl(&mesh, "field_geom binary test");
    assert_eq!(detect_stl_format(&bin).unwrap(), StlFormat::Binary);
    let from_bin = read_stl_bytes(&bin).unwrap();
    assert_eq!(from_bin.triangle_count(), 12);
    assert_eq!(from_bin.vertex_count(), 8);
    assert!(from_bin.is_watertight());

    // ASCII STL round-trip (f64 precision).
    let ascii = to_ascii_stl(&mesh, "box_solid");
    assert_eq!(detect_stl_format(ascii.as_bytes()).unwrap(), StlFormat::Ascii);
    let from_ascii = read_stl_bytes(ascii.as_bytes()).unwrap();
    assert_eq!(from_ascii.triangle_count(), 12);
    assert_eq!(from_ascii.vertex_count(), 8);
    assert!(from_ascii.is_watertight());
}

#[test]
fn stl_binary_starting_with_solid_header_is_detected_as_binary() {
    let mesh = box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    // Classic real-world STL trap: binary file whose 80-byte header begins with "solid ".
    let bin = to_binary_stl(&mesh, "solid misleading_binary_header");
    assert_eq!(detect_stl_format(&bin).unwrap(), StlFormat::Binary);
    let loaded = read_stl_bytes(&bin).unwrap();
    assert_eq!(loaded.triangle_count(), 12);
    assert!(loaded.is_watertight());
}

#[test]
fn stl_ascii_case_insensitive_crlf_and_scientific() {
    let text = "\r\n  SOLID MixedCase\r\n\
        FACET NORMAL 0 0 1\r\n\
          OUTER LOOP\r\n\
            VERTEX 0.0e0 0.0E+0 1.0e-2\r\n\
            VERTEX 1.0e0 0.0e0 1.0e-2\r\n\
            VERTEX 0.0e0 1.0e0 1.0e-2\r\n\
          ENDLOOP\r\n\
        ENDFACET\r\n\
        ENDSOLID MixedCase\r\n";
    let mesh = read_ascii_stl(text).unwrap();
    assert_eq!(mesh.triangle_count(), 1);
    assert_eq!(mesh.vertex_count(), 3);
    assert!((mesh.vertices()[0][2] - 0.01).abs() < 1e-15);
}

#[test]
fn stl_error_handling() {
    // Empty input
    assert!(matches!(read_stl_bytes(&[]), Err(StlError::UnexpectedEof(_))));

    // Truncated binary header
    assert!(matches!(
        read_binary_stl(&[0u8; 40]),
        Err(StlError::UnexpectedEof(_))
    ));

    // Binary length mismatch (declares 2 triangles, provides 1)
    let mut bad_bin = vec![0u8; 84 + 50];
    bad_bin[80..84].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        read_binary_stl(&bad_bin),
        Err(StlError::LengthMismatch {
            expected: 184,
            actual: 134
        })
    ));

    // Non-finite float in binary STL
    let mut nan_bin = vec![0u8; 84 + 50];
    nan_bin[80..84].copy_from_slice(&1u32.to_le_bytes());
    nan_bin[84 + 12..84 + 16].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        read_binary_stl(&nan_bin),
        Err(StlError::NonFiniteCoordinate { triangle: 0 })
    ));

    // Malformed ASCII STL
    let bad_ascii = "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 bad\nendloop\nendfacet\nendsolid x\n";
    assert!(matches!(read_ascii_stl(bad_ascii), Err(StlError::Parse { line: 4, .. })));

    // Empty mesh into MeshSdf
    let empty = TriangleMesh::new(vec![], vec![]);
    assert_eq!(MeshSdf::from_mesh(&empty).unwrap_err(), MeshSdfError::EmptyMesh);
}

// ─── Topology, Watertightness & Vertex Welding ───────────────────────────────

#[test]
fn topology_detects_open_and_flipped_meshes() {
    let mesh = box_mesh([0.0; 3], [1.0; 3]);
    let rep = mesh.topology_report();
    assert!(rep.is_watertight());
    assert!((rep.signed_volume - 1.0).abs() < 1e-14);
    assert!((rep.surface_area - 6.0).abs() < 1e-14);

    // Drop 1 triangle -> 3 boundary edges
    let open = TriangleMesh::new(mesh.vertices().to_vec(), mesh.indices()[1..].to_vec());
    let open_rep = open.topology_report();
    assert!(!open_rep.is_watertight());
    assert_eq!(open_rep.boundary_edges, 3);
    assert_eq!(open_rep.non_manifold_edges, 0);

    // Flip 1 triangle -> 3 flipped edges
    let mut flipped_idx = mesh.indices().to_vec();
    flipped_idx[0].swap(1, 2);
    let flipped = TriangleMesh::new(mesh.vertices().to_vec(), flipped_idx);
    let flip_rep = flipped.topology_report();
    assert!(!flip_rep.is_watertight());
    assert_eq!(flip_rep.boundary_edges, 0);
    assert_eq!(flip_rep.flipped_edges, 3);
}

#[test]
fn vertex_welding_heals_small_jitter() {
    let mesh = box_mesh([0.0; 3], [2.0; 3]);
    let mut rng = Rng::new(0x1234_5678);
    let mut soup = Vec::with_capacity(mesh.triangle_count());
    for ti in 0..mesh.triangle_count() {
        let mut verts = mesh.triangle_vertices(ti);
        for v in &mut verts {
            for c in v.iter_mut() {
                *c += rng.uniform(-1e-8, 1e-8);
            }
        }
        soup.push(verts);
    }

    // Exact welding does not merge jittered vertices.
    let unwelded = TriangleMesh::from_triangles(&soup);
    assert!(!unwelded.is_watertight());

    // Tolerance welding merges them back into a watertight 8-vertex box.
    let welded = TriangleMesh::from_triangles_welded(&soup, 1e-6);
    assert_eq!(welded.vertex_count(), 8);
    assert!(welded.is_watertight());
}

// ─── BVH vs Brute-Force Equivalence ──────────────────────────────────────────

#[test]
fn bvh_matches_brute_force_on_all_four_shapes() {
    let meshes = [
        ("box", box_mesh([-1.0, -2.0, -0.5], [1.5, 0.5, 2.0])),
        ("sphere", icosphere_mesh([0.3, -0.2, 0.4], 1.1, 3)),
        ("cylinder", cylinder_mesh([-0.5, 0.25, 0.1], 0.7, 1.2, 48)),
        ("hopper", conical_hopper_mesh([0.1, -0.1], -0.4, 1.0, 0.2, 0.9, 48)),
    ];

    let mut rng = Rng::new(0xdead_beef_cafe_0001);
    for (name, mesh) in meshes {
        assert!(mesh.is_watertight(), "{name} mesh must be watertight");
        let sdf = MeshSdf::from_mesh(&mesh).unwrap();
        let b = sdf.bounds();
        let pad = 0.5 * b.diagonal();
        let lo = [b.min[0] - pad, b.min[1] - pad, b.min[2] - pad];
        let hi = [b.max[0] + pad, b.max[1] + pad, b.max[2] + pad];

        for i in 0..400 {
            let p = rng.point_in_box(lo, hi);
            let q_bvh = sdf.query(p);
            let q_bf = sdf.query_brute_force(p);
            assert!(
                (q_bvh.signed_distance - q_bf.signed_distance).abs() < 1e-13,
                "{name} sample {i}: BVH={} vs BF={}",
                q_bvh.signed_distance,
                q_bf.signed_distance
            );
            assert!(
                dist3(q_bvh.closest_point, q_bf.closest_point) < 1e-13,
                "{name} sample {i}: closest point mismatch"
            );
        }
    }
}

// ─── Analytical Watertight SDF Verification: BOX ─────────────────────────────

#[test]
fn analytical_sdf_accuracy_box_exact() {
    let bx = Box3::new([-1.0, -0.5, 0.25], [2.0, 1.5, 2.25]);
    let mesh = bx.to_mesh();
    let rep = mesh.topology_report();
    assert!(rep.is_watertight());
    assert!((rep.signed_volume - bx.volume()).abs() < 1e-13);
    assert!((rep.surface_area - bx.surface_area()).abs() < 1e-13);

    // Round-trip through ASCII STL (full f64 precision).
    let ascii = to_ascii_stl(&mesh, "box");
    let loaded = read_stl_bytes(ascii.as_bytes()).unwrap();
    let sdf = MeshSdf::from_mesh(&loaded).unwrap();

    // Curated stress points: interior, exterior, face centers, sharp edges,
    // sharp corners, diagonal outside corners, and near medial axis.
    let curated: Vec<Vec3> = vec![
        [0.5, 0.5, 1.25],      // center (interior)
        [0.5, 0.5, 2.25],      // on +Z face
        [2.0, 1.5, 2.25],      // on sharp corner
        [2.0, 0.5, 2.25],      // on sharp edge
        [3.0, 2.5, 3.25],      // outside corner Voronoi region
        [-2.0, 0.5, 3.25],     // outside edge Voronoi region
        [0.5, 0.5, 5.0],       // outside face Voronoi region
        [1.999, 1.499, 2.249], // just inside sharp corner
        [2.001, 1.501, 2.251], // just outside sharp corner
        [-0.999, 0.5, 0.251],  // just inside sharp edge
        [-1.001, 0.5, 0.249],  // just outside sharp edge
    ];

    let mut rng = Rng::new(0xB0C5_0001);
    let mut points = curated;
    for _ in 0..1000 {
        points.push(rng.point_in_box([-2.5, -2.0, -1.5], [3.5, 3.0, 4.0]));
    }

    let mut max_sdf_err = 0.0f64;
    let mut max_cp_err = 0.0f64;
    for &p in &points {
        let exact = bx.query(p);
        let got = sdf.query(p);
        let err = (got.signed_distance - exact.signed_distance).abs();
        max_sdf_err = max_sdf_err.max(err);
        if exact.signed_distance > 1e-12 {
            max_cp_err = max_cp_err.max(dist3(got.closest_point, exact.closest_point));
        }
        // Cross-check winding number sign away from the surface.
        if exact.signed_distance.abs() > 1e-9 {
            let wn = sdf.winding_number(p);
            let wn_inside = wn > 0.5;
            assert_eq!(
                wn_inside,
                exact.signed_distance < 0.0,
                "winding number mismatch at {p:?}: wn={wn}, exact={}",
                exact.signed_distance
            );
        }
    }

    assert!(
        max_sdf_err < 1e-13,
        "box max SDF error {max_sdf_err:.3e} exceeded 1e-13"
    );
    assert!(
        max_cp_err < 1e-13,
        "box max closest-point error {max_cp_err:.3e} exceeded 1e-13"
    );

    // Also verify binary STL round-trip accuracy (f32 vertex quantization).
    let bin = to_binary_stl(&mesh, "box_bin");
    let sdf_bin = MeshSdf::from_mesh(&read_stl_bytes(&bin).unwrap()).unwrap();
    for &p in &points[..100] {
        let err = (sdf_bin.signed_distance(p) - bx.signed_distance(p)).abs();
        assert!(err < 1e-6, "binary STL box SDF error {err:.3e} at {p:?}");
    }
}

// ─── Analytical Watertight SDF Verification: SPHERE ──────────────────────────

#[test]
fn analytical_sdf_accuracy_and_convergence_sphere() {
    let sphere = Sphere::new([0.2, -0.3, 0.5], 1.25);
    let mut rng = Rng::new(0x5F3E_0002);
    let points: Vec<Vec3> = (0..600)
        .map(|_| rng.point_in_box([-1.8, -2.3, -1.5], [2.2, 1.7, 2.5]))
        .collect();

    let mut max_errors = Vec::new();
    for subdiv in 1..=4 {
        let mesh = sphere.to_mesh(subdiv);
        let rep = mesh.topology_report();
        assert!(rep.is_watertight(), "icosphere subdiv={subdiv} must be watertight");
        assert!(rep.signed_volume > 0.0 && rep.signed_volume < sphere.volume());

        let sdf = MeshSdf::from_mesh(&mesh).unwrap();
        let mut max_err = 0.0f64;
        for &p in &points {
            let exact = sphere.signed_distance(p);
            let got = sdf.signed_distance(p);
            max_err = max_err.max((got - exact).abs());
        }
        max_errors.push(max_err);
    }

    // Verify 2nd-order O(h^2) geometric convergence (factor ~4 per subdivision).
    for k in 0..max_errors.len() - 1 {
        let ratio = max_errors[k] / max_errors[k + 1];
        assert!(
            ratio > 3.5,
            "sphere SDF convergence ratio from subdiv {} to {} was {ratio:.2} (errors: {max_errors:?})",
            k + 1,
            k + 2
        );
    }

    // At subdiv=4 (5,120 tris), max error must be < 2e-3 * R.
    assert!(
        *max_errors.last().unwrap() < 2e-3 * sphere.radius,
        "sphere subdiv=4 max error {:.3e} >= 2e-3 * R",
        max_errors.last().unwrap()
    );

    // Verify binary STL round-trip at subdiv=3.
    let bin = to_binary_stl(&sphere.to_mesh(3), "icosphere");
    let loaded = read_stl_bytes(&bin).unwrap();
    assert!(loaded.is_watertight());
    let sdf_bin = MeshSdf::from_mesh(&loaded).unwrap();
    for &p in &points[..100] {
        let exact = sphere.signed_distance(p);
        let got = sdf_bin.signed_distance(p);
        assert!((got - exact).abs() < 1e-2 * sphere.radius);
        if exact.abs() > 1e-2 * sphere.radius {
            assert_eq!(got < 0.0, exact < 0.0);
        }
    }
}

// ─── Analytical Watertight SDF Verification: CYLINDER ────────────────────────

#[test]
fn analytical_sdf_accuracy_and_convergence_cylinder() {
    let cyl = Cylinder::new([0.1, -0.2, 0.3], 0.8, 1.1);
    let mut rng = Rng::new(0xC11D_0003);
    let mut points: Vec<Vec3> = (0..600)
        .map(|_| rng.point_in_box([-1.5, -1.8, -1.6], [1.7, 1.4, 2.2]))
        .collect();
    // Add rim-adjacent and cap-interior points explicitly.
    points.push([0.1, -0.2, 0.3]);        // center
    points.push([0.1, -0.2, 1.4 + 0.2]);  // above top cap
    points.push([0.1, -0.2, -0.8 - 0.2]); // below bottom cap
    points.push([0.1 + 0.9, -0.2, 1.5]);  // outside top rim
    points.push([0.1 + 0.75, -0.2, 1.35]); // inside near top rim

    let mut max_errors = Vec::new();
    for &n_rad in &[16usize, 32, 64, 128] {
        let mesh = cyl.to_mesh(n_rad);
        let rep = mesh.topology_report();
        assert!(rep.is_watertight(), "cylinder n_rad={n_rad} must be watertight");
        let sdf = MeshSdf::from_mesh(&mesh).unwrap();

        let mut max_err = 0.0f64;
        for &p in &points {
            let exact = cyl.signed_distance(p);
            let got = sdf.signed_distance(p);
            max_err = max_err.max((got - exact).abs());
        }
        max_errors.push(max_err);

        // Flat cap interior is exact to machine precision at every resolution.
        for &cap_pt in &[
            [0.1, -0.2, 1.4 + 0.2],
            [0.1, -0.2, -0.8 - 0.2],
            [0.1, -0.2, 1.4 - 0.1],
        ] {
            let err = (sdf.signed_distance(cap_pt) - cyl.signed_distance(cap_pt)).abs();
            assert!(err < 1e-13, "cylinder cap interior error {err:.3e} at {cap_pt:?}");
        }
    }

    // Verify O(h^2) convergence as n_radial doubles.
    for k in 0..max_errors.len() - 1 {
        let ratio = max_errors[k] / max_errors[k + 1];
        assert!(
            ratio > 3.5,
            "cylinder convergence ratio was {ratio:.2} (errors: {max_errors:?})"
        );
    }
    assert!(
        *max_errors.last().unwrap() < 1e-3 * cyl.radius,
        "cylinder n_rad=128 max error {:.3e} >= 1e-3 * R",
        max_errors.last().unwrap()
    );
}

// ─── Analytical Watertight SDF Verification: CONICAL HOPPER ──────────────────

#[test]
fn analytical_sdf_accuracy_and_convergence_conical_hopper_frustum() {
    let hopper = ConicalHopper::new([-0.15, 0.25], 0.0, 1.2, 0.25, 0.85);
    let mut rng = Rng::new(0x40CC_0004);
    let mut points: Vec<Vec3> = (0..600)
        .map(|_| rng.point_in_box([-1.5, -1.2, -0.6], [1.2, 1.6, 1.8]))
        .collect();
    // Add axis, rim, and slanted-wall points.
    points.push([-0.15, 0.25, 0.6]);   // interior axis
    points.push([-0.15, 0.25, 1.5]);   // above top cap
    points.push([-0.15, 0.25, -0.3]);  // below bottom discharge cap
    points.push([-0.15 + 0.9, 0.25, 1.3]);  // outside top rim
    points.push([-0.15 + 0.3, 0.25, -0.05]); // outside bottom rim

    let mut max_errors = Vec::new();
    for &n_rad in &[16usize, 32, 64, 128] {
        let mesh = hopper.to_mesh(n_rad);
        let rep = mesh.topology_report();
        assert!(rep.is_watertight(), "hopper frustum n_rad={n_rad} must be watertight");
        let sdf = MeshSdf::from_mesh(&mesh).unwrap();

        let mut max_err = 0.0f64;
        for &p in &points {
            let exact = hopper.signed_distance(p);
            let got = sdf.signed_distance(p);
            max_err = max_err.max((got - exact).abs());
        }
        max_errors.push(max_err);

        // Flat top & bottom cap interiors are exact to machine precision.
        for &cap_pt in &[[-0.15, 0.25, 1.5], [-0.15, 0.25, -0.3]] {
            let err = (sdf.signed_distance(cap_pt) - hopper.signed_distance(cap_pt)).abs();
            assert!(err < 1e-13, "hopper cap interior error {err:.3e} at {cap_pt:?}");
        }
    }

    for k in 0..max_errors.len() - 1 {
        let ratio = max_errors[k] / max_errors[k + 1];
        assert!(
            ratio > 3.5,
            "hopper frustum convergence ratio was {ratio:.2} (errors: {max_errors:?})"
        );
    }
    assert!(
        *max_errors.last().unwrap() < 1e-3 * hopper.r_top,
        "hopper frustum n_rad=128 max error {:.3e} >= 1e-3 * r_top",
        max_errors.last().unwrap()
    );
}

#[test]
fn analytical_sdf_accuracy_conical_hopper_pointed_cone() {
    // Pointed cone (r_bottom = 0.0) exercises the sharp apex vertex pseudonormal.
    let cone = ConicalHopper::new([0.0, 0.0], -0.5, 0.7, 0.0, 0.6);
    let mesh = cone.to_mesh(128);
    let rep = mesh.topology_report();
    assert!(rep.is_watertight(), "pointed cone must be watertight");
    assert!((rep.signed_volume - cone.volume()).abs() / cone.volume() < 1e-3);

    let sdf = MeshSdf::from_mesh(&mesh).unwrap();
    let mut rng = Rng::new(0xC0AE_0005);
    let mut points: Vec<Vec3> = (0..500)
        .map(|_| rng.point_in_box([-1.1, -1.1, -1.0], [1.1, 1.1, 1.2]))
        .collect();
    // Explicitly test points right below/above the sharp apex.
    points.push([0.0, 0.0, -0.501]);
    points.push([0.0, 0.0, -0.499]);
    points.push([0.01, 0.0, -0.51]);

    let mut max_err = 0.0f64;
    for &p in &points {
        let exact = cone.signed_distance(p);
        let got = sdf.signed_distance(p);
        max_err = max_err.max((got - exact).abs());
    }
    assert!(
        max_err < 1e-3 * cone.r_top,
        "pointed cone max SDF error {max_err:.3e} >= 1e-3 * r_top"
    );
}

// ─── Batch API & Winding-Number Mode ─────────────────────────────────────────

#[test]
fn batch_queries_match_single_queries_bit_for_bit() {
    let mesh = icosphere_mesh([0.0; 3], 1.0, 2);
    let sdf = MeshSdf::from_mesh(&mesh).unwrap();
    let mut rng = Rng::new(0xBA7C_0006);
    let points: Vec<Vec3> = (0..256)
        .map(|_| rng.point_in_box([-2.0; 3], [2.0; 3]))
        .collect();

    let mut batch_q = vec![sdf.query([0.0; 3]); points.len()];
    let mut batch_d = vec![0.0; points.len()];
    sdf.query_batch(&points, &mut batch_q);
    sdf.signed_distance_batch(&points, &mut batch_d);

    for (i, &p) in points.iter().enumerate() {
        let single = sdf.query(p);
        assert_eq!(batch_q[i], single);
        assert_eq!(batch_d[i], single.signed_distance);
    }
}

#[test]
fn winding_number_sign_mode_matches_pseudonormal_on_watertight_mesh() {
    let mesh = conical_hopper_mesh([0.0, 0.0], 0.0, 1.0, 0.2, 0.6, 32);
    let sdf_pseudo = MeshSdf::from_mesh(&mesh).unwrap();
    let sdf_wn = sdf_pseudo.clone().with_sign_method(SignMethod::WindingNumber);

    let mut rng = Rng::new(0x1111_2222);
    for _ in 0..200 {
        let p = rng.point_in_box([-1.0, -1.0, -0.5], [1.0, 1.0, 1.5]);
        let d_p = sdf_pseudo.signed_distance(p);
        let d_w = sdf_wn.signed_distance(p);
        assert!(
            (d_p - d_w).abs() < 1e-13,
            "pseudonormal ({d_p}) != winding number ({d_w}) at {p:?}"
        );
    }
}

#[test]
fn cylinder_and_hopper_surface_area_converge() {
    // For an inscribed n-gon, relative area/volume error is (2*pi/n)^2 / 6.
    // At n = 512, this is ~2.51e-5 < 1e-4.
    let cyl = Cylinder::new([0.0; 3], 1.0, 2.0);
    let rep = cylinder_mesh([0.0; 3], 1.0, 2.0, 512).topology_report();
    assert!((rep.surface_area - cyl.surface_area()).abs() / cyl.surface_area() < 1e-4);
    assert!((rep.signed_volume - cyl.volume()).abs() / cyl.volume() < 1e-4);

    let hop = ConicalHopper::new([0.0, 0.0], 0.0, 1.5, 0.3, 1.0);
    let rep_h = hop.to_mesh(512).topology_report();
    assert!((rep_h.surface_area - hop.surface_area()).abs() / hop.surface_area() < 1e-4);
    assert!((rep_h.signed_volume - hop.volume()).abs() / hop.volume() < 1e-4);
}
