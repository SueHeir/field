//! Indexed triangle mesh, vertex welding, watertightness diagnostics, and
//! angle-weighted pseudonormals.
//!
//! Storing meshes in indexed form `(vertices, indices)` rather than raw
//! triangle soup enables two things that matter for accurate SDF evaluation:
//!
//! 1. **Watertightness & orientation checks** ([`TriangleMesh::topology_report`]):
//!    detects open boundary edges, non-manifold edges, inverted winding, and
//!    degenerate triangles before a simulation relies on the SDF.
//! 2. **Angle-weighted pseudonormals** (Bærentzen & Aanæs 2005, *Signed
//!    Distance Computation Using the Angle Weighted Pseudonormal*, IEEE TVCG
//!    11(3):243–253): provably exact inside/outside sign determination at every
//!    face, sharp edge, and vertex of a closed, orientable 2-manifold mesh.

use std::collections::HashMap;

use crate::vec3::{add, cross, dot, norm, norm_sq, scale, sub, try_normalize, Aabb, Vec3};

/// Summary of mesh topology and geometric integrity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopologyReport {
    /// Number of unique vertices.
    pub vertex_count: usize,
    /// Number of triangles.
    pub triangle_count: usize,
    /// Number of degenerate (zero-area) triangles.
    pub degenerate_triangles: usize,
    /// Number of undirected edges referenced by only 1 triangle (open boundary).
    pub boundary_edges: usize,
    /// Number of undirected edges referenced by 3 or more triangles.
    pub non_manifold_edges: usize,
    /// Number of 2-manifold edges whose two incident triangles share the same
    /// directed half-edge orientation (inconsistent winding).
    pub flipped_edges: usize,
    /// Total surface area of all triangles.
    pub surface_area: f64,
    /// Signed enclosed volume (positive for outward CCW winding on a closed mesh).
    pub signed_volume: f64,
}

impl TopologyReport {
    /// Returns `true` if the mesh is a closed, consistently oriented 2-manifold
    /// with at least one triangle and no degenerate triangles.
    #[inline]
    pub fn is_watertight(&self) -> bool {
        self.triangle_count > 0
            && self.degenerate_triangles == 0
            && self.boundary_edges == 0
            && self.non_manifold_edges == 0
            && self.flipped_edges == 0
    }
}

/// An indexed 3D triangle mesh with outward counter-clockwise (CCW) winding.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMesh {
    vertices: Vec<Vec3>,
    indices: Vec<[usize; 3]>,
}

/// Canonical bit representation of a `Vec3` with `-0.0` normalized to `+0.0`.
#[inline]
fn canonical_bits(v: Vec3) -> [u64; 3] {
    [
        if v[0] == 0.0 { 0.0f64.to_bits() } else { v[0].to_bits() },
        if v[1] == 0.0 { 0.0f64.to_bits() } else { v[1].to_bits() },
        if v[2] == 0.0 { 0.0f64.to_bits() } else { v[2].to_bits() },
    ]
}

impl TriangleMesh {
    /// Construct an indexed mesh directly from vertex positions and triangle
    /// index triples.
    ///
    /// # Panics
    /// Panics if any triangle index is out of bounds for `vertices`.
    pub fn new(vertices: Vec<Vec3>, indices: Vec<[usize; 3]>) -> Self {
        let n = vertices.len();
        for (ti, tri) in indices.iter().enumerate() {
            assert!(
                tri[0] < n && tri[1] < n && tri[2] < n,
                "triangle {ti} index {tri:?} out of bounds for {n} vertices"
            );
        }
        Self { vertices, indices }
    }

    /// Construct an indexed mesh from a triangle soup by welding bit-identical
    /// vertices (after normalizing `-0.0` to `+0.0`).
    ///
    /// This is fast ($O(N)$) and preserves exact binary-STL shared vertices.
    pub fn from_triangles(triangles: &[[Vec3; 3]]) -> Self {
        let mut vertices = Vec::with_capacity(triangles.len());
        let mut map: HashMap<[u64; 3], usize> = HashMap::with_capacity(triangles.len());
        let mut indices = Vec::with_capacity(triangles.len());

        for tri in triangles {
            let mut idx = [0usize; 3];
            for (k, &v) in tri.iter().enumerate() {
                let key = canonical_bits(v);
                let id = *map.entry(key).or_insert_with(|| {
                    let id = vertices.len();
                    vertices.push(v);
                    id
                });
                idx[k] = id;
            }
            indices.push(idx);
        }

        Self { vertices, indices }
    }

    /// Construct an indexed mesh from a triangle soup, welding vertices within
    /// Euclidean distance `tolerance`.
    ///
    /// When `tolerance <= 0.0`, this delegates to [`Self::from_triangles`].
    /// Otherwise, a uniform spatial hash grid of cell size `tolerance` is
    /// queried across all 27 neighboring cells so vertices straddling a grid
    /// boundary are still merged deterministically.
    pub fn from_triangles_welded(triangles: &[[Vec3; 3]], tolerance: f64) -> Self {
        if tolerance <= 0.0 || !tolerance.is_finite() {
            return Self::from_triangles(triangles);
        }

        let inv_tol = 1.0 / tolerance;
        let tol_sq = tolerance * tolerance;
        let mut vertices: Vec<Vec3> = Vec::with_capacity(triangles.len());
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::with_capacity(triangles.len());
        let mut indices = Vec::with_capacity(triangles.len());

        for tri in triangles {
            let mut idx = [0usize; 3];
            for (k, &v) in tri.iter().enumerate() {
                let cell = [
                    (v[0] * inv_tol).floor() as i64,
                    (v[1] * inv_tol).floor() as i64,
                    (v[2] * inv_tol).floor() as i64,
                ];

                let mut found: Option<usize> = None;
                'search: for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let neighbor = [cell[0] + dx, cell[1] + dy, cell[2] + dz];
                            if let Some(bucket) = grid.get(&neighbor) {
                                for &cand in bucket {
                                    let d = sub(vertices[cand], v);
                                    if norm_sq(d) <= tol_sq {
                                        found = Some(cand);
                                        break 'search;
                                    }
                                }
                            }
                        }
                    }
                }

                let id = match found {
                    Some(existing) => existing,
                    None => {
                        let id = vertices.len();
                        vertices.push(v);
                        grid.entry(cell).or_default().push(id);
                        id
                    }
                };
                idx[k] = id;
            }
            indices.push(idx);
        }

        Self { vertices, indices }
    }

    /// Borrow the vertex coordinate array.
    #[inline]
    pub fn vertices(&self) -> &[Vec3] {
        &self.vertices
    }

    /// Borrow the triangle index array.
    #[inline]
    pub fn indices(&self) -> &[[usize; 3]] {
        &self.indices
    }

    /// Number of vertices.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of triangles.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    /// Return the three vertex positions `[v0, v1, v2]` of triangle `tri_idx`.
    #[inline]
    pub fn triangle_vertices(&self, tri_idx: usize) -> [Vec3; 3] {
        let [i0, i1, i2] = self.indices[tri_idx];
        [self.vertices[i0], self.vertices[i1], self.vertices[i2]]
    }

    /// Tight axis-aligned bounding box of all vertices.
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        for &v in &self.vertices {
            b.expand_point(v);
        }
        b
    }

    /// Unit geometric face normal of triangle `tri_idx`, or `None` if degenerate.
    #[inline]
    pub fn face_normal(&self, tri_idx: usize) -> Option<Vec3> {
        let [a, b, c] = self.triangle_vertices(tri_idx);
        try_normalize(cross(sub(b, a), sub(c, a)))
    }

    /// Reverse the winding of every triangle (flipping inside and outside).
    pub fn flip_winding(&mut self) {
        for tri in &mut self.indices {
            tri.swap(1, 2);
        }
    }

    /// Translate every vertex by `offset`.
    pub fn translate(&mut self, offset: Vec3) {
        for v in &mut self.vertices {
            *v = add(*v, offset);
        }
    }

    /// Scale every vertex uniformly about the origin by `factor`.
    ///
    /// If `factor < 0.0`, triangle winding is automatically flipped to preserve
    /// outward orientation.
    pub fn scale(&mut self, factor: f64) {
        for v in &mut self.vertices {
            *v = scale(*v, factor);
        }
        if factor < 0.0 {
            self.flip_winding();
        }
    }

    /// Compute watertightness, manifoldness, surface area, and signed volume.
    pub fn topology_report(&self) -> TopologyReport {
        // Track undirected edge -> (forward_count, reverse_count) where forward
        // means directed edge (lo -> hi) with lo < hi.
        let mut edges: HashMap<(usize, usize), (usize, usize)> =
            HashMap::with_capacity(self.indices.len() * 3 / 2);

        let mut degenerate_triangles = 0usize;
        let mut surface_area = 0.0f64;
        let mut signed_volume_6 = 0.0f64;

        for &[i0, i1, i2] in &self.indices {
            let a = self.vertices[i0];
            let b = self.vertices[i1];
            let c = self.vertices[i2];

            let c_ab_ac = cross(sub(b, a), sub(c, a));
            let mut twice_area = norm(c_ab_ac);
            if twice_area.is_infinite() {
                // Squaring finite cross-product components can overflow.
                let [x, y, z] = c_ab_ac;
                twice_area = x.hypot(y).hypot(z);
            }
            if twice_area <= 1e-24 || i0 == i1 || i1 == i2 || i2 == i0 {
                degenerate_triangles += 1;
            }
            surface_area += 0.5 * twice_area;
            signed_volume_6 += dot(a, cross(b, c));

            for &(u, v) in &[(i0, i1), (i1, i2), (i2, i0)] {
                let (key, forward) = if u < v { ((u, v), true) } else { ((v, u), false) };
                let entry = edges.entry(key).or_insert((0, 0));
                if forward {
                    entry.0 += 1;
                } else {
                    entry.1 += 1;
                }
            }
        }

        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut flipped_edges = 0usize;

        for &(fwd, rev) in edges.values() {
            let total = fwd + rev;
            if total == 1 {
                boundary_edges += 1;
            } else if total > 2 {
                non_manifold_edges += 1;
            } else if fwd != 1 || rev != 1 {
                // total == 2, but both half-edges point the same way.
                flipped_edges += 1;
            }
        }

        TopologyReport {
            vertex_count: self.vertices.len(),
            triangle_count: self.indices.len(),
            degenerate_triangles,
            boundary_edges,
            non_manifold_edges,
            flipped_edges,
            surface_area,
            signed_volume: signed_volume_6 / 6.0,
        }
    }

    /// Convenience predicate returning `self.topology_report().is_watertight()`.
    #[inline]
    pub fn is_watertight(&self) -> bool {
        self.topology_report().is_watertight()
    }

    /// Precompute per-triangle angle-weighted pseudonormals for face, three
    /// edges, and three vertices (Bærentzen & Aanæs 2005).
    ///
    /// Storing the 7 unit pseudonormals directly per triangle allows $O(1)$
    /// cache-local sign determination during BVH traversal with zero hash
    /// lookups.
    pub(crate) fn compute_triangle_pseudonormals(&self) -> Vec<TrianglePseudonormals> {
        let nv = self.vertices.len();
        let nt = self.indices.len();

        let mut face_normals = vec![[0.0; 3]; nt];
        let mut vertex_accum = vec![[0.0; 3]; nv];
        let mut edge_accum: HashMap<(usize, usize), Vec3> = HashMap::with_capacity(nt * 3 / 2);

        for (ti, &[i0, i1, i2]) in self.indices.iter().enumerate() {
            let a = self.vertices[i0];
            let b = self.vertices[i1];
            let c = self.vertices[i2];

            let Some(fnorm) = try_normalize(cross(sub(b, a), sub(c, a))) else {
                continue;
            };
            face_normals[ti] = fnorm;

            // Interior angles at vertices 0, 1, 2.
            let e01 = sub(b, a);
            let e02 = sub(c, a);
            let e12 = sub(c, b);

            let ang0 = angle_between(e01, e02);
            let ang1 = angle_between(scale(e01, -1.0), e12);
            let ang2 = angle_between(scale(e02, -1.0), scale(e12, -1.0));

            vertex_accum[i0] = add(vertex_accum[i0], scale(fnorm, ang0));
            vertex_accum[i1] = add(vertex_accum[i1], scale(fnorm, ang1));
            vertex_accum[i2] = add(vertex_accum[i2], scale(fnorm, ang2));

            for &(u, v) in &[(i0, i1), (i1, i2), (i2, i0)] {
                let key = if u < v { (u, v) } else { (v, u) };
                let entry = edge_accum.entry(key).or_insert([0.0; 3]);
                *entry = add(*entry, fnorm);
            }
        }

        let vertex_normals: Vec<Vec3> = vertex_accum
            .into_iter()
            .map(|n| try_normalize(n).unwrap_or([0.0, 0.0, 1.0]))
            .collect();

        let mut out = Vec::with_capacity(nt);
        for (ti, &[i0, i1, i2]) in self.indices.iter().enumerate() {
            let fn_ = face_normals[ti];
            let fallback = if norm_sq(fn_) > 0.0 {
                fn_
            } else {
                [0.0, 0.0, 1.0]
            };

            let edge_normal = |u: usize, v: usize| -> Vec3 {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_accum
                    .get(&key)
                    .and_then(|&n| try_normalize(n))
                    .unwrap_or(fallback)
            };

            out.push(TrianglePseudonormals {
                face: fallback,
                edges: [
                    edge_normal(i0, i1),
                    edge_normal(i1, i2),
                    edge_normal(i2, i0),
                ],
                vertices: [vertex_normals[i0], vertex_normals[i1], vertex_normals[i2]],
            });
        }

        out
    }
}

/// Angle-weighted pseudonormals associated with a single triangle's 7 Voronoi
/// features (face, 3 edges, 3 vertices).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TrianglePseudonormals {
    pub face: Vec3,
    /// `[edge 0-1, edge 1-2, edge 2-0]`.
    pub edges: [Vec3; 3],
    /// `[vertex 0, vertex 1, vertex 2]`.
    pub vertices: [Vec3; 3],
}

/// Interior angle in `[0, π]` between vectors `u` and `v`.
#[inline]
fn angle_between(u: Vec3, v: Vec3) -> f64 {
    let nu = norm(u);
    let nv = norm(v);
    if nu <= 1e-30 || nv <= 1e-30 {
        return 0.0;
    }
    let cos_theta = (dot(u, v) / (nu * nv)).clamp(-1.0, 1.0);
    cos_theta.acos()
}

#[cfg(test)]
mod fleet_regression {
    use super::TriangleMesh;

    #[test]
    fn large_right_triangle_has_finite_area() {
        let leg = 1e80;
        let mesh = TriangleMesh::new(
            vec![[0.0; 3], [leg, 0.0, 0.0], [0.0, leg, 0.0]],
            vec![[0, 1, 2]],
        );
        let report = mesh.topology_report();
        assert_eq!(report.surface_area, (0.5 * leg) * leg);
        assert_eq!(report.degenerate_triangles, 0);
    }

    #[test]
    fn ordinary_right_triangle_has_area_six() {
        let mesh = TriangleMesh::new(
            vec![[0.0; 3], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
            vec![[0, 1, 2]],
        );
        let report = mesh.topology_report();
        assert_eq!(report.surface_area, 6.0);
        assert_eq!(report.degenerate_triangles, 0);
    }

    #[test]
    fn tilted_triangle_area_survives_sum_of_squares_overflow() {
        // 33² + 56² = 65². Each squared cross component fits, but
        // their sum is 65² * 2^1012, just beyond the f64 range.
        let s = 2.0_f64.powi(253);
        let mesh = TriangleMesh::new(
            vec![[0.0; 3], [s, 0.0, 0.0], [0.0, 33.0 * s, 56.0 * s]],
            vec![[0, 1, 2]],
        );
        let report = mesh.topology_report();
        assert_eq!(report.surface_area, 0.5 * s * (65.0 * s));
        assert_eq!(report.degenerate_triangles, 0);
    }
}
