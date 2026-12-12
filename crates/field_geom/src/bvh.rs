//! Flat-array SAH AABB BVH, exact point-to-triangle closest-point query, and
//! watertight signed-distance-field (SDF) evaluator.
//!
//! # Sign convention
//! Throughout `field_geom` (matching `cfd_ibm::Body`, `dirt_wall`, and
//! `soil_sph`):
//! - **Negative** (`< 0`): inside the solid body.
//! - **Zero** (`== 0`): on the surface.
//! - **Positive** (`> 0`): outside the solid body (in the fluid / free space).
//!
//! # Algorithms
//! - **Closest point on triangle**: Ericson, *Real-Time Collision Detection*
//!   (2005), §5.1.5 Voronoi feature-region projection, returning exact
//!   barycentric coordinates and the active Voronoi feature (`Face`, `Edge*`,
//!   or `Vertex*`).
//! - **BVH**: Flat-array binary AABB tree built with binned Surface Area
//!   Heuristic (SAH, 12 bins across all 3 axes) and queried via ordered
//!   depth-first traversal on a fixed-size stack (zero heap allocations per
//!   query).
//! - **Inside/outside sign**:
//!   - [`SignMethod::Pseudonormal`] (default, exact for watertight orientable
//!     meshes): angle-weighted pseudonormals (Bærentzen & Aanæs 2005, IEEE
//!     TVCG 11(3):243–253) — $O(1)$ once the closest point is known, with no
//!     ray-casting artifacts on sharp edges or vertices.
//!   - [`SignMethod::WindingNumber`]: exact generalized winding number via
//!     solid angles (Van Oosterom & Strackee 1983; Jacobson et al. 2013) —
//!     robust even on open or slightly non-watertight meshes.

use std::fmt;

use crate::mesh::{TopologyReport, TriangleMesh, TrianglePseudonormals};
use crate::vec3::{add, cross, dist_sq, dot, norm, scale, sub, try_normalize, Aabb, Vec3};

const MAX_LEAF_TRIANGLES: usize = 4;
const SAH_BINS: usize = 12;
const MAX_BVH_DEPTH: usize = 60;

/// Voronoi feature of a triangle where a closest point lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriangleFeature {
    /// Closest point is vertex `a` (index 0).
    Vertex0,
    /// Closest point is vertex `b` (index 1).
    Vertex1,
    /// Closest point is vertex `c` (index 2).
    Vertex2,
    /// Closest point lies on the open edge `a -> b`.
    Edge01,
    /// Closest point lies on the open edge `b -> c`.
    Edge12,
    /// Closest point lies on the open edge `c -> a`.
    Edge20,
    /// Closest point lies in the interior of the triangle face.
    Face,
}

/// Result of projecting a 3D point onto a single triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleProjection {
    /// Closest point on the triangle.
    pub point: Vec3,
    /// Squared Euclidean distance from the query point to `point`.
    pub dist_sq: f64,
    /// Barycentric coordinates `[u, v, w]` such that `point = u*a + v*b + w*c`.
    pub barycentric: [f64; 3],
    /// Voronoi feature that achieved the minimum distance.
    pub feature: TriangleFeature,
}

/// Exact closest point on triangle `(a, b, c)` to query point `p`
/// (Ericson 2005, §5.1.5).
#[inline]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> TriangleProjection {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return TriangleProjection {
            point: a,
            dist_sq: dist_sq(p, a),
            barycentric: [1.0, 0.0, 0.0],
            feature: TriangleFeature::Vertex0,
        };
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return TriangleProjection {
            point: b,
            dist_sq: dist_sq(p, b),
            barycentric: [0.0, 1.0, 0.0],
            feature: TriangleFeature::Vertex1,
        };
    }

    // Compute signed subareas directly: on thin triangles the products
    // of dot products can round to equality even for an interior point.
    let normal = cross(ab, ac);
    let vc = dot(normal, cross(ab, ap));
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom > 0.0 { d1 / denom } else { 0.0 };
        let pt = add(a, scale(ab, v));
        return TriangleProjection {
            point: pt,
            dist_sq: dist_sq(p, pt),
            barycentric: [1.0 - v, v, 0.0],
            feature: TriangleFeature::Edge01,
        };
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return TriangleProjection {
            point: c,
            dist_sq: dist_sq(p, c),
            barycentric: [0.0, 0.0, 1.0],
            feature: TriangleFeature::Vertex2,
        };
    }

    let vb = dot(normal, cross(ap, ac));
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom > 0.0 { d2 / denom } else { 0.0 };
        let pt = add(a, scale(ac, w));
        return TriangleProjection {
            point: pt,
            dist_sq: dist_sq(p, pt),
            barycentric: [1.0 - w, 0.0, w],
            feature: TriangleFeature::Edge20,
        };
    }

    let va = dot(normal, cross(sub(c, b), bp));
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let num = d4 - d3;
        let denom = num + (d5 - d6);
        let w = if denom > 0.0 { num / denom } else { 0.0 };
        let pt = add(b, scale(sub(c, b), w));
        return TriangleProjection {
            point: pt,
            dist_sq: dist_sq(p, pt),
            barycentric: [0.0, 1.0 - w, w],
            feature: TriangleFeature::Edge12,
        };
    }

    let sum = va + vb + vc;
    if sum <= 0.0 {
        // Degenerate triangle fallback: closest of the three vertices.
        let da = dist_sq(p, a);
        let db = dist_sq(p, b);
        let dc = dist_sq(p, c);
        if da <= db && da <= dc {
            return TriangleProjection {
                point: a,
                dist_sq: da,
                barycentric: [1.0, 0.0, 0.0],
                feature: TriangleFeature::Vertex0,
            };
        } else if db <= dc {
            return TriangleProjection {
                point: b,
                dist_sq: db,
                barycentric: [0.0, 1.0, 0.0],
                feature: TriangleFeature::Vertex1,
            };
        } else {
            return TriangleProjection {
                point: c,
                dist_sq: dc,
                barycentric: [0.0, 0.0, 1.0],
                feature: TriangleFeature::Vertex2,
            };
        }
    }

    let inv = 1.0 / sum;
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0 - v - w;
    let pt = add(a, add(scale(ab, v), scale(ac, w)));
    TriangleProjection {
        point: pt,
        dist_sq: dist_sq(p, pt),
        barycentric: [u, v, w],
        feature: TriangleFeature::Face,
    }
}

/// Signed solid angle subtended by triangle `(a, b, c)` as seen from `p`
/// (Van Oosterom & Strackee 1983).
#[inline]
pub fn triangle_solid_angle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let va = sub(a, p);
    let vb = sub(b, p);
    let vc = sub(c, p);

    let la = norm(va);
    let lb = norm(vb);
    let lc = norm(vc);
    if la <= 1e-30 || lb <= 1e-30 || lc <= 1e-30 {
        return 0.0;
    }

    let num = dot(va, cross(vb, vc));
    let den = la * lb * lc + dot(va, vb) * lc + dot(vb, vc) * la + dot(vc, va) * lb;
    2.0 * num.atan2(den)
}

/// Method used to classify a query point as inside (`< 0`) or outside (`> 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SignMethod {
    /// Angle-weighted pseudonormal at the closest Voronoi feature (Bærentzen &
    /// Aanæs 2005). Exact and $O(1)$ after the BVH closest-point query on any
    /// watertight orientable mesh.
    #[default]
    Pseudonormal,
    /// Generalized winding number via exact solid-angle summation
    /// (Jacobson et al. 2013). $O(N)$ per query, robust on non-watertight
    /// meshes (inside iff `winding_number > 0.5`).
    WindingNumber,
}

/// Error returned when constructing a [`MeshSdf`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshSdfError {
    /// The input mesh contains zero triangles.
    EmptyMesh,
}

impl fmt::Display for MeshSdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeshSdfError::EmptyMesh => write!(f, "cannot build MeshSdf from an empty triangle mesh"),
        }
    }
}

impl std::error::Error for MeshSdfError {}

/// Result of an unsigned closest-point query on a triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClosestPoint {
    /// Nearest point on the mesh surface.
    pub point: Vec3,
    /// Unsigned Euclidean distance `|p - point|`.
    pub distance: f64,
    /// Original triangle index in the source [`TriangleMesh`].
    pub triangle_index: usize,
    /// Barycentric coordinates `[u, v, w]` on that triangle.
    pub barycentric: [f64; 3],
    /// Voronoi feature on that triangle.
    pub feature: TriangleFeature,
}

/// Result of a signed-distance-field query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfQuery {
    /// Signed distance to the surface (`< 0` inside, `0` on surface, `> 0` outside).
    pub signed_distance: f64,
    /// Nearest point on the surface.
    pub closest_point: Vec3,
    /// Outward unit normal `∇φ(p)` (falling back to the surface pseudonormal
    /// when `|signed_distance| <= 1e-12`).
    pub normal: Vec3,
    /// Original triangle index in the source [`TriangleMesh`] (or `0` for
    /// analytic primitives).
    pub triangle_index: usize,
    /// Barycentric coordinates on that triangle (or `[0.0; 3]` for analytic
    /// primitives).
    pub barycentric: [f64; 3],
}

/// Common signed-distance-field contract implemented by both [`MeshSdf`] and
/// the analytic primitives in [`crate::primitives`].
///
/// Matches the sign convention of `cfd_ibm::Body`, `dirt_wall`, and `soil_sph`
/// (negative inside, positive outside) so downstream physics crates can accept
/// either STL meshes or analytic bodies through a single trait.
pub trait SignedDistanceField: Sync {
    /// Signed distance to the surface at `p` (negative inside, positive outside).
    fn signed_distance(&self, p: Vec3) -> f64;

    /// Full SDF query returning signed distance, closest point, and outward
    /// unit normal.
    fn query(&self, p: Vec3) -> SdfQuery;

    /// Outward unit surface normal at `p`.
    #[inline]
    fn normal(&self, p: Vec3) -> Vec3 {
        self.query(p).normal
    }

    /// Nearest point on the surface to `p`.
    #[inline]
    fn closest_point(&self, p: Vec3) -> Vec3 {
        self.query(p).closest_point
    }

    /// Returns `true` if `p` is inside or on the surface (`signed_distance(p) <= 0.0`).
    #[inline]
    fn contains(&self, p: Vec3) -> bool {
        self.signed_distance(p) <= 0.0
    }

    /// Tight axis-aligned bounding box enclosing the solid.
    fn bounds(&self) -> Aabb;
}

/// Flat-array BVH node.
///
/// - Internal node: `count == 0`, children are `nodes[left_or_first]` and
///   `nodes[left_or_first + 1]`.
/// - Leaf node: `count > 0`, triangles are
///   `tris[left_or_first .. left_or_first + count]`.
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    left_or_first: u32,
    count: u32,
}

/// Cache-local triangle record stored in BVH leaf order.
#[derive(Debug, Clone, Copy)]
struct BvhTriangle {
    verts: [Vec3; 3],
    pseudonormals: TrianglePseudonormals,
    original_index: usize,
}

/// BVH-accelerated signed-distance-field and closest-point evaluator for a
/// [`TriangleMesh`].
#[derive(Debug, Clone)]
pub struct MeshSdf {
    nodes: Vec<BvhNode>,
    tris: Vec<BvhTriangle>,
    sign_method: SignMethod,
    topology: TopologyReport,
}

impl MeshSdf {
    /// Build a BVH-accelerated SDF evaluator from a [`TriangleMesh`] using
    /// angle-weighted pseudonormals ([`SignMethod::Pseudonormal`]).
    pub fn from_mesh(mesh: &TriangleMesh) -> Result<Self, MeshSdfError> {
        Self::from_mesh_with_sign_method(mesh, SignMethod::Pseudonormal)
    }

    /// Build a BVH-accelerated SDF evaluator with an explicit [`SignMethod`].
    pub fn from_mesh_with_sign_method(
        mesh: &TriangleMesh,
        sign_method: SignMethod,
    ) -> Result<Self, MeshSdfError> {
        let nt = mesh.triangle_count();
        if nt == 0 {
            return Err(MeshSdfError::EmptyMesh);
        }

        let topology = mesh.topology_report();
        let pseudos = mesh.compute_triangle_pseudonormals();

        let mut prims: Vec<BuildPrim> = (0..nt)
            .map(|ti| {
                let verts = mesh.triangle_vertices(ti);
                let bounds = Aabb::from_triangle(verts[0], verts[1], verts[2]);
                let centroid = [
                    (verts[0][0] + verts[1][0] + verts[2][0]) / 3.0,
                    (verts[0][1] + verts[1][1] + verts[2][1]) / 3.0,
                    (verts[0][2] + verts[1][2] + verts[2][2]) / 3.0,
                ];
                BuildPrim {
                    tri: BvhTriangle {
                        verts,
                        pseudonormals: pseudos[ti],
                        original_index: ti,
                    },
                    bounds,
                    centroid,
                }
            })
            .collect();

        let mut nodes = Vec::with_capacity(2 * nt);
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            left_or_first: 0,
            count: 0,
        });
        build_node(&mut nodes, &mut prims, 0, 0, nt, 0);

        let tris = prims.into_iter().map(|p| p.tri).collect();

        Ok(Self {
            nodes,
            tris,
            sign_method,
            topology,
        })
    }

    /// Return the configured [`SignMethod`].
    #[inline]
    pub fn sign_method(&self) -> SignMethod {
        self.sign_method
    }

    /// Return a copy of this evaluator with a different [`SignMethod`] without
    /// rebuilding the BVH.
    #[inline]
    pub fn with_sign_method(mut self, method: SignMethod) -> Self {
        self.sign_method = method;
        self
    }

    /// Cached [`TopologyReport`] of the source mesh.
    #[inline]
    pub fn topology(&self) -> TopologyReport {
        self.topology
    }

    /// Number of triangles indexed by the BVH.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Number of BVH nodes (internal + leaf).
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Tight bounding box of the entire mesh (root BVH node bounds).
    #[inline]
    pub fn bounds(&self) -> Aabb {
        self.nodes[0].bounds
    }

    /// Allocation-free BVH closest-point query.
    pub fn closest_point_info(&self, p: Vec3) -> ClosestPoint {
        let (proj, leaf_tri_idx) = self.find_closest_bvh(p);
        let tri = &self.tris[leaf_tri_idx];
        ClosestPoint {
            point: proj.point,
            distance: proj.dist_sq.sqrt(),
            triangle_index: tri.original_index,
            barycentric: proj.barycentric,
            feature: proj.feature,
        }
    }

    /// Exact generalized winding number $W(p) = \frac{1}{4\pi}\sum_t \Omega_t(p)$
    /// computed over all triangles.
    ///
    /// For a closed outward-oriented watertight mesh, $W(p) = 1$ strictly
    /// inside and $W(p) = 0$ strictly outside.
    pub fn winding_number(&self, p: Vec3) -> f64 {
        let mut total_omega = 0.0f64;
        for tri in &self.tris {
            total_omega += triangle_solid_angle(p, tri.verts[0], tri.verts[1], tri.verts[2]);
        }
        total_omega / (4.0 * std::f64::consts::PI)
    }

    /// Full signed-distance query using the BVH (allocation-free).
    pub fn query(&self, p: Vec3) -> SdfQuery {
        let (proj, leaf_tri_idx) = self.find_closest_bvh(p);
        self.finalize_query(p, proj, leaf_tri_idx)
    }

    /// Signed distance at `p` (negative inside, positive outside).
    #[inline]
    pub fn signed_distance(&self, p: Vec3) -> f64 {
        self.query(p).signed_distance
    }

    /// Allocation-free brute-force $O(N)$ SDF query over all triangles.
    ///
    /// Primarily useful as a reference oracle to verify BVH pruning accuracy.
    pub fn query_brute_force(&self, p: Vec3) -> SdfQuery {
        let mut best_proj = TriangleProjection {
            point: [0.0; 3],
            dist_sq: f64::INFINITY,
            barycentric: [0.0; 3],
            feature: TriangleFeature::Face,
        };
        let mut best_idx = 0usize;

        for (i, tri) in self.tris.iter().enumerate() {
            let proj = closest_point_on_triangle(p, tri.verts[0], tri.verts[1], tri.verts[2]);
            if proj.dist_sq < best_proj.dist_sq {
                best_proj = proj;
                best_idx = i;
            }
        }

        self.finalize_query(p, best_proj, best_idx)
    }

    /// Evaluate full SDF queries for a slice of points into a pre-allocated
    /// output slice (zero allocations).
    ///
    /// # Panics
    /// Panics if `points.len() != out.len()`.
    pub fn query_batch(&self, points: &[Vec3], out: &mut [SdfQuery]) {
        assert_eq!(
            points.len(),
            out.len(),
            "query_batch: points.len() ({}) != out.len() ({})",
            points.len(),
            out.len()
        );
        for (p, dst) in points.iter().zip(out.iter_mut()) {
            *dst = self.query(*p);
        }
    }

    /// Evaluate scalar signed distances for a slice of points into a
    /// pre-allocated output slice (zero allocations).
    ///
    /// # Panics
    /// Panics if `points.len() != out.len()`.
    pub fn signed_distance_batch(&self, points: &[Vec3], out: &mut [f64]) {
        assert_eq!(
            points.len(),
            out.len(),
            "signed_distance_batch: points.len() ({}) != out.len() ({})",
            points.len(),
            out.len()
        );
        for (p, dst) in points.iter().zip(out.iter_mut()) {
            *dst = self.signed_distance(*p);
        }
    }

    /// Ordered depth-first BVH traversal with a fixed-size stack (zero heap
    /// allocations).
    fn find_closest_bvh(&self, p: Vec3) -> (TriangleProjection, usize) {
        let mut best_proj = TriangleProjection {
            point: [0.0; 3],
            dist_sq: f64::INFINITY,
            barycentric: [0.0; 3],
            feature: TriangleFeature::Face,
        };
        let mut best_idx = 0usize;

        // Fixed-size stack of (node_index, min_aabb_dist_sq).
        let mut stack: [(u32, f64); 64] = [(0, 0.0); 64];
        let mut sp = 1usize;
        stack[0] = (0, self.nodes[0].bounds.distance_sq_to_point(p));

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_d2) = stack[sp];
            if node_d2 >= best_proj.dist_sq {
                continue;
            }

            let node = self.nodes[node_idx as usize];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                // Same visit order and the same strict `<` as an index loop
                // over `first..end`, so ties keep resolving to the lowest
                // triangle index; `first + k` recovers the absolute index.
                for (k, tri) in self.tris[first..end].iter().enumerate() {
                    let proj =
                        closest_point_on_triangle(p, tri.verts[0], tri.verts[1], tri.verts[2]);
                    if proj.dist_sq < best_proj.dist_sq {
                        best_proj = proj;
                        best_idx = first + k;
                    }
                }
            } else {
                let left_idx = node.left_or_first;
                let right_idx = left_idx + 1;
                let d_left = self.nodes[left_idx as usize].bounds.distance_sq_to_point(p);
                let d_right = self.nodes[right_idx as usize].bounds.distance_sq_to_point(p);

                // Push the farther child first so the closer child is popped
                // and visited first, tightening `best_proj.dist_sq` early.
                if d_left < d_right {
                    if d_right < best_proj.dist_sq {
                        stack[sp] = (right_idx, d_right);
                        sp += 1;
                    }
                    if d_left < best_proj.dist_sq {
                        stack[sp] = (left_idx, d_left);
                        sp += 1;
                    }
                } else {
                    if d_left < best_proj.dist_sq {
                        stack[sp] = (left_idx, d_left);
                        sp += 1;
                    }
                    if d_right < best_proj.dist_sq {
                        stack[sp] = (right_idx, d_right);
                        sp += 1;
                    }
                }
            }
        }

        (best_proj, best_idx)
    }

    #[inline]
    fn finalize_query(&self, p: Vec3, proj: TriangleProjection, leaf_tri_idx: usize) -> SdfQuery {
        let tri = &self.tris[leaf_tri_idx];
        let pseudo = match proj.feature {
            TriangleFeature::Face => tri.pseudonormals.face,
            TriangleFeature::Edge01 => tri.pseudonormals.edges[0],
            TriangleFeature::Edge12 => tri.pseudonormals.edges[1],
            TriangleFeature::Edge20 => tri.pseudonormals.edges[2],
            TriangleFeature::Vertex0 => tri.pseudonormals.vertices[0],
            TriangleFeature::Vertex1 => tri.pseudonormals.vertices[1],
            TriangleFeature::Vertex2 => tri.pseudonormals.vertices[2],
        };

        let dist = proj.dist_sq.sqrt();
        let diff = sub(p, proj.point);

        let sign = match self.sign_method {
            SignMethod::Pseudonormal => {
                if dist <= 1e-15 {
                    0.0
                } else if dot(diff, pseudo) < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            }
            SignMethod::WindingNumber => {
                if dist <= 1e-15 {
                    0.0
                } else if self.winding_number(p) > 0.5 {
                    -1.0
                } else {
                    1.0
                }
            }
        };

        let normal = if dist > 1e-12 {
            let dir = scale(diff, sign / dist);
            try_normalize(dir).unwrap_or(pseudo)
        } else {
            pseudo
        };

        SdfQuery {
            signed_distance: sign * dist,
            closest_point: proj.point,
            normal,
            triangle_index: tri.original_index,
            barycentric: proj.barycentric,
        }
    }
}

impl SignedDistanceField for MeshSdf {
    #[inline]
    fn signed_distance(&self, p: Vec3) -> f64 {
        MeshSdf::signed_distance(self, p)
    }

    #[inline]
    fn query(&self, p: Vec3) -> SdfQuery {
        MeshSdf::query(self, p)
    }

    #[inline]
    fn bounds(&self) -> Aabb {
        MeshSdf::bounds(self)
    }
}

/// Temporary primitive record used during BVH construction.
struct BuildPrim {
    tri: BvhTriangle,
    bounds: Aabb,
    centroid: Vec3,
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Aabb,
    count: usize,
}

impl SahBin {
    const fn empty() -> Self {
        Self {
            bounds: Aabb::empty(),
            count: 0,
        }
    }
}

fn build_node(
    nodes: &mut Vec<BvhNode>,
    prims: &mut [BuildPrim],
    node_idx: usize,
    start: usize,
    end: usize,
    depth: usize,
) {
    let count = end - start;
    let mut bounds = Aabb::empty();
    let mut centroid_bounds = Aabb::empty();
    for p in &prims[start..end] {
        bounds.expand_aabb(p.bounds);
        centroid_bounds.expand_point(p.centroid);
    }

    if count <= MAX_LEAF_TRIANGLES || depth >= MAX_BVH_DEPTH {
        nodes[node_idx] = BvhNode {
            bounds,
            left_or_first: start as u32,
            count: count as u32,
        };
        return;
    }

    // Evaluate binned SAH across all 3 axes.
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_pos = 0.0f64;

    let parent_area = bounds.half_surface_area();
    if parent_area > 0.0 {
        for axis in 0..3 {
            let c_min = centroid_bounds.min[axis];
            let c_max = centroid_bounds.max[axis];
            let extent = c_max - c_min;
            if extent <= 1e-15 {
                continue;
            }

            let mut bins = [SahBin::empty(); SAH_BINS];
            let scale_bin = (SAH_BINS as f64) / extent;

            for p in &prims[start..end] {
                let raw = ((p.centroid[axis] - c_min) * scale_bin) as usize;
                let bi = raw.min(SAH_BINS - 1);
                bins[bi].count += 1;
                bins[bi].bounds.expand_aabb(p.bounds);
            }

            // Prefix sweeps from left and right.
            let mut left_area = [0.0f64; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut acc_box = Aabb::empty();
            let mut acc_cnt = 0usize;
            for i in 0..(SAH_BINS - 1) {
                acc_cnt += bins[i].count;
                acc_box.expand_aabb(bins[i].bounds);
                left_count[i] = acc_cnt;
                left_area[i] = acc_box.half_surface_area();
            }

            acc_box = Aabb::empty();
            acc_cnt = 0;
            for i in (1..SAH_BINS).rev() {
                acc_cnt += bins[i].count;
                acc_box.expand_aabb(bins[i].bounds);
                let l_cnt = left_count[i - 1];
                if l_cnt == 0 || acc_cnt == 0 {
                    continue;
                }
                let cost =
                    (l_cnt as f64) * left_area[i - 1] + (acc_cnt as f64) * acc_box.half_surface_area();
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = c_min + (i as f64) * (extent / SAH_BINS as f64);
                }
            }
        }
    }

    let mid = if best_cost.is_finite() {
        let rel_mid = partition_in_place(&mut prims[start..end], |p| {
            p.centroid[best_axis] < best_split_pos
        });
        let m = start + rel_mid;
        if m == start || m == end {
            start + count / 2
        } else {
            m
        }
    } else {
        // All centroids coincide: split evenly by index to guarantee termination.
        start + count / 2
    };

    let left_idx = nodes.len();
    nodes.push(BvhNode {
        bounds: Aabb::empty(),
        left_or_first: 0,
        count: 0,
    });
    nodes.push(BvhNode {
        bounds: Aabb::empty(),
        left_or_first: 0,
        count: 0,
    });

    nodes[node_idx] = BvhNode {
        bounds,
        left_or_first: left_idx as u32,
        count: 0,
    };

    build_node(nodes, prims, left_idx, start, mid, depth + 1);
    build_node(nodes, prims, left_idx + 1, mid, end, depth + 1);
}

/// Partition `slice` in place so all elements satisfying `pred` come first,
/// returning the index of the first element that does not satisfy `pred`.
fn partition_in_place<T, F: Fn(&T) -> bool>(slice: &mut [T], pred: F) -> usize {
    let mut i = 0usize;
    let mut j = slice.len();
    while i < j {
        if pred(&slice[i]) {
            i += 1;
        } else {
            j -= 1;
            slice.swap(i, j);
        }
    }
    i
}

#[cfg(test)]
mod fleet_regression {
    use super::{closest_point_on_triangle, TriangleFeature};

    const H: f64 = 1.0 / 268_435_456.0; // 2^-28
    const A: [f64; 3] = [0.0; 3];
    const B: [f64; 3] = [1.0, 0.0, 0.0];
    const C: [f64; 3] = [1.0, H, 0.0];

    #[test]
    fn thin_triangle_interior_point_projects_to_itself() {
        // At x = 1/2 the triangle spans y = 0 to H/2.
        let p = [0.5, H / 4.0, 0.0];
        let hit = closest_point_on_triangle(p, A, B, C);
        assert_eq!(hit.dist_sq, 0.0);
        assert_eq!(hit.point, p);
        assert_eq!(hit.barycentric, [0.5, 0.25, 0.25]);
        assert_eq!(hit.feature, TriangleFeature::Face);
    }

    #[test]
    fn thin_triangle_point_below_base_projects_to_edge() {
        let hit = closest_point_on_triangle([0.5, -H / 4.0, 0.0], A, B, C);
        assert_eq!(hit.dist_sq, H * H / 16.0);
        assert_eq!(hit.point, [0.5, 0.0, 0.0]);
        assert_eq!(hit.barycentric, [0.5, 0.5, 0.0]);
        assert_eq!(hit.feature, TriangleFeature::Edge01);
    }

    #[test]
    fn thin_triangle_short_edge_midpoint_is_not_a_vertex() {
        let p = [1.0, H / 2.0, 0.0];
        let hit = closest_point_on_triangle(p, A, B, C);
        assert_eq!(hit.dist_sq, 0.0);
        assert_eq!(hit.barycentric, [0.0, 0.5, 0.5]);
        assert_eq!(hit.feature, TriangleFeature::Edge12);
    }

    #[test]
    fn rotated_thin_face_off_plane_mesh_queries() -> Result<(), super::MeshSdfError> {
        let mesh =
            super::TriangleMesh::new(vec![A, [1.0, 1.0, 0.0], [1.0, 1.0, H]], vec![[0, 1, 2]]);
        let sdf = super::MeshSdf::from_mesh(&mesh)?;
        assert_eq!(sdf.topology().degenerate_triangles, 0);

        // Projection onto x = y averages x and y and preserves z.
        // At x = y = 1/2, z = H/4 is halfway up the face.
        let foot = [0.5, 0.5, H / 4.0];
        for d in [-H / 4.0, H / 4.0] {
            let p = [0.5 + d, 0.5 - d, foot[2]];
            let hit = sdf.closest_point_info(p);
            assert_eq!(hit.distance, (2.0 * d * d).sqrt());
            assert_eq!(hit.feature, TriangleFeature::Face);
            assert_eq!(hit.point, foot);
            assert_eq!(hit.barycentric, [0.5, 0.25, 0.25]);
            assert_eq!(sdf.query_brute_force(p).closest_point, foot);
        }
        Ok(())
    }

    #[test]
    fn rotated_off_plane_projection_on_base_stays_on_edge() {
        let p = [0.75, 0.25, 0.0];
        let hit = closest_point_on_triangle(p, A, [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]);
        assert_eq!(hit.point, [0.5, 0.5, 0.0]);
        assert_eq!(hit.dist_sq, 0.125);
        assert_eq!(hit.barycentric, [0.5, 0.5, 0.0]);
        assert_eq!(hit.feature, TriangleFeature::Edge01);
    }
}
