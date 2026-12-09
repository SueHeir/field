//! Analytic signed-distance primitives and watertight procedural triangle-mesh
//! generators for canonical verification geometries:
//!
//! - [`Box3`] / [`box_mesh`]
//! - [`Sphere`] / [`icosphere_mesh`]
//! - [`Cylinder`] / [`cylinder_mesh`]
//! - [`ConicalHopper`] / [`conical_hopper_mesh`]
//!
//! Every primitive implements [`SignedDistanceField`] with exact analytical
//! signed distance, closest point, and outward unit normal (negative inside,
//! positive outside).

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::bvh::{SdfQuery, SignedDistanceField};
use crate::mesh::TriangleMesh;
use crate::vec3::{add, cross, dot, norm, scale, sub, try_normalize, Aabb, Vec3};

// ─── Box3 ────────────────────────────────────────────────────────────────────

/// Axis-aligned closed box `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Box3 {
    /// Minimum corner `[x_min, y_min, z_min]`.
    pub min: Vec3,
    /// Maximum corner `[x_max, y_max, z_max]`.
    pub max: Vec3,
}

impl Box3 {
    /// Create an axis-aligned box from explicit minimum and maximum corners.
    ///
    /// # Panics
    /// Panics if `min[i] >= max[i]` for any axis `i`.
    pub fn new(min: Vec3, max: Vec3) -> Self {
        assert!(
            min[0] < max[0] && min[1] < max[1] && min[2] < max[2],
            "Box3 requires min < max on all axes, got min={min:?}, max={max:?}"
        );
        Self { min, max }
    }

    /// Create an axis-aligned box from center and positive half-extents.
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        Self::new(sub(center, half_extents), add(center, half_extents))
    }

    /// Generate an exact 12-triangle watertight mesh of this box.
    pub fn to_mesh(&self) -> TriangleMesh {
        box_mesh(self.min, self.max)
    }

    /// Exact enclosed volume.
    #[inline]
    pub fn volume(&self) -> f64 {
        let e = sub(self.max, self.min);
        e[0] * e[1] * e[2]
    }

    /// Exact surface area.
    #[inline]
    pub fn surface_area(&self) -> f64 {
        let e = sub(self.max, self.min);
        2.0 * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0])
    }
}

impl SignedDistanceField for Box3 {
    fn signed_distance(&self, p: Vec3) -> f64 {
        let center = [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ];
        let half = [
            0.5 * (self.max[0] - self.min[0]),
            0.5 * (self.max[1] - self.min[1]),
            0.5 * (self.max[2] - self.min[2]),
        ];
        let q = [
            (p[0] - center[0]).abs() - half[0],
            (p[1] - center[1]).abs() - half[1],
            (p[2] - center[2]).abs() - half[2],
        ];
        let outside = norm([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]);
        let inside = q[0].max(q[1]).max(q[2]).min(0.0);
        outside + inside
    }

    fn query(&self, p: Vec3) -> SdfQuery {
        let sdf = self.signed_distance(p);
        let mut closest = [
            p[0].clamp(self.min[0], self.max[0]),
            p[1].clamp(self.min[1], self.max[1]),
            p[2].clamp(self.min[2], self.max[2]),
        ];

        let normal = if sdf > 0.0 {
            try_normalize(sub(p, closest)).unwrap_or([1.0, 0.0, 0.0])
        } else {
            // Inside or on boundary: project to nearest face.
            let dists = [
                (p[0] - self.min[0], 0usize, -1.0f64, self.min[0]),
                (self.max[0] - p[0], 0, 1.0, self.max[0]),
                (p[1] - self.min[1], 1, -1.0, self.min[1]),
                (self.max[1] - p[1], 1, 1.0, self.max[1]),
                (p[2] - self.min[2], 2, -1.0, self.min[2]),
                (self.max[2] - p[2], 2, 1.0, self.max[2]),
            ];
            let mut best = dists[0];
            for &cand in &dists[1..] {
                if cand.0 < best.0 {
                    best = cand;
                }
            }
            closest[best.1] = best.3;
            let mut n = [0.0; 3];
            n[best.1] = best.2;
            n
        };

        SdfQuery {
            signed_distance: sdf,
            closest_point: closest,
            normal,
            triangle_index: 0,
            barycentric: [0.0; 3],
        }
    }

    #[inline]
    fn bounds(&self) -> Aabb {
        Aabb::new(self.min, self.max)
    }
}

/// Generate a watertight 12-triangle mesh of the axis-aligned box `[min, max]`.
pub fn box_mesh(min: Vec3, max: Vec3) -> TriangleMesh {
    assert!(
        min[0] < max[0] && min[1] < max[1] && min[2] < max[2],
        "box_mesh requires min < max on all axes"
    );
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let vertices = vec![
        [x0, y0, z0], // 0
        [x1, y0, z0], // 1
        [x1, y1, z0], // 2
        [x0, y1, z0], // 3
        [x0, y0, z1], // 4
        [x1, y0, z1], // 5
        [x1, y1, z1], // 6
        [x0, y1, z1], // 7
    ];
    let indices = vec![
        // -Z bottom
        [0, 2, 1],
        [0, 3, 2],
        // +Z top
        [4, 5, 6],
        [4, 6, 7],
        // -Y front
        [0, 1, 5],
        [0, 5, 4],
        // +Y back
        [3, 7, 6],
        [3, 6, 2],
        // -X left
        [0, 4, 7],
        [0, 7, 3],
        // +X right
        [1, 2, 6],
        [1, 6, 5],
    ];
    TriangleMesh::new(vertices, indices)
}

// ─── Sphere ──────────────────────────────────────────────────────────────────

/// Closed sphere of radius `radius` centered at `center`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Sphere center `[cx, cy, cz]`.
    pub center: Vec3,
    /// Sphere radius (`> 0`).
    pub radius: f64,
}

impl Sphere {
    /// Construct a sphere.
    ///
    /// # Panics
    /// Panics if `radius <= 0.0`.
    pub fn new(center: Vec3, radius: f64) -> Self {
        assert!(radius > 0.0 && radius.is_finite(), "Sphere radius must be positive");
        Self { center, radius }
    }

    /// Generate a watertight icosphere mesh with `subdivisions` recursive
    /// splits (`20 * 4^subdivisions` triangles).
    pub fn to_mesh(&self, subdivisions: u32) -> TriangleMesh {
        icosphere_mesh(self.center, self.radius, subdivisions)
    }

    /// Exact enclosed volume $\frac{4}{3}\pi R^3$.
    #[inline]
    pub fn volume(&self) -> f64 {
        (4.0 / 3.0) * PI * self.radius.powi(3)
    }

    /// Exact surface area $4\pi R^2$.
    #[inline]
    pub fn surface_area(&self) -> f64 {
        4.0 * PI * self.radius * self.radius
    }
}

impl SignedDistanceField for Sphere {
    #[inline]
    fn signed_distance(&self, p: Vec3) -> f64 {
        norm(sub(p, self.center)) - self.radius
    }

    fn query(&self, p: Vec3) -> SdfQuery {
        let d = sub(p, self.center);
        let r = norm(d);
        let n = if r > 1e-15 {
            scale(d, 1.0 / r)
        } else {
            [1.0, 0.0, 0.0]
        };
        let closest = add(self.center, scale(n, self.radius));
        SdfQuery {
            signed_distance: r - self.radius,
            closest_point: closest,
            normal: n,
            triangle_index: 0,
            barycentric: [0.0; 3],
        }
    }

    #[inline]
    fn bounds(&self) -> Aabb {
        let r = [self.radius; 3];
        Aabb::new(sub(self.center, r), add(self.center, r))
    }
}

/// Generate a watertight subdivided icosphere mesh (`20 * 4^subdivisions`
/// triangles) centered at `center` with radius `radius`.
pub fn icosphere_mesh(center: Vec3, radius: f64, subdivisions: u32) -> TriangleMesh {
    assert!(radius > 0.0 && radius.is_finite(), "icosphere radius must be positive");

    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let raw_verts: [Vec3; 12] = [
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ];

    let mut vertices: Vec<Vec3> = raw_verts
        .iter()
        .map(|&v| try_normalize(v).unwrap())
        .collect();

    let mut indices: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    // Ensure every base face has outward CCW orientation.
    for tri in &mut indices {
        let a = vertices[tri[0]];
        let b = vertices[tri[1]];
        let c = vertices[tri[2]];
        if dot(a, cross(sub(b, a), sub(c, a))) < 0.0 {
            tri.swap(1, 2);
        }
    }

    for _ in 0..subdivisions {
        let mut midpoint_cache: HashMap<(usize, usize), usize> =
            HashMap::with_capacity(indices.len() * 3 / 2);
        let mut next_indices = Vec::with_capacity(indices.len() * 4);

        let mut get_mid = |u: usize, v: usize, verts: &mut Vec<Vec3>| -> usize {
            let key = if u < v { (u, v) } else { (v, u) };
            *midpoint_cache.entry(key).or_insert_with(|| {
                let mid = try_normalize(add(verts[u], verts[v])).unwrap();
                let id = verts.len();
                verts.push(mid);
                id
            })
        };

        for &[a, b, c] in &indices {
            let ab = get_mid(a, b, &mut vertices);
            let bc = get_mid(b, c, &mut vertices);
            let ca = get_mid(c, a, &mut vertices);
            next_indices.push([a, ab, ca]);
            next_indices.push([b, bc, ab]);
            next_indices.push([c, ca, bc]);
            next_indices.push([ab, bc, ca]);
        }
        indices = next_indices;
    }

    for v in &mut vertices {
        *v = add(center, scale(*v, radius));
    }

    TriangleMesh::new(vertices, indices)
}

// ─── Cylinder ────────────────────────────────────────────────────────────────

/// Closed Z-aligned finite circular cylinder centered at `center` with radius
/// `radius` and axial extent `[center[2] - half_height, center[2] + half_height]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cylinder {
    /// Center of the cylinder `[cx, cy, cz]`.
    pub center: Vec3,
    /// Cylinder radius (`> 0`).
    pub radius: f64,
    /// Half-height along the Z axis (`> 0`).
    pub half_height: f64,
}

impl Cylinder {
    /// Construct a Z-aligned finite cylinder.
    ///
    /// # Panics
    /// Panics if `radius <= 0.0` or `half_height <= 0.0`.
    pub fn new(center: Vec3, radius: f64, half_height: f64) -> Self {
        assert!(radius > 0.0 && radius.is_finite(), "Cylinder radius must be positive");
        assert!(
            half_height > 0.0 && half_height.is_finite(),
            "Cylinder half_height must be positive"
        );
        Self {
            center,
            radius,
            half_height,
        }
    }

    /// Generate a watertight triangle mesh with `n_radial` circumferential
    /// segments (`4 * n_radial` triangles).
    pub fn to_mesh(&self, n_radial: usize) -> TriangleMesh {
        cylinder_mesh(self.center, self.radius, self.half_height, n_radial)
    }

    /// Exact enclosed volume $2 \pi R^2 H$.
    #[inline]
    pub fn volume(&self) -> f64 {
        2.0 * PI * self.radius * self.radius * self.half_height
    }

    /// Exact surface area $2 \pi R (R + 2 H)$.
    #[inline]
    pub fn surface_area(&self) -> f64 {
        2.0 * PI * self.radius * (self.radius + 2.0 * self.half_height)
    }
}

impl SignedDistanceField for Cylinder {
    #[inline]
    fn signed_distance(&self, p: Vec3) -> f64 {
        let dx = p[0] - self.center[0];
        let dy = p[1] - self.center[1];
        let r = dx.hypot(dy);
        let d_r = r - self.radius;
        let d_z = (p[2] - self.center[2]).abs() - self.half_height;
        let outside = d_r.max(0.0).hypot(d_z.max(0.0));
        let inside = d_r.max(d_z).min(0.0);
        outside + inside
    }

    fn query(&self, p: Vec3) -> SdfQuery {
        let dx = p[0] - self.center[0];
        let dy = p[1] - self.center[1];
        let dz = p[2] - self.center[2];
        let r = dx.hypot(dy);
        let (ux, uy) = if r > 1e-15 { (dx / r, dy / r) } else { (1.0, 0.0) };

        let d_r = r - self.radius;
        let d_z = dz.abs() - self.half_height;
        let z_sign = if dz >= 0.0 { 1.0 } else { -1.0 };

        let (sdf, closest, normal) = if d_r > 0.0 && d_z > 0.0 {
            // Closest to top or bottom circular rim.
            let dist = d_r.hypot(d_z);
            let c = [
                self.center[0] + ux * self.radius,
                self.center[1] + uy * self.radius,
                self.center[2] + z_sign * self.half_height,
            ];
            let n = try_normalize(sub(p, c)).unwrap_or([ux, uy, z_sign]);
            (dist, c, n)
        } else if d_r >= d_z {
            // Closest to curved lateral wall.
            let cz = p[2].clamp(
                self.center[2] - self.half_height,
                self.center[2] + self.half_height,
            );
            let c = [
                self.center[0] + ux * self.radius,
                self.center[1] + uy * self.radius,
                cz,
            ];
            (d_r, c, [ux, uy, 0.0])
        } else {
            // Closest to top or bottom flat cap.
            let cr = r.min(self.radius);
            let c = [
                self.center[0] + ux * cr,
                self.center[1] + uy * cr,
                self.center[2] + z_sign * self.half_height,
            ];
            (d_z, c, [0.0, 0.0, z_sign])
        };

        SdfQuery {
            signed_distance: sdf,
            closest_point: closest,
            normal,
            triangle_index: 0,
            barycentric: [0.0; 3],
        }
    }

    #[inline]
    fn bounds(&self) -> Aabb {
        Aabb::new(
            [
                self.center[0] - self.radius,
                self.center[1] - self.radius,
                self.center[2] - self.half_height,
            ],
            [
                self.center[0] + self.radius,
                self.center[1] + self.radius,
                self.center[2] + self.half_height,
            ],
        )
    }
}

/// Generate a watertight triangle mesh for a Z-aligned finite cylinder
/// (`n_radial >= 3`, producing `4 * n_radial` triangles).
pub fn cylinder_mesh(
    center: Vec3,
    radius: f64,
    half_height: f64,
    n_radial: usize,
) -> TriangleMesh {
    assert!(n_radial >= 3, "cylinder_mesh requires n_radial >= 3");
    assert!(radius > 0.0 && half_height > 0.0);

    let z_lo = center[2] - half_height;
    let z_hi = center[2] + half_height;

    let mut vertices = Vec::with_capacity(2 + 2 * n_radial);
    vertices.push([center[0], center[1], z_lo]); // 0: bottom center
    vertices.push([center[0], center[1], z_hi]); // 1: top center

    for i in 0..n_radial {
        let theta = 2.0 * PI * (i as f64) / (n_radial as f64);
        let (s, c) = theta.sin_cos();
        vertices.push([center[0] + radius * c, center[1] + radius * s, z_lo]);
    }
    for i in 0..n_radial {
        let theta = 2.0 * PI * (i as f64) / (n_radial as f64);
        let (s, c) = theta.sin_cos();
        vertices.push([center[0] + radius * c, center[1] + radius * s, z_hi]);
    }

    let mut indices = Vec::with_capacity(4 * n_radial);
    for i in 0..n_radial {
        let j = (i + 1) % n_radial;
        let bi = 2 + i;
        let bj = 2 + j;
        let ti = 2 + n_radial + i;
        let tj = 2 + n_radial + j;

        // Bottom cap (-Z)
        indices.push([0, bj, bi]);
        // Top cap (+Z)
        indices.push([1, ti, tj]);
        // Side quad (+r)
        indices.push([bi, bj, tj]);
        indices.push([bi, tj, ti]);
    }

    TriangleMesh::new(vertices, indices)
}

// ─── ConicalHopper ───────────────────────────────────────────────────────────

/// Closed Z-aligned truncated circular cone (conical hopper / frustum),
/// spanning `z ∈ [z_bottom, z_top]` with bottom radius `r_bottom >= 0` and
/// top radius `r_top > 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConicalHopper {
    /// Center of the symmetry axis in the XY plane `[cx, cy]`.
    pub center_xy: [f64; 2],
    /// Lower Z coordinate (discharge / apex).
    pub z_bottom: f64,
    /// Upper Z coordinate (inlet rim, `z_top > z_bottom`).
    pub z_top: f64,
    /// Radius at `z_bottom` (`>= 0.0`; `0.0` produces a pointed cone).
    pub r_bottom: f64,
    /// Radius at `z_top` (`> 0.0`).
    pub r_top: f64,
}

impl ConicalHopper {
    /// Construct a conical hopper (frustum or full cone when `r_bottom == 0.0`).
    ///
    /// # Panics
    /// Panics if `z_top <= z_bottom`, `r_bottom < 0.0`, or `r_top <= 0.0`.
    pub fn new(
        center_xy: [f64; 2],
        z_bottom: f64,
        z_top: f64,
        r_bottom: f64,
        r_top: f64,
    ) -> Self {
        assert!(z_top > z_bottom, "ConicalHopper requires z_top > z_bottom");
        assert!(r_bottom >= 0.0 && r_bottom.is_finite(), "r_bottom must be >= 0");
        assert!(r_top > 0.0 && r_top.is_finite(), "r_top must be > 0");
        Self {
            center_xy,
            z_bottom,
            z_top,
            r_bottom,
            r_top,
        }
    }

    /// Generate a watertight triangle mesh of this conical hopper.
    pub fn to_mesh(&self, n_radial: usize) -> TriangleMesh {
        conical_hopper_mesh(
            self.center_xy,
            self.z_bottom,
            self.z_top,
            self.r_bottom,
            self.r_top,
            n_radial,
        )
    }

    /// Exact enclosed volume $\frac{\pi h}{3}(r_b^2 + r_b r_t + r_t^2)$.
    #[inline]
    pub fn volume(&self) -> f64 {
        let h = self.z_top - self.z_bottom;
        (PI * h / 3.0) * (self.r_bottom * self.r_bottom + self.r_bottom * self.r_top + self.r_top * self.r_top)
    }

    /// Exact surface area (lateral + bottom cap + top cap).
    #[inline]
    pub fn surface_area(&self) -> f64 {
        let h = self.z_top - self.z_bottom;
        let slant = (self.r_top - self.r_bottom).hypot(h);
        PI * (self.r_bottom + self.r_top) * slant
            + PI * self.r_bottom * self.r_bottom
            + PI * self.r_top * self.r_top
    }
}

/// Closest point on 2D segment `a -> b` to point `p`, returning `(point, dist_sq)`.
#[inline]
fn closest_point_on_segment_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> ([f64; 2], f64) {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if len2 > 1e-30 {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    (q, dx * dx + dy * dy)
}

impl SignedDistanceField for ConicalHopper {
    fn signed_distance(&self, p: Vec3) -> f64 {
        self.query(p).signed_distance
    }

    fn query(&self, p: Vec3) -> SdfQuery {
        // Because the frustum is rotationally symmetric around the Z axis, the
        // 3D Euclidean distance from `p` to the surface equals the 2D distance
        // in the meridional (r >= 0, z) half-plane to the 3 boundary segments:
        //   0: bottom cap  [(0, z_bottom), (r_bottom, z_bottom)]  (when r_bottom > 0)
        //   1: slanted wall [(r_bottom, z_bottom), (r_top, z_top)]
        //   2: top cap     [(0, z_top), (r_top, z_top)]
        let dx = p[0] - self.center_xy[0];
        let dy = p[1] - self.center_xy[1];
        let r = dx.hypot(dy);
        let z = p[2];
        let (ux, uy) = if r > 1e-15 { (dx / r, dy / r) } else { (1.0, 0.0) };

        let q_pt = [r, z];
        let p_bot_in = [0.0, self.z_bottom];
        let p_bot_out = [self.r_bottom, self.z_bottom];
        let p_top_out = [self.r_top, self.z_top];
        let p_top_in = [0.0, self.z_top];

        let (mut best_q, mut best_d2) = closest_point_on_segment_2d(q_pt, p_bot_out, p_top_out);
        let mut best_seg = 1usize;

        let (q_top, d2_top) = closest_point_on_segment_2d(q_pt, p_top_in, p_top_out);
        if d2_top < best_d2 {
            best_q = q_top;
            best_d2 = d2_top;
            best_seg = 2;
        }

        if self.r_bottom > 0.0 {
            let (q_bot, d2_bot) = closest_point_on_segment_2d(q_pt, p_bot_in, p_bot_out);
            if d2_bot < best_d2 {
                best_q = q_bot;
                best_d2 = d2_bot;
                best_seg = 0;
            }
        }

        let h = self.z_top - self.z_bottom;
        let t_z = (z - self.z_bottom) / h;
        let r_at_z = self.r_bottom + (self.r_top - self.r_bottom) * t_z;
        let inside = z >= self.z_bottom && z <= self.z_top && r <= r_at_z;

        let dist = best_d2.sqrt();
        let sign = if dist <= 1e-15 {
            0.0
        } else if inside {
            -1.0
        } else {
            1.0
        };

        let closest = [
            self.center_xy[0] + ux * best_q[0],
            self.center_xy[1] + uy * best_q[0],
            best_q[1],
        ];

        let normal = if dist > 1e-12 {
            try_normalize(scale(sub(p, closest), sign / dist)).unwrap_or([0.0, 0.0, 1.0])
        } else {
            match best_seg {
                0 => [0.0, 0.0, -1.0],
                2 => [0.0, 0.0, 1.0],
                _ => {
                    // Outward normal of slanted wall in (r, z) is (h, -(r_top - r_bottom)).
                    let dr = self.r_top - self.r_bottom;
                    let inv = 1.0 / h.hypot(dr);
                    [ux * h * inv, uy * h * inv, -dr * inv]
                }
            }
        };

        SdfQuery {
            signed_distance: sign * dist,
            closest_point: closest,
            normal,
            triangle_index: 0,
            barycentric: [0.0; 3],
        }
    }

    #[inline]
    fn bounds(&self) -> Aabb {
        let r_max = self.r_bottom.max(self.r_top);
        Aabb::new(
            [self.center_xy[0] - r_max, self.center_xy[1] - r_max, self.z_bottom],
            [self.center_xy[0] + r_max, self.center_xy[1] + r_max, self.z_top],
        )
    }
}

/// Generate a watertight triangle mesh for a Z-aligned conical hopper
/// (frustum when `r_bottom > 0.0`, full cone when `r_bottom == 0.0`).
pub fn conical_hopper_mesh(
    center_xy: [f64; 2],
    z_bottom: f64,
    z_top: f64,
    r_bottom: f64,
    r_top: f64,
    n_radial: usize,
) -> TriangleMesh {
    assert!(n_radial >= 3, "conical_hopper_mesh requires n_radial >= 3");
    assert!(z_top > z_bottom && r_bottom >= 0.0 && r_top > 0.0);

    if r_bottom == 0.0 {
        let mut vertices = Vec::with_capacity(2 + n_radial);
        vertices.push([center_xy[0], center_xy[1], z_bottom]); // 0: apex
        vertices.push([center_xy[0], center_xy[1], z_top]); // 1: top center
        for i in 0..n_radial {
            let theta = 2.0 * PI * (i as f64) / (n_radial as f64);
            let (s, c) = theta.sin_cos();
            vertices.push([center_xy[0] + r_top * c, center_xy[1] + r_top * s, z_top]);
        }
        let mut indices = Vec::with_capacity(2 * n_radial);
        for i in 0..n_radial {
            let j = (i + 1) % n_radial;
            let ti = 2 + i;
            let tj = 2 + j;
            // Top cap (+Z)
            indices.push([1, ti, tj]);
            // Conical side (outward)
            indices.push([0, tj, ti]);
        }
        return TriangleMesh::new(vertices, indices);
    }

    let mut vertices = Vec::with_capacity(2 + 2 * n_radial);
    vertices.push([center_xy[0], center_xy[1], z_bottom]); // 0: bottom center
    vertices.push([center_xy[0], center_xy[1], z_top]); // 1: top center

    for i in 0..n_radial {
        let theta = 2.0 * PI * (i as f64) / (n_radial as f64);
        let (s, c) = theta.sin_cos();
        vertices.push([
            center_xy[0] + r_bottom * c,
            center_xy[1] + r_bottom * s,
            z_bottom,
        ]);
    }
    for i in 0..n_radial {
        let theta = 2.0 * PI * (i as f64) / (n_radial as f64);
        let (s, c) = theta.sin_cos();
        vertices.push([center_xy[0] + r_top * c, center_xy[1] + r_top * s, z_top]);
    }

    let mut indices = Vec::with_capacity(4 * n_radial);
    for i in 0..n_radial {
        let j = (i + 1) % n_radial;
        let bi = 2 + i;
        let bj = 2 + j;
        let ti = 2 + n_radial + i;
        let tj = 2 + n_radial + j;

        // Bottom cap (-Z)
        indices.push([0, bj, bi]);
        // Top cap (+Z)
        indices.push([1, ti, tj]);
        // Slanted lateral quad (outward)
        indices.push([bi, bj, tj]);
        indices.push([bi, tj, ti]);
    }

    TriangleMesh::new(vertices, indices)
}
