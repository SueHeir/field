//! Compact 3D vector arithmetic and axis-aligned bounding boxes.
//!
//! Uses `[f64; 3]` directly (type-identical to `field_core::Vec3` and the
//! coordinate arrays in `dirt_wall` and `soil_sph`) so callers never need to
//! convert between math crate vector types.

/// Three-dimensional Cartesian point or vector in double precision.
pub type Vec3 = [f64; 3];

/// Componentwise vector addition `a + b`.
#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Componentwise vector subtraction `a - b`.
#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scalar multiplication `s * v`.
#[inline]
pub fn scale(v: Vec3, s: f64) -> Vec3 {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Euclidean dot product `a · b`.
#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 3D cross product `a × b`.
#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Squared Euclidean norm `|v|²`.
#[inline]
pub fn norm_sq(v: Vec3) -> f64 {
    dot(v, v)
}

/// Euclidean norm `|v|`.
#[inline]
pub fn norm(v: Vec3) -> f64 {
    let squared = norm_sq(v);
    if squared.is_infinite() {
        // Squaring can overflow even when the length is representable.
        v[0].hypot(v[1]).hypot(v[2])
    } else {
        squared.sqrt()
    }
}

/// Squared Euclidean distance `|a - b|²`.
#[inline]
pub fn dist_sq(a: Vec3, b: Vec3) -> f64 {
    norm_sq(sub(a, b))
}

/// Return unit vector `v / |v|`, or `None` if `|v| <= 1e-30`.
#[inline]
pub fn try_normalize(v: Vec3) -> Option<Vec3> {
    let n = norm(v);
    if n.is_infinite() && v.iter().all(|x| x.is_finite()) {
        // Halving preserves direction and bounds the length by sqrt(3) * MAX / 2.
        let half = scale(v, 0.5);
        return Some(scale(half, 1.0 / norm(half)));
    }
    if n > 1e-30 {
        Some([v[0] / n, v[1] / n, v[2] / n])
    } else {
        None
    }
}

/// Componentwise minimum.
#[inline]
pub fn min_vec(a: Vec3, b: Vec3) -> Vec3 {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

/// Componentwise maximum.
#[inline]
pub fn max_vec(a: Vec3, b: Vec3) -> Vec3 {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

/// Axis-aligned bounding box in 3D.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    /// Minimum corner `[x_min, y_min, z_min]`.
    pub min: Vec3,
    /// Maximum corner `[x_max, y_max, z_max]`.
    pub max: Vec3,
}

impl Aabb {
    /// Empty bounding box (identity for [`Aabb::expand_point`] and [`Aabb::union`]).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    /// Construct a bounding box from explicit minimum and maximum corners.
    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Tight bounding box enclosing a single triangle `(a, b, c)`.
    #[inline]
    pub fn from_triangle(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Self {
            min: min_vec(min_vec(a, b), c),
            max: max_vec(max_vec(a, b), c),
        }
    }

    /// Expand this box in place to enclose `p`.
    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = min_vec(self.min, p);
        self.max = max_vec(self.max, p);
    }

    /// Expand this box in place to enclose `other`.
    #[inline]
    pub fn expand_aabb(&mut self, other: Aabb) {
        self.min = min_vec(self.min, other.min);
        self.max = max_vec(self.max, other.max);
    }

    /// Return the union of `self` and `other`.
    #[inline]
    pub fn union(self, other: Aabb) -> Self {
        Self {
            min: min_vec(self.min, other.min),
            max: max_vec(self.max, other.max),
        }
    }

    /// Return `true` if the box contains no points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min[0] > self.max[0] || self.min[1] > self.max[1] || self.min[2] > self.max[2]
    }

    /// Box extents `[dx, dy, dz]`.
    #[inline]
    pub fn extents(&self) -> Vec3 {
        sub(self.max, self.min)
    }

    /// Box centroid.
    #[inline]
    pub fn center(&self) -> Vec3 {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Length of the space diagonal.
    #[inline]
    pub fn diagonal(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            norm(self.extents())
        }
    }

    /// Half the surface area (`dx*dy + dy*dz + dz*dx`), proportional to the full
    /// surface area used by the Surface Area Heuristic (SAH).
    #[inline]
    pub fn half_surface_area(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let e = self.extents();
        e[0] * e[1] + e[1] * e[2] + e[2] * e[0]
    }

    /// Index of the longest axis (`0`, `1`, or `2`).
    #[inline]
    pub fn longest_axis(&self) -> usize {
        let e = self.extents();
        if e[0] >= e[1] && e[0] >= e[2] {
            0
        } else if e[1] >= e[2] {
            1
        } else {
            2
        }
    }

    /// Minimum squared Euclidean distance from `p` to any point in this box
    /// (`0.0` when `p` is inside or on the boundary).
    #[inline]
    pub fn distance_sq_to_point(&self, p: Vec3) -> f64 {
        let mut d2 = 0.0;
        for (axis, &coord) in p.iter().enumerate() {
            if coord < self.min[axis] {
                let d = self.min[axis] - coord;
                d2 += d * d;
            } else if coord > self.max[axis] {
                let d = coord - self.max[axis];
                d2 += d * d;
            }
        }
        d2
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::{norm, try_normalize};

    #[test]
    fn large_finite_vectors_keep_their_direction() {
        let k = 2.0_f64.powi(600);
        let v = [3.0 * k, -4.0 * k, 0.0];
        assert_eq!(try_normalize(v), Some([0.6, -0.8, 0.0]));
        assert_eq!(norm(v), 5.0 * k);

        // Even when the length itself exceeds f64::MAX, the direction fits.
        let diagonal = [f64::MAX, 0.0, f64::MAX];
        let expected = std::f64::consts::FRAC_1_SQRT_2;
        assert!(try_normalize(diagonal).is_some_and(|[x, y, z]| {
            (x - expected).abs() <= f64::EPSILON && y == 0.0 && z == x
        }));
    }

    #[test]
    fn ordinary_vector_has_known_direction() {
        assert_eq!(try_normalize([3.0, -4.0, 0.0]), Some([0.6, -0.8, 0.0]));
    }

    #[test]
    fn cutoff_is_inclusive() {
        assert_eq!(try_normalize([1e-30, 0.0, 0.0]), None);
        assert_eq!(try_normalize([0.0; 3]), None);
    }

    #[test]
    fn axis_aligned_diagonal_at_largest_finite_length() {
        let bounds = super::Aabb::new([0.0; 3], [0.0, 0.0, f64::MAX]);
        assert_eq!(bounds.diagonal(), f64::MAX);
    }
}
