//! Conservative and consistent mesh mapping across mismatched grids (preCICE parity).
//!
//! When two partitioned solvers meet at an interface whose discretizations do
//! not match — non-conforming fluid/structure surfaces in FSI, or mismatched
//! fluid/solid grids in CHT — data must be transferred in two distinct senses:
//!
//! - **Consistent** mapping (intensive fields such as displacement or
//!   temperature): reproduces constant (and linear) fields, `M * 1 = 1`.
//! - **Conservative** mapping (extensive fields such as nodal force or nodal
//!   heat rate, or area-weighted flux density): preserves the global sum across
//!   the interface, `sum(f_target) == sum(f_source)`.
//!
//! Following preCICE (Bungartz et al. 2016; Lindner et al. 2017; Chourdakis et
//! al. 2022), each mapper constructs a consistent operator `M: from -> to` with
//! partition-of-unity rows (`M * 1 = 1`), and provides its **exact algebraic
//! transpose** `M^T: to -> from` as the conservative adjoint operator. Because
//! `1^T (M^T f) = (M 1)^T f = 1^T f`, conservation holds to machine precision,
//! and virtual work / interface power is preserved identically:
//!
//! ```text
//! <M * u_from, f_to> == <u_from, M^T * f_to>
//! ```
//!
//! Two mapping families are provided:
//!
//! - [`RbfMapper`]: global or compactly supported Radial Basis Function
//!   interpolation (Thin-Plate Spline, Wendland C2/C0, Gaussian, Volume Spline)
//!   with rank-safe integrated linear polynomial augmentation.
//! - [`NearestProjectionMapper`]: second-order geometric orthogonal projection
//!   onto interface elements (1D edges or 2D triangles) with non-negative
//!   barycentric weights.

use std::fmt;

/// Error returned when constructing an interface mapper.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MappingError {
    /// Source or target point set is empty.
    EmptyMesh,
    /// The RBF interpolation system is singular (for example, duplicate points
    /// with zero regularization).
    SingularSystem,
    /// An invalid configuration parameter was provided (for example, a
    /// non-positive support radius or negative regularization).
    InvalidParameter(&'static str),
}

impl fmt::Display for MappingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => write!(f, "interface mesh must contain at least one point"),
            Self::SingularSystem => write!(f, "RBF interpolation system is singular"),
            Self::InvalidParameter(msg) => write!(f, "invalid mapping parameter: {msg}"),
        }
    }
}

impl std::error::Error for MappingError {}

// ────────────────────────── Interface mesh geometry ───────────────────────────

/// Connectivity element on a coupling interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterfaceElement {
    /// A 1D line segment connecting two vertex indices (2D-problem interface).
    Edge([usize; 2]),
    /// A 2D triangle connecting three vertex indices (3D-problem surface).
    Triangle([usize; 3]),
}

/// Geometry and optional element connectivity of one side of a coupling
/// interface.
#[derive(Clone, Debug)]
pub struct InterfaceMesh {
    points: Vec<[f64; 3]>,
    elements: Vec<InterfaceElement>,
}

impl InterfaceMesh {
    /// Construct an interface point cloud with no element connectivity.
    ///
    /// Suitable for [`RbfMapper`]; when passed to [`NearestProjectionMapper`],
    /// projection falls back to nearest-neighbor vertices.
    pub fn from_points(points: Vec<[f64; 3]>) -> Self {
        Self {
            points,
            elements: Vec::new(),
        }
    }

    /// Construct a 1D curve interface from vertices and edge connectivity.
    ///
    /// # Panics
    /// Panics if any edge references a vertex index out of bounds.
    pub fn from_edges(points: Vec<[f64; 3]>, edges: Vec<[usize; 2]>) -> Self {
        let n = points.len();
        let elements = edges
            .into_iter()
            .map(|e| {
                assert!(e[0] < n && e[1] < n, "edge index out of bounds");
                InterfaceElement::Edge(e)
            })
            .collect();
        Self { points, elements }
    }

    /// Construct a 1D polyline interface by connecting consecutive points
    /// `(0, 1), (1, 2), ..., (n-2, n-1)`.
    pub fn from_chain_1d(points: Vec<[f64; 3]>) -> Self {
        let elements = if points.len() >= 2 {
            (0..points.len() - 1)
                .map(|i| InterfaceElement::Edge([i, i + 1]))
                .collect()
        } else {
            Vec::new()
        };
        Self { points, elements }
    }

    /// Construct a 2D surface interface from vertices and triangle connectivity.
    ///
    /// # Panics
    /// Panics if any triangle references a vertex index out of bounds.
    pub fn from_triangles(points: Vec<[f64; 3]>, triangles: Vec<[usize; 3]>) -> Self {
        let n = points.len();
        let elements = triangles
            .into_iter()
            .map(|t| {
                assert!(
                    t[0] < n && t[1] < n && t[2] < n,
                    "triangle index out of bounds"
                );
                InterfaceElement::Triangle(t)
            })
            .collect();
        Self { points, elements }
    }

    /// Construct a 2D surface interface from vertices and quad connectivity by
    /// splitting each quad `[a, b, c, d]` into triangles `[a, b, c]` and
    /// `[a, c, d]`.
    ///
    /// # Panics
    /// Panics if any quad references a vertex index out of bounds.
    pub fn from_quads(points: Vec<[f64; 3]>, quads: &[[usize; 4]]) -> Self {
        let n = points.len();
        let mut elements = Vec::with_capacity(quads.len() * 2);
        for &q in quads {
            assert!(
                q[0] < n && q[1] < n && q[2] < n && q[3] < n,
                "quad index out of bounds"
            );
            elements.push(InterfaceElement::Triangle([q[0], q[1], q[2]]));
            elements.push(InterfaceElement::Triangle([q[0], q[2], q[3]]));
        }
        Self { points, elements }
    }

    /// Vertex coordinates of the interface mesh.
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Element connectivity of the interface mesh.
    pub fn elements(&self) -> &[InterfaceElement] {
        &self.elements
    }

    /// Number of vertices on this interface mesh.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the interface mesh has zero vertices.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

// ─────────────────────────────── Vector helpers ───────────────────────────────

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}

// ──────────────────────────── Dense LU solver ─────────────────────────────────

/// Dense LU factorization with partial pivoting for small/medium symmetric
/// saddle-point RBF systems.
#[derive(Clone, Debug)]
struct DenseLu {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
}

impl DenseLu {
    fn factorize(mut a: Vec<f64>, n: usize) -> Result<Self, MappingError> {
        assert_eq!(a.len(), n * n);
        let mut piv: Vec<usize> = (0..n).collect();

        let max_entry = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let piv_tol = 1e-14 * max_entry.max(1.0);

        for k in 0..n {
            // Find pivot row in column k.
            let mut max_row = k;
            let mut max_val = a[k * n + k].abs();
            for i in (k + 1)..n {
                let v = a[i * n + k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = i;
                }
            }
            if !max_val.is_finite() || max_val <= piv_tol {
                return Err(MappingError::SingularSystem);
            }
            if max_row != k {
                piv.swap(k, max_row);
                for j in 0..n {
                    a.swap(k * n + j, max_row * n + j);
                }
            }
            let diag = a[k * n + k];
            for i in (k + 1)..n {
                let factor = a[i * n + k] / diag;
                a[i * n + k] = factor;
                for j in (k + 1)..n {
                    a[i * n + j] -= factor * a[k * n + j];
                }
            }
        }

        Ok(Self { n, lu: a, piv })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        assert_eq!(rhs.len(), n);
        let mut x = vec![0.0; n];
        for i in 0..n {
            x[i] = rhs[self.piv[i]];
        }
        // Forward substitution: L y = P b.
        for i in 0..n {
            let mut sum = x[i];
            for (j, &xj) in x.iter().enumerate().take(i) {
                sum -= self.lu[i * n + j] * xj;
            }
            x[i] = sum;
        }
        // Back substitution: U x = y.
        for i in (0..n).rev() {
            let mut sum = x[i];
            for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                sum -= self.lu[i * n + j] * xj;
            }
            x[i] = sum / self.lu[i * n + i];
        }
        x
    }
}

// ──────────────────────── Radial Basis Function mapping ───────────────────────

/// Radial basis function kernel `phi(r)` for [`RbfMapper`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RbfKernel {
    /// Thin-plate spline: `phi(r) = r^2 ln(r)` for `r > 0`, `0` at `r = 0`.
    /// Parameter-free, globally supported, `C^1` smooth; pair with
    /// [`PolynomialMode::Integrated`].
    ThinPlateSpline,
    /// Wendland `C^2` compactly supported radial basis function:
    /// `phi(r) = (1 - r / R)_+^4 * (4 r / R + 1)`.
    CompactPolynomialC2 {
        /// Compact support radius `R > 0`.
        support_radius: f64,
    },
    /// Compactly supported `C^0` radial basis function:
    /// `phi(r) = (1 - r / R)_+^2`.
    CompactPolynomialC0 {
        /// Compact support radius `R > 0`.
        support_radius: f64,
    },
    /// Gaussian radial basis function: `phi(r) = exp(-(r / s)^2)`.
    Gaussian {
        /// Characteristic length scale `s > 0`.
        shape: f64,
    },
    /// Volume spline (linear radial basis function): `phi(r) = r`.
    VolumeSpline,
}

impl RbfKernel {
    /// Validate kernel parameters.
    pub fn validate(&self) -> Result<(), MappingError> {
        match *self {
            Self::ThinPlateSpline | Self::VolumeSpline => Ok(()),
            Self::CompactPolynomialC2 { support_radius }
            | Self::CompactPolynomialC0 { support_radius } => {
                if support_radius.is_finite() && support_radius > 0.0 {
                    Ok(())
                } else {
                    Err(MappingError::InvalidParameter(
                        "support_radius must be finite and > 0",
                    ))
                }
            }
            Self::Gaussian { shape } => {
                if shape.is_finite() && shape > 0.0 {
                    Ok(())
                } else {
                    Err(MappingError::InvalidParameter(
                        "gaussian shape must be finite and > 0",
                    ))
                }
            }
        }
    }

    /// Evaluate the radial basis function `phi(r)` at non-negative distance `r`.
    #[inline]
    pub fn eval(&self, r: f64) -> f64 {
        match *self {
            Self::ThinPlateSpline => {
                if r <= 0.0 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
            Self::CompactPolynomialC2 { support_radius } => {
                let q = r / support_radius;
                if q >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - q;
                    let t2 = t * t;
                    t2 * t2 * (4.0 * q + 1.0)
                }
            }
            Self::CompactPolynomialC0 { support_radius } => {
                let q = r / support_radius;
                if q >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - q;
                    t * t
                }
            }
            Self::Gaussian { shape } => {
                let q = r / shape;
                (-q * q).exp()
            }
            Self::VolumeSpline => r,
        }
    }
}

/// Polynomial augmentation strategy for [`RbfMapper`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolynomialMode {
    /// Integrate a rank-safe linear polynomial basis (`1` plus active spatial
    /// axes) into the RBF saddle-point system.
    ///
    /// Guarantees exact reproduction of constant and linear fields in
    /// consistent mapping, and exact algebraic conservation (`sum_out == sum_in`)
    /// in conservative adjoint mapping.
    Integrated,
    /// Pure RBF without polynomial augmentation. Note that without polynomial
    /// augmentation, row sums do not generally equal `1.0`.
    None,
}

/// Configuration for [`RbfMapper`].
#[derive(Clone, Copy, Debug)]
pub struct RbfConfig {
    /// Radial basis kernel. Default: [`RbfKernel::ThinPlateSpline`].
    pub kernel: RbfKernel,
    /// Linear polynomial augmentation mode. Default: [`PolynomialMode::Integrated`].
    pub polynomial: PolynomialMode,
    /// Optional non-negative Tikhonov diagonal regularization added to the
    /// RBF interpolation block `C_{AA}`. Default: `0.0`.
    pub regularization: f64,
}

impl Default for RbfConfig {
    fn default() -> Self {
        Self {
            kernel: RbfKernel::ThinPlateSpline,
            polynomial: PolynomialMode::Integrated,
            regularization: 0.0,
        }
    }
}

/// Rank-safe linear polynomial basis adapted to the affine dimension (0D, 1D,
/// 2D, or 3D) of a point set.
#[derive(Clone, Debug)]
struct PolyBasis {
    centroid: [f64; 3],
    inv_scale: f64,
    /// Indices of active coordinate axes (subset of `0, 1, 2`).
    active_axes: Vec<usize>,
}

impl PolyBasis {
    fn from_points(points: &[[f64; 3]]) -> Self {
        let n = points.len();
        let mut centroid = [0.0; 3];
        for p in points {
            centroid[0] += p[0];
            centroid[1] += p[1];
            centroid[2] += p[2];
        }
        let inv_n = 1.0 / (n as f64);
        centroid[0] *= inv_n;
        centroid[1] *= inv_n;
        centroid[2] *= inv_n;

        let mut max_r = 0.0_f64;
        for p in points {
            let r = dist3(*p, centroid);
            if r > max_r {
                max_r = r;
            }
        }
        if max_r <= 1e-14 {
            return Self {
                centroid,
                inv_scale: 1.0,
                active_axes: Vec::new(),
            };
        }
        let inv_scale = 1.0 / max_r;

        // Build centered, scaled coordinate columns and select linearly
        // independent canonical axes via Gram–Schmidt.
        let mut cols = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let mut col_norms = [0.0_f64; 3];
        for (i, p) in points.iter().enumerate() {
            for d in 0..3 {
                let v = (p[d] - centroid[d]) * inv_scale;
                cols[d][i] = v;
                col_norms[d] += v * v;
            }
        }
        for norm in &mut col_norms {
            *norm = norm.sqrt();
        }
        let max_col_norm = col_norms[0].max(col_norms[1]).max(col_norms[2]);
        let tol = 1e-10 * max_col_norm;

        let mut ortho: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut active_axes = Vec::with_capacity(3);
        for (d, col) in cols.iter().enumerate() {
            if col_norms[d] <= tol {
                continue;
            }
            let mut u = col.clone();
            for q in &ortho {
                let h: f64 = q.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                for (ui, &qi) in u.iter_mut().zip(q.iter()) {
                    *ui -= h * qi;
                }
            }
            let rem: f64 = u.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if rem > tol {
                let inv = 1.0 / rem;
                for ui in &mut u {
                    *ui *= inv;
                }
                ortho.push(u);
                active_axes.push(d);
            }
        }

        Self {
            centroid,
            inv_scale,
            active_axes,
        }
    }

    /// Number of polynomial basis functions (`1 + active_axes.len()`).
    fn dim(&self) -> usize {
        1 + self.active_axes.len()
    }

    /// Evaluate the polynomial basis row `[1, (x_{d_1}-c)/L, ...]` at point `p`.
    fn eval_row(&self, p: [f64; 3], out: &mut [f64]) {
        out[0] = 1.0;
        for (k, &d) in self.active_axes.iter().enumerate() {
            out[1 + k] = (p[d] - self.centroid[d]) * self.inv_scale;
        }
    }
}

/// Radial Basis Function (RBF) interface mapper between two mismatched grids.
///
/// Constructed from `from` (length `n_from`) to `to` (length `n_to`):
///
/// - [`map_consistent`](Self::map_consistent) interpolates an intensive field
///   `from -> to` (`u_to = M * u_from`). With [`PolynomialMode::Integrated`],
///   constant and linear fields are reproduced identically.
/// - [`map_conservative_adjoint`](Self::map_conservative_adjoint) maps an
///   extensive field `to -> from` using the exact algebraic transpose
///   `f_from = M^T * f_to`, conserving `sum(f_from) == sum(f_to)` to machine
///   precision and preserving virtual work `<u_to, f_to> == <u_from, f_from>`.
/// - [`map_conservative_adjoint_density`](Self::map_conservative_adjoint_density)
///   maps an intensive flux density `to -> from` with nodal/face areas so
///   `sum(q_from * a_from) == sum(q_to * a_to)`.
#[derive(Clone, Debug)]
pub struct RbfMapper {
    n_from: usize,
    n_to: usize,
    n_poly: usize,
    /// LU factorization of the symmetric `(n_from + n_poly) x (n_from + n_poly)`
    /// saddle-point matrix `S`.
    lu: DenseLu,
    /// Evaluation matrix `E` of shape `n_to x (n_from + n_poly)` stored
    /// row-major: `[C_{to, from} | P_{to}]`.
    eval_mat: Vec<f64>,
}

impl RbfMapper {
    /// Construct an RBF mapper whose consistent direction is `from -> to` and
    /// whose conservative adjoint direction is `to -> from`.
    pub fn new(
        from: &[[f64; 3]],
        to: &[[f64; 3]],
        config: RbfConfig,
    ) -> Result<Self, MappingError> {
        if from.is_empty() || to.is_empty() {
            return Err(MappingError::EmptyMesh);
        }
        config.kernel.validate()?;
        if !config.regularization.is_finite() || config.regularization < 0.0 {
            return Err(MappingError::InvalidParameter(
                "regularization must be finite and >= 0",
            ));
        }

        let n_from = from.len();
        let n_to = to.len();

        let poly = match config.polynomial {
            PolynomialMode::Integrated => Some(PolyBasis::from_points(from)),
            PolynomialMode::None => None,
        };
        let n_poly = poly.as_ref().map_or(0, PolyBasis::dim);
        let dim = n_from + n_poly;

        // Assemble symmetric saddle-point matrix S = [[C + lam*I, P], [P^T, 0]].
        let mut s = vec![0.0; dim * dim];
        for i in 0..n_from {
            s[i * dim + i] = config.kernel.eval(0.0) + config.regularization;
            for j in (i + 1)..n_from {
                let val = config.kernel.eval(dist3(from[i], from[j]));
                s[i * dim + j] = val;
                s[j * dim + i] = val;
            }
        }
        if let Some(ref pb) = poly {
            let mut row = vec![0.0; n_poly];
            for (i, &pt) in from.iter().enumerate() {
                pb.eval_row(pt, &mut row);
                for (k, &v) in row.iter().enumerate() {
                    s[i * dim + (n_from + k)] = v;
                    s[(n_from + k) * dim + i] = v;
                }
            }
        }

        let lu = DenseLu::factorize(s, dim)?;

        // Assemble evaluation matrix E = [C_{to, from} | P_{to}] (n_to x dim).
        let mut eval_mat = vec![0.0; n_to * dim];
        let mut poly_row = vec![0.0; n_poly];
        for (j, &pt_to) in to.iter().enumerate() {
            let base = j * dim;
            for (i, &pt_from) in from.iter().enumerate() {
                eval_mat[base + i] = config.kernel.eval(dist3(pt_to, pt_from));
            }
            if let Some(ref pb) = poly {
                pb.eval_row(pt_to, &mut poly_row);
                for (k, &v) in poly_row.iter().enumerate() {
                    eval_mat[base + n_from + k] = v;
                }
            }
        }

        Ok(Self {
            n_from,
            n_to,
            n_poly,
            lu,
            eval_mat,
        })
    }

    /// Number of vertices on the `from` (consistent-source) interface.
    pub fn n_from(&self) -> usize {
        self.n_from
    }

    /// Number of vertices on the `to` (consistent-target) interface.
    pub fn n_to(&self) -> usize {
        self.n_to
    }

    /// Consistent mapping (`from -> to`): interpolates an intensive field
    /// `u_to = M * u_from`.
    ///
    /// # Panics
    /// Panics if `from_values.len() != self.n_from()` or
    /// `to_values.len() != self.n_to()`.
    pub fn map_consistent(&self, from_values: &[f64], to_values: &mut [f64]) {
        assert_eq!(from_values.len(), self.n_from, "from_values length mismatch");
        assert_eq!(to_values.len(), self.n_to, "to_values length mismatch");
        let dim = self.n_from + self.n_poly;

        let mut rhs = vec![0.0; dim];
        rhs[..self.n_from].copy_from_slice(from_values);
        let coeffs = self.lu.solve(&rhs);

        for (j, dst) in to_values.iter_mut().enumerate() {
            let row = &self.eval_mat[j * dim..(j + 1) * dim];
            *dst = row.iter().zip(coeffs.iter()).map(|(&a, &b)| a * b).sum();
        }
    }

    /// Conservative adjoint mapping (`to -> from`): transfers an extensive
    /// quantity via the exact transpose `f_from = M^T * f_to`.
    ///
    /// With [`PolynomialMode::Integrated`], `sum(f_from) == sum(f_to)` holds
    /// to machine precision.
    ///
    /// # Panics
    /// Panics if `to_values.len() != self.n_to()` or
    /// `from_values.len() != self.n_from()`.
    pub fn map_conservative_adjoint(&self, to_values: &[f64], from_values: &mut [f64]) {
        assert_eq!(to_values.len(), self.n_to, "to_values length mismatch");
        assert_eq!(from_values.len(), self.n_from, "from_values length mismatch");
        let dim = self.n_from + self.n_poly;

        // rhs = E^T * to_values.
        let mut rhs = vec![0.0; dim];
        for (j, &val) in to_values.iter().enumerate() {
            let row = &self.eval_mat[j * dim..(j + 1) * dim];
            for (r, &e) in rhs.iter_mut().zip(row.iter()) {
                *r += e * val;
            }
        }

        // Since S is symmetric, S^{-T} = S^{-1}; taking the first n_from
        // components yields M^T * to_values.
        let sol = self.lu.solve(&rhs);
        from_values.copy_from_slice(&sol[..self.n_from]);
    }

    /// Conservative adjoint mapping for an intensive flux density (`to -> from`)
    /// given nodal/face area weights on both interfaces:
    ///
    /// `sum(from_flux * from_areas) == sum(to_flux * to_areas)`.
    ///
    /// # Panics
    /// Panics on slice length mismatches or non-positive `from_areas`.
    pub fn map_conservative_adjoint_density(
        &self,
        to_flux: &[f64],
        to_areas: &[f64],
        from_flux: &mut [f64],
        from_areas: &[f64],
    ) {
        assert_eq!(to_flux.len(), self.n_to, "to_flux length mismatch");
        assert_eq!(to_areas.len(), self.n_to, "to_areas length mismatch");
        assert_eq!(from_flux.len(), self.n_from, "from_flux length mismatch");
        assert_eq!(from_areas.len(), self.n_from, "from_areas length mismatch");

        let extensive_to: Vec<f64> = to_flux
            .iter()
            .zip(to_areas.iter())
            .map(|(&q, &a)| q * a)
            .collect();
        let mut extensive_from = vec![0.0; self.n_from];
        self.map_conservative_adjoint(&extensive_to, &mut extensive_from);

        for ((dst, &ext), &a) in from_flux
            .iter_mut()
            .zip(extensive_from.iter())
            .zip(from_areas.iter())
        {
            assert!(a > 0.0, "from_areas must be strictly positive, got {a}");
            *dst = ext / a;
        }
    }
}

// ──────────────────────── Nearest-Projection mapping ──────────────────────────

/// Fixed-capacity barycentric stencil for one projected target point (at most
/// 3 vertices for a triangle, 2 for an edge, 1 for a vertex fallback).
#[derive(Clone, Copy, Debug)]
struct ProjectionStencil {
    indices: [usize; 3],
    weights: [f64; 3],
    len: usize,
}

impl ProjectionStencil {
    fn vertex(idx: usize) -> Self {
        Self {
            indices: [idx, 0, 0],
            weights: [1.0, 0.0, 0.0],
            len: 1,
        }
    }

    fn edge(i0: usize, i1: usize, w0: f64, w1: f64) -> Self {
        Self {
            indices: [i0, i1, 0],
            weights: [w0, w1, 0.0],
            len: 2,
        }
    }

    fn triangle(i0: usize, i1: usize, i2: usize, w0: f64, w1: f64, w2: f64) -> Self {
        Self {
            indices: [i0, i1, i2],
            weights: [w0, w1, w2],
            len: 3,
        }
    }
}

/// Project point `p` onto segment `(a, b)`, returning `(dist_sq, w0, w1)`.
fn project_point_edge(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> (f64, f64, f64) {
    let ab = sub3(b, a);
    let len_sq = dot3(ab, ab);
    let t = if len_sq <= 1e-30 {
        0.0
    } else {
        (dot3(sub3(p, a), ab) / len_sq).clamp(0.0, 1.0)
    };
    let q = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    let d = sub3(p, q);
    (dot3(d, d), 1.0 - t, t)
}

/// Project point `p` onto triangle `(a, b, c)` via exact Voronoi-region test
/// (Ericson, *Real-Time Collision Detection*, Sec. 5.1.5), returning
/// `(dist_sq, w0, w1, w2)` with `w0, w1, w2 >= 0` and `w0 + w1 + w2 == 1`.
fn project_point_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> (f64, f64, f64, f64) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        let d = sub3(p, a);
        return (dot3(d, d), 1.0, 0.0, 0.0);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        let d = sub3(p, b);
        return (dot3(d, d), 0.0, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-30 {
            (d1 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        let d = sub3(p, q);
        return (dot3(d, d), 1.0 - v, v, 0.0);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        let d = sub3(p, c);
        return (dot3(d, d), 0.0, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-30 {
            (d2 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        let d = sub3(p, q);
        return (dot3(d, d), 1.0 - w, 0.0, w);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-30 {
            ((d4 - d3) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bc = sub3(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        let d = sub3(p, q);
        return (dot3(d, d), 0.0, 1.0 - w, w);
    }

    let denom = va + vb + vc;
    if denom.abs() <= 1e-30 {
        // Degenerate triangle: fall back to closest of the three edges.
        let (dab, wa0, wa1) = project_point_edge(p, a, b);
        let (dac, wb0, wb2) = project_point_edge(p, a, c);
        let (dbc, wc1, wc2) = project_point_edge(p, b, c);
        if dab <= dac && dab <= dbc {
            return (dab, wa0, wa1, 0.0);
        } else if dac <= dbc {
            return (dac, wb0, 0.0, wb2);
        } else {
            return (dbc, 0.0, wc1, wc2);
        }
    }

    let inv = 1.0 / denom;
    let v = (vb * inv).clamp(0.0, 1.0);
    let w = (vc * inv).clamp(0.0, 1.0);
    let u = (1.0 - v - w).max(0.0);
    let sum = u + v + w;
    let (u, v, w) = (u / sum, v / sum, w / sum);
    let q = [
        u * a[0] + v * b[0] + w * c[0],
        u * a[1] + v * b[1] + w * c[1],
        u * a[2] + v * b[2] + w * c[2],
    ];
    let d = sub3(p, q);
    (dot3(d, d), u, v, w)
}

/// Nearest-Projection interface mapper (preCICE `nearest-projection`).
///
/// Projects each `to` vertex orthogonally onto the closest element (edge or
/// triangle) of the `from` [`InterfaceMesh`] (falling back to nearest vertex if
/// `from` has no elements) and records its non-negative barycentric weights
/// (`sum w == 1`).
///
/// - [`map_consistent`](Self::map_consistent) interpolates `from -> to` with
///   second-order accuracy on smooth surfaces and exact reproduction of
///   constant and linear fields on the mesh.
/// - [`map_conservative_adjoint`](Self::map_conservative_adjoint) scatters
///   extensive quantities `to -> from` via the exact transpose of those
///   barycentric weights, conserving `sum(f_from) == sum(f_to)` identically,
///   preserving positivity/monotonicity, and satisfying exact virtual-work
///   adjointness `<u_to, f_to> == <u_from, f_from>`.
#[derive(Clone, Debug)]
pub struct NearestProjectionMapper {
    n_from: usize,
    n_to: usize,
    stencils: Vec<ProjectionStencil>,
}

impl NearestProjectionMapper {
    /// Construct a nearest-projection mapper from `from` mesh (with elements)
    /// to `to` vertex coordinates.
    pub fn new(from: &InterfaceMesh, to: &[[f64; 3]]) -> Result<Self, MappingError> {
        if from.is_empty() || to.is_empty() {
            return Err(MappingError::EmptyMesh);
        }

        let pts = from.points();
        let elems = from.elements();
        let mut stencils = Vec::with_capacity(to.len());

        for &p in to {
            let mut best_dist_sq = f64::INFINITY;
            let mut best_stencil = ProjectionStencil::vertex(0);

            if elems.is_empty() {
                for (i, &q) in pts.iter().enumerate() {
                    let d = sub3(p, q);
                    let d2 = dot3(d, d);
                    if d2 < best_dist_sq {
                        best_dist_sq = d2;
                        best_stencil = ProjectionStencil::vertex(i);
                    }
                }
            } else {
                for &elem in elems {
                    match elem {
                        InterfaceElement::Edge([i0, i1]) => {
                            let (d2, w0, w1) = project_point_edge(p, pts[i0], pts[i1]);
                            if d2 < best_dist_sq {
                                best_dist_sq = d2;
                                best_stencil = ProjectionStencil::edge(i0, i1, w0, w1);
                            }
                        }
                        InterfaceElement::Triangle([i0, i1, i2]) => {
                            let (d2, w0, w1, w2) =
                                project_point_triangle(p, pts[i0], pts[i1], pts[i2]);
                            if d2 < best_dist_sq {
                                best_dist_sq = d2;
                                best_stencil = ProjectionStencil::triangle(i0, i1, i2, w0, w1, w2);
                            }
                        }
                    }
                }
            }
            stencils.push(best_stencil);
        }

        Ok(Self {
            n_from: pts.len(),
            n_to: to.len(),
            stencils,
        })
    }

    /// Number of vertices on the `from` (consistent-source) interface.
    pub fn n_from(&self) -> usize {
        self.n_from
    }

    /// Number of vertices on the `to` (consistent-target) interface.
    pub fn n_to(&self) -> usize {
        self.n_to
    }

    /// Consistent mapping (`from -> to`): interpolates an intensive field using
    /// the projected barycentric weights.
    ///
    /// # Panics
    /// Panics if `from_values.len() != self.n_from()` or
    /// `to_values.len() != self.n_to()`.
    pub fn map_consistent(&self, from_values: &[f64], to_values: &mut [f64]) {
        assert_eq!(from_values.len(), self.n_from, "from_values length mismatch");
        assert_eq!(to_values.len(), self.n_to, "to_values length mismatch");

        for (dst, s) in to_values.iter_mut().zip(self.stencils.iter()) {
            let mut acc = 0.0;
            for k in 0..s.len {
                acc += s.weights[k] * from_values[s.indices[k]];
            }
            *dst = acc;
        }
    }

    /// Conservative adjoint mapping (`to -> from`): scatters an extensive
    /// quantity via the transpose of the barycentric projection weights.
    ///
    /// Overwrites `from_values` with the conservatively mapped totals so
    /// `sum(from_values) == sum(to_values)` to machine precision.
    ///
    /// # Panics
    /// Panics if `to_values.len() != self.n_to()` or
    /// `from_values.len() != self.n_from()`.
    pub fn map_conservative_adjoint(&self, to_values: &[f64], from_values: &mut [f64]) {
        assert_eq!(to_values.len(), self.n_to, "to_values length mismatch");
        assert_eq!(from_values.len(), self.n_from, "from_values length mismatch");

        from_values.fill(0.0);
        for (&val, s) in to_values.iter().zip(self.stencils.iter()) {
            for k in 0..s.len {
                from_values[s.indices[k]] += s.weights[k] * val;
            }
        }
    }

    /// Conservative adjoint mapping for an intensive flux density (`to -> from`)
    /// given nodal/face area weights on both interfaces:
    ///
    /// `sum(from_flux * from_areas) == sum(to_flux * to_areas)`.
    ///
    /// # Panics
    /// Panics on slice length mismatches or non-positive `from_areas`.
    pub fn map_conservative_adjoint_density(
        &self,
        to_flux: &[f64],
        to_areas: &[f64],
        from_flux: &mut [f64],
        from_areas: &[f64],
    ) {
        assert_eq!(to_flux.len(), self.n_to, "to_flux length mismatch");
        assert_eq!(to_areas.len(), self.n_to, "to_areas length mismatch");
        assert_eq!(from_flux.len(), self.n_from, "from_flux length mismatch");
        assert_eq!(from_areas.len(), self.n_from, "from_areas length mismatch");

        from_flux.fill(0.0);
        for ((&q, &a), s) in to_flux
            .iter()
            .zip(to_areas.iter())
            .zip(self.stencils.iter())
        {
            let ext = q * a;
            for k in 0..s.len {
                from_flux[s.indices[k]] += s.weights[k] * ext;
            }
        }
        for (dst, &a) in from_flux.iter_mut().zip(from_areas.iter()) {
            assert!(a > 0.0, "from_areas must be strictly positive, got {a}");
            *dst /= a;
        }
    }
}
