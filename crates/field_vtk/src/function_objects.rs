//! OpenFOAM-style function objects and runtime diagnostics:
//! - [`FieldMinMax`] (`fieldMinMax`)
//! - [`VolumeIntegral`] (`volFieldValue` / integral + L1/L2 + volume average)
//! - [`SurfaceForce`] & [`ForceCoeffs`] (`forces` / `forceCoeffs`)
//! - [`ResidualTracker`] (`residuals` L1/L2/Linf + convergence check)
//! - [`TimeSeriesLogger`] (flushable CSV diagnostic log)
//!
//! All reduction structs provide an associative [`merge`](FieldMinMax::merge)
//! method so partial per-rank diagnostics can be combined across MPI ranks
//! without depending on an MPI crate.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{Result, VtkError};

/// OpenFOAM `fieldMinMax`-equivalent summary over a scalar field (or vector
/// magnitude), with optional coordinates of the extrema.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldMinMax {
    /// Minimum value observed (`+inf` if `count == 0`).
    pub min: f64,
    /// Maximum value observed (`-inf` if `count == 0`).
    pub max: f64,
    /// Location of the minimum value, if coordinates were supplied.
    pub min_location: Option<[f64; 3]>,
    /// Location of the maximum value, if coordinates were supplied.
    pub max_location: Option<[f64; 3]>,
    /// Sum of values (for mean calculation across MPI merges).
    pub sum: f64,
    /// Sum of squares (for RMS / L2 calculation across MPI merges).
    pub sum_sq: f64,
    /// Number of samples accumulated.
    pub count: usize,
}

impl FieldMinMax {
    /// Empty identity element for reductions.
    pub const fn empty() -> Self {
        Self {
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            min_location: None,
            max_location: None,
            sum: 0.0,
            sum_sq: 0.0,
            count: 0,
        }
    }

    /// Compute min/max/mean/RMS over a scalar slice, with optional per-element
    /// coordinates.
    pub fn from_scalars(values: &[f64], locations: Option<&[[f64; 3]]>) -> Result<Self> {
        if let Some(locs) = locations {
            if locs.len() != values.len() {
                return Err(VtkError::DimensionMismatch {
                    context: "FieldMinMax locations vs values".into(),
                    expected: values.len(),
                    actual: locs.len(),
                });
            }
        }
        let mut acc = Self::empty();
        for (i, &v) in values.iter().enumerate() {
            let loc = locations.map(|l| l[i]);
            if v < acc.min {
                acc.min = v;
                acc.min_location = loc;
            }
            if v > acc.max {
                acc.max = v;
                acc.max_location = loc;
            }
            acc.sum += v;
            acc.sum_sq += v * v;
            acc.count += 1;
        }
        Ok(acc)
    }

    /// Compute min/max/mean/RMS over the Euclidean magnitudes of a 3-vector slice.
    pub fn from_vector_magnitudes(
        vectors: &[[f64; 3]],
        locations: Option<&[[f64; 3]]>,
    ) -> Result<Self> {
        let mags: Vec<f64> = vectors
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .collect();
        Self::from_scalars(&mags, locations)
    }

    /// Arithmetic mean (`NaN` if `count == 0`).
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            self.sum / self.count as f64
        }
    }

    /// Root-mean-square value (`NaN` if `count == 0`).
    pub fn rms(&self) -> f64 {
        if self.count == 0 {
            f64::NAN
        } else {
            (self.sum_sq / self.count as f64).sqrt()
        }
    }

    /// Combine two partial reductions (e.g. from different MPI ranks).
    pub fn merge(&self, other: &Self) -> Self {
        let (min, min_location) = if other.min < self.min {
            (other.min, other.min_location)
        } else {
            (self.min, self.min_location)
        };
        let (max, max_location) = if other.max > self.max {
            (other.max, other.max_location)
        } else {
            (self.max, self.max_location)
        };
        Self {
            min,
            max,
            min_location,
            max_location,
            sum: self.sum + other.sum,
            sum_sq: self.sum_sq + other.sum_sq,
            count: self.count + other.count,
        }
    }
}

/// OpenFOAM `volFieldValue`-equivalent volume integral and norms over a mesh or
/// particle-volume distribution.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VolumeIntegral {
    /// Total integrated volume $\int_\Omega dV$.
    pub volume: f64,
    /// Signed integral $\int_\Omega \phi \, dV$.
    pub integral: f64,
    /// $L_1$ volume integral $\int_\Omega |\phi| \, dV$.
    pub l1_integral: f64,
    /// Squared $L_2$ volume integral $\int_\Omega \phi^2 \, dV$.
    pub l2_sq_integral: f64,
}

impl VolumeIntegral {
    /// Compute volume integrals using a constant cell/particle volume `dv`.
    pub fn from_uniform_volume(values: &[f64], dv: f64) -> Result<Self> {
        if !dv.is_finite() || dv < 0.0 {
            return Err(VtkError::InvalidGeometry(format!(
                "cell volume must be finite and non-negative, got {dv}"
            )));
        }
        let mut acc = Self::default();
        for &v in values {
            acc.volume += dv;
            acc.integral += v * dv;
            acc.l1_integral += v.abs() * dv;
            acc.l2_sq_integral += v * v * dv;
        }
        Ok(acc)
    }

    /// Compute volume integrals using per-cell or per-particle volumes.
    pub fn from_volumes(values: &[f64], volumes: &[f64]) -> Result<Self> {
        if values.len() != volumes.len() {
            return Err(VtkError::DimensionMismatch {
                context: "VolumeIntegral values vs volumes".into(),
                expected: values.len(),
                actual: volumes.len(),
            });
        }
        let mut acc = Self::default();
        for (&v, &dv) in values.iter().zip(volumes.iter()) {
            acc.volume += dv;
            acc.integral += v * dv;
            acc.l1_integral += v.abs() * dv;
            acc.l2_sq_integral += v * v * dv;
        }
        Ok(acc)
    }

    /// Volume-weighted average $\frac{1}{V} \int_\Omega \phi \, dV$.
    pub fn volume_average(&self) -> f64 {
        if self.volume > 0.0 {
            self.integral / self.volume
        } else {
            f64::NAN
        }
    }

    /// Continuous $L_2$ norm $\left(\int_\Omega \phi^2 \, dV\right)^{1/2}$.
    pub fn l2_norm(&self) -> f64 {
        self.l2_sq_integral.sqrt()
    }

    /// Combine two partial volume integrals (e.g. across MPI ranks).
    pub fn merge(&self, other: &Self) -> Self {
        Self {
            volume: self.volume + other.volume,
            integral: self.integral + other.integral,
            l1_integral: self.l1_integral + other.l1_integral,
            l2_sq_integral: self.l2_sq_integral + other.l2_sq_integral,
        }
    }
}

/// Integrated surface pressure + viscous force and moment (OpenFOAM `forces`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurfaceForce {
    /// Net pressure force vector $\mathbf{F}_p = \sum (p - p_\text{ref}) \mathbf{n} A$.
    pub pressure_force: [f64; 3],
    /// Net viscous/shear force vector $\mathbf{F}_v = \sum \boldsymbol{\tau}_w A$.
    pub viscous_force: [f64; 3],
    /// Net moment about the reference point $\mathbf{M} = \sum (\mathbf{x} - \mathbf{x}_\text{ref}) \times (\mathbf{f}_p + \mathbf{f}_v)$.
    pub moment: [f64; 3],
}

impl SurfaceForce {
    /// Integrate surface forces and moments over boundary faces.
    ///
    /// - `face_centers`: face centroids `[x, y, z]`
    /// - `face_normals`: unit normals pointing *into* the solid body (so
    ///   positive pressure pushes along `+n`)
    /// - `face_areas`: face surface areas
    /// - `pressures`: face static pressures
    /// - `wall_shear`: optional viscous traction vectors `[tx, ty, tz]` per face
    /// - `p_ref`: reference pressure subtracted from `pressures`
    /// - `moment_origin`: reference point for moment integration
    pub fn integrate(
        face_centers: &[[f64; 3]],
        face_normals: &[[f64; 3]],
        face_areas: &[f64],
        pressures: &[f64],
        wall_shear: Option<&[[f64; 3]]>,
        p_ref: f64,
        moment_origin: [f64; 3],
    ) -> Result<Self> {
        let n = face_centers.len();
        if face_normals.len() != n || face_areas.len() != n || pressures.len() != n {
            return Err(VtkError::DimensionMismatch {
                context: "SurfaceForce face arrays".into(),
                expected: n,
                actual: face_normals.len().min(face_areas.len()).min(pressures.len()),
            });
        }
        if let Some(tau) = wall_shear {
            if tau.len() != n {
                return Err(VtkError::DimensionMismatch {
                    context: "SurfaceForce wall_shear".into(),
                    expected: n,
                    actual: tau.len(),
                });
            }
        }

        let mut acc = Self::default();
        for i in 0..n {
            let area = face_areas[i];
            let dp = pressures[i] - p_ref;
            let n_vec = face_normals[i];
            let fp = [dp * n_vec[0] * area, dp * n_vec[1] * area, dp * n_vec[2] * area];
            let fv = match wall_shear {
                Some(tau) => [tau[i][0] * area, tau[i][1] * area, tau[i][2] * area],
                None => [0.0; 3],
            };
            let ft = [fp[0] + fv[0], fp[1] + fv[1], fp[2] + fv[2]];
            let r = [
                face_centers[i][0] - moment_origin[0],
                face_centers[i][1] - moment_origin[1],
                face_centers[i][2] - moment_origin[2],
            ];
            let m = cross3(r, ft);
            for c in 0..3 {
                acc.pressure_force[c] += fp[c];
                acc.viscous_force[c] += fv[c];
                acc.moment[c] += m[c];
            }
        }
        Ok(acc)
    }

    /// Total force vector $\mathbf{F} = \mathbf{F}_p + \mathbf{F}_v$.
    pub fn total_force(&self) -> [f64; 3] {
        [
            self.pressure_force[0] + self.viscous_force[0],
            self.pressure_force[1] + self.viscous_force[1],
            self.pressure_force[2] + self.viscous_force[2],
        ]
    }

    /// Combine two partial surface force integrals (e.g. across MPI ranks).
    pub fn merge(&self, other: &Self) -> Self {
        Self {
            pressure_force: [
                self.pressure_force[0] + other.pressure_force[0],
                self.pressure_force[1] + other.pressure_force[1],
                self.pressure_force[2] + other.pressure_force[2],
            ],
            viscous_force: [
                self.viscous_force[0] + other.viscous_force[0],
                self.viscous_force[1] + other.viscous_force[1],
                self.viscous_force[2] + other.viscous_force[2],
            ],
            moment: [
                self.moment[0] + other.moment[0],
                self.moment[1] + other.moment[1],
                self.moment[2] + other.moment[2],
            ],
        }
    }

    /// Convert integrated forces into dimensionless [`ForceCoeffs`] ($C_d, C_l, C_m$).
    pub fn coefficients(&self, config: &ForceCoeffsConfig) -> Result<ForceCoeffs> {
        let q_inf = 0.5 * config.rho_ref * config.u_ref * config.u_ref;
        let denom_f = q_inf * config.area_ref;
        let denom_m = denom_f * config.length_ref;
        if !denom_f.is_finite() || denom_f <= 0.0 || !denom_m.is_finite() || denom_m <= 0.0 {
            return Err(VtkError::InvalidConfig(
                "ForceCoeffsConfig requires positive rho_ref, u_ref, area_ref, length_ref".into(),
            ));
        }
        let f = self.total_force();
        let drag = dot3(f, config.drag_dir);
        let lift = dot3(f, config.lift_dir);
        let pitch_dir = cross3(config.drag_dir, config.lift_dir);
        let pitch_moment = dot3(self.moment, pitch_dir);
        Ok(ForceCoeffs {
            cd: drag / denom_f,
            cl: lift / denom_f,
            cm: pitch_moment / denom_m,
            cd_pressure: dot3(self.pressure_force, config.drag_dir) / denom_f,
            cd_viscous: dot3(self.viscous_force, config.drag_dir) / denom_f,
        })
    }
}

/// Reference scaling and axes for [`ForceCoeffs`] (OpenFOAM `forceCoeffs`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceCoeffsConfig {
    /// Reference density $\rho_\infty$.
    pub rho_ref: f64,
    /// Reference speed $U_\infty$.
    pub u_ref: f64,
    /// Reference area $A_\text{ref}$.
    pub area_ref: f64,
    /// Reference length $L_\text{ref}$ (chord/diameter) for $C_m$.
    pub length_ref: f64,
    /// Unit vector in the drag direction.
    pub drag_dir: [f64; 3],
    /// Unit vector in the lift direction.
    pub lift_dir: [f64; 3],
}

/// Dimensionless aerodynamic/hydrodynamic force coefficients ($C_d, C_l, C_m$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceCoeffs {
    /// Total drag coefficient $C_d$.
    pub cd: f64,
    /// Total lift coefficient $C_l$.
    pub cl: f64,
    /// Pitching moment coefficient $C_m$ about `drag_dir x lift_dir`.
    pub cm: f64,
    /// Pressure drag contribution $C_{d,p}$.
    pub cd_pressure: f64,
    /// Viscous drag contribution $C_{d,v}$.
    pub cd_viscous: f64,
}

/// Residual snapshot for one solver step/iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualNorms {
    /// Iteration or timestep index.
    pub step: usize,
    /// Physical or pseudo time.
    pub time: f64,
    /// Mean absolute residual ($L_1 / N$).
    pub l1: f64,
    /// Root-mean-square residual ($L_2 / \sqrt{N}$).
    pub l2: f64,
    /// Maximum absolute residual ($L_\infty$).
    pub linf: f64,
}

/// OpenFOAM-style solver residual tracker with initial-residual normalization
/// and convergence checking.
#[derive(Debug, Clone)]
pub struct ResidualTracker {
    field_name: String,
    history: Vec<ResidualNorms>,
}

impl ResidualTracker {
    /// Create a residual tracker for `field_name`.
    pub fn new(field_name: impl Into<String>) -> Self {
        Self {
            field_name: field_name.into(),
            history: Vec::new(),
        }
    }

    /// Compute and record `(L1, L2, Linf)` norms from a residual slice `r`.
    pub fn record_slice(&mut self, step: usize, time: f64, residual: &[f64]) -> ResidualNorms {
        let n = residual.len();
        if n == 0 {
            let norms = ResidualNorms {
                step,
                time,
                l1: 0.0,
                l2: 0.0,
                linf: 0.0,
            };
            self.history.push(norms);
            return norms;
        }
        let mut sum_abs = 0.0;
        let mut sum_sq = 0.0;
        let mut max_abs = 0.0_f64;
        for &v in residual {
            let a = v.abs();
            sum_abs += a;
            sum_sq += a * a;
            if a > max_abs {
                max_abs = a;
            }
        }
        let norms = ResidualNorms {
            step,
            time,
            l1: sum_abs / n as f64,
            l2: (sum_sq / n as f64).sqrt(),
            linf: max_abs,
        };
        self.history.push(norms);
        norms
    }

    /// Record pre-reduced norms (e.g. after MPI all-reduce across ranks).
    pub fn record_norms(&mut self, norms: ResidualNorms) {
        self.history.push(norms);
    }

    /// Field name tracked.
    pub fn field_name(&self) -> &str {
        &self.field_name
    }

    /// Full residual history.
    pub fn history(&self) -> &[ResidualNorms] {
        &self.history
    }

    /// Latest recorded residual norms, if any.
    pub fn latest(&self) -> Option<ResidualNorms> {
        self.history.last().copied()
    }

    /// Ratio of latest `l2` residual to initial `l2` residual (returns `None` if
    /// history is empty or initial `l2 == 0.0`).
    pub fn relative_l2(&self) -> Option<f64> {
        let first = self.history.first()?.l2;
        let last = self.history.last()?.l2;
        if first > 0.0 {
            Some(last / first)
        } else {
            None
        }
    }

    /// Returns `true` if the latest `l2` residual is strictly below `abs_tol`
    /// OR the relative `l2` drop is below `rel_tol`.
    pub fn is_converged(&self, abs_tol: f64, rel_tol: f64) -> bool {
        let Some(last) = self.latest() else {
            return false;
        };
        if last.l2 <= abs_tol {
            return true;
        }
        self.relative_l2().is_some_and(|r| r <= rel_tol)
    }

    /// Write residual history to CSV (`step,time,l1,l2,linf`).
    pub fn write_csv<W: Write>(&self, writer: &mut W) -> Result<()> {
        writeln!(writer, "step,time,l1,l2,linf")?;
        for r in &self.history {
            writeln!(
                writer,
                "{},{:.12e},{:.12e},{:.12e},{:.12e}",
                r.step, r.time, r.l1, r.l2, r.linf
            )?;
        }
        Ok(())
    }
}

/// Flushable CSV logger for arbitrary per-step function-object diagnostics.
pub struct TimeSeriesLogger {
    writer: BufWriter<File>,
    num_columns: usize,
}

impl TimeSeriesLogger {
    /// Create a CSV file at `path` and write the header row immediately.
    pub fn create(path: impl AsRef<Path>, columns: &[&str]) -> Result<Self> {
        if columns.is_empty() {
            return Err(VtkError::InvalidConfig(
                "TimeSeriesLogger requires at least one column".into(),
            ));
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "{}", columns.join(","))?;
        writer.flush()?;
        Ok(Self {
            writer,
            num_columns: columns.len(),
        })
    }

    /// Append one row of `f64` values and flush so live runs can be monitored.
    pub fn write_row(&mut self, values: &[f64]) -> Result<()> {
        if values.len() != self.num_columns {
            return Err(VtkError::DimensionMismatch {
                context: "TimeSeriesLogger row".into(),
                expected: self.num_columns,
                actual: values.len(),
            });
        }
        for (i, &v) in values.iter().enumerate() {
            if i > 0 {
                write!(self.writer, ",")?;
            }
            write!(self.writer, "{v:.12e}")?;
        }
        writeln!(self.writer)?;
        self.writer.flush()?;
        Ok(())
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
