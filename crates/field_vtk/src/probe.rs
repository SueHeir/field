//! OpenFOAM-style point and line probe samplers (`probes` / `singleGraph`)
//! for structured grids and particle clouds.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{Result, VtkError};
use crate::vti::{vtk_index, Extent3D};
use crate::vtp::VtpCloud;

/// Spatial interpolation scheme for structured-grid probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterpolationMode {
    /// Nearest cell-center value (piecewise constant).
    Nearest,
    /// Cell-centered trilinear interpolation (reduces cleanly to bilinear/linear
    /// along 1-cell-thick axes, clamped on the outer half-cell fringe).
    #[default]
    Trilinear,
}

/// Lightweight view over a cell-centered structured Cartesian grid (or MPI
/// subdomain piece) for point and line probing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructuredGridView {
    /// Physical origin of global point `(0, 0, 0)`.
    pub origin: [f64; 3],
    /// Uniform grid spacing `(dx, dy, dz)`.
    pub spacing: [f64; 3],
    /// Point extent `[x0..=x1, y0..=y1, z0..=z1]` of this grid or rank piece.
    pub extent: Extent3D,
}

impl StructuredGridView {
    /// Construct a view for a full `(nx, ny, nz)` grid starting at `(0, 0, 0)`.
    pub fn new(nx: usize, ny: usize, nz: usize, origin: [f64; 3], spacing: [f64; 3]) -> Result<Self> {
        Self::with_extent(origin, spacing, Extent3D::from_cells(nx, ny, nz))
    }

    /// Construct a view for a general [`Extent3D`] (serial or MPI subdomain).
    pub fn with_extent(origin: [f64; 3], spacing: [f64; 3], extent: Extent3D) -> Result<Self> {
        if spacing.iter().any(|&d| !d.is_finite() || d <= 0.0) {
            return Err(VtkError::InvalidGeometry(format!(
                "grid spacing must be finite and positive, got {spacing:?}"
            )));
        }
        let [nx, ny, nz] = extent.cell_dims();
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(VtkError::InvalidExtent(
                "StructuredGridView requires at least 1 cell along each axis".into(),
            ));
        }
        Ok(Self {
            origin,
            spacing,
            extent,
        })
    }

    /// Physical bounding box `([xmin, ymin, zmin], [xmax, ymax, zmax])` of this view.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let lo = [
            self.origin[0] + self.extent.x0 as f64 * self.spacing[0],
            self.origin[1] + self.extent.y0 as f64 * self.spacing[1],
            self.origin[2] + self.extent.z0 as f64 * self.spacing[2],
        ];
        let hi = [
            self.origin[0] + self.extent.x1 as f64 * self.spacing[0],
            self.origin[1] + self.extent.y1 as f64 * self.spacing[1],
            self.origin[2] + self.extent.z1 as f64 * self.spacing[2],
        ];
        (lo, hi)
    }

    /// Returns `true` if `point` lies inside this view's physical bounding box
    /// (with a tiny floating-point tolerance `1e-12 * spacing` on the faces).
    pub fn contains(&self, point: [f64; 3]) -> bool {
        let (lo, hi) = self.bounds();
        for axis in 0..3 {
            let eps = 1e-12 * self.spacing[axis];
            if point[axis] < lo[axis] - eps || point[axis] > hi[axis] + eps {
                return false;
            }
        }
        true
    }

    /// Sample a cell-centered scalar field (in VTK `x`-fastest order) at `point`.
    ///
    /// Returns `None` if `point` is outside this view's bounding box or if
    /// `values.len() != self.extent.num_cells()`.
    pub fn sample_scalar(
        &self,
        values: &[f64],
        point: [f64; 3],
        mode: InterpolationMode,
    ) -> Option<f64> {
        if values.len() != self.extent.num_cells() || !self.contains(point) {
            return None;
        }
        let [nx, ny, nz] = self.extent.cell_dims();
        let (lo, _) = self.bounds();
        match mode {
            InterpolationMode::Nearest => {
                let ix = (((point[0] - lo[0]) / self.spacing[0]).floor() as isize)
                    .clamp(0, (nx - 1) as isize) as usize;
                let iy = (((point[1] - lo[1]) / self.spacing[1]).floor() as isize)
                    .clamp(0, (ny - 1) as isize) as usize;
                let iz = (((point[2] - lo[2]) / self.spacing[2]).floor() as isize)
                    .clamp(0, (nz - 1) as isize) as usize;
                Some(values[vtk_index(ix, iy, iz, nx, ny)])
            }
            InterpolationMode::Trilinear => {
                let (i0, i1, tx) = axis_interp(point[0], lo[0], self.spacing[0], nx);
                let (j0, j1, ty) = axis_interp(point[1], lo[1], self.spacing[1], ny);
                let (k0, k1, tz) = axis_interp(point[2], lo[2], self.spacing[2], nz);

                let c000 = values[vtk_index(i0, j0, k0, nx, ny)];
                let c100 = values[vtk_index(i1, j0, k0, nx, ny)];
                let c010 = values[vtk_index(i0, j1, k0, nx, ny)];
                let c110 = values[vtk_index(i1, j1, k0, nx, ny)];
                let c001 = values[vtk_index(i0, j0, k1, nx, ny)];
                let c101 = values[vtk_index(i1, j0, k1, nx, ny)];
                let c011 = values[vtk_index(i0, j1, k1, nx, ny)];
                let c111 = values[vtk_index(i1, j1, k1, nx, ny)];

                let c00 = c000 * (1.0 - tx) + c100 * tx;
                let c10 = c010 * (1.0 - tx) + c110 * tx;
                let c01 = c001 * (1.0 - tx) + c101 * tx;
                let c11 = c011 * (1.0 - tx) + c111 * tx;

                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;

                Some(c0 * (1.0 - tz) + c1 * tz)
            }
        }
    }

    /// Sample a cell-centered 3-vector field at `point`.
    pub fn sample_vector(
        &self,
        values: &[[f64; 3]],
        point: [f64; 3],
        mode: InterpolationMode,
    ) -> Option<[f64; 3]> {
        if values.len() != self.extent.num_cells() || !self.contains(point) {
            return None;
        }
        let [nx, ny, nz] = self.extent.cell_dims();
        let (lo, _) = self.bounds();
        match mode {
            InterpolationMode::Nearest => {
                let ix = (((point[0] - lo[0]) / self.spacing[0]).floor() as isize)
                    .clamp(0, (nx - 1) as isize) as usize;
                let iy = (((point[1] - lo[1]) / self.spacing[1]).floor() as isize)
                    .clamp(0, (ny - 1) as isize) as usize;
                let iz = (((point[2] - lo[2]) / self.spacing[2]).floor() as isize)
                    .clamp(0, (nz - 1) as isize) as usize;
                Some(values[vtk_index(ix, iy, iz, nx, ny)])
            }
            InterpolationMode::Trilinear => {
                let (i0, i1, tx) = axis_interp(point[0], lo[0], self.spacing[0], nx);
                let (j0, j1, ty) = axis_interp(point[1], lo[1], self.spacing[1], ny);
                let (k0, k1, tz) = axis_interp(point[2], lo[2], self.spacing[2], nz);

                let mut out = [0.0; 3];
                for c in 0..3 {
                    let c000 = values[vtk_index(i0, j0, k0, nx, ny)][c];
                    let c100 = values[vtk_index(i1, j0, k0, nx, ny)][c];
                    let c010 = values[vtk_index(i0, j1, k0, nx, ny)][c];
                    let c110 = values[vtk_index(i1, j1, k0, nx, ny)][c];
                    let c001 = values[vtk_index(i0, j0, k1, nx, ny)][c];
                    let c101 = values[vtk_index(i1, j0, k1, nx, ny)][c];
                    let c011 = values[vtk_index(i0, j1, k1, nx, ny)][c];
                    let c111 = values[vtk_index(i1, j1, k1, nx, ny)][c];

                    let c00 = c000 * (1.0 - tx) + c100 * tx;
                    let c10 = c010 * (1.0 - tx) + c110 * tx;
                    let c01 = c001 * (1.0 - tx) + c101 * tx;
                    let c11 = c011 * (1.0 - tx) + c111 * tx;

                    let c0 = c00 * (1.0 - ty) + c10 * ty;
                    let c1 = c01 * (1.0 - ty) + c11 * ty;
                    out[c] = c0 * (1.0 - tz) + c1 * tz;
                }
                Some(out)
            }
        }
    }
}

#[inline]
fn axis_interp(coord: f64, lo: f64, d: f64, n: usize) -> (usize, usize, f64) {
    if n <= 1 {
        return (0, 0, 0.0);
    }
    let u = ((coord - lo) / d - 0.5).clamp(0.0, (n - 1) as f64);
    let i0 = (u.floor() as usize).min(n - 2);
    let i1 = i0 + 1;
    let t = (u - i0 as f64).clamp(0.0, 1.0);
    (i0, i1, t)
}

/// Lightweight view over particle positions `&[[f64; 3]]` for probing DEM, SPH,
/// and peridynamics fields.
#[derive(Debug, Clone, Copy)]
pub struct ParticleCloudView<'a> {
    /// Particle coordinates `[x, y, z]`.
    pub positions: &'a [[f64; 3]],
}

impl<'a> ParticleCloudView<'a> {
    /// Wrap a slice of particle positions.
    pub const fn new(positions: &'a [[f64; 3]]) -> Self {
        Self { positions }
    }

    /// Sample the nearest particle within `max_radius` (or globally if `None`).
    pub fn sample_nearest(
        &self,
        values: &[f64],
        point: [f64; 3],
        max_radius: Option<f64>,
    ) -> Option<f64> {
        if values.len() != self.positions.len() || self.positions.is_empty() {
            return None;
        }
        let max_r2 = max_radius.map(|r| r * r).unwrap_or(f64::INFINITY);
        let mut best_r2 = max_r2;
        let mut best_idx = None;
        for (i, p) in self.positions.iter().enumerate() {
            let dx = p[0] - point[0];
            let dy = p[1] - point[1];
            let dz = p[2] - point[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 <= best_r2 {
                best_r2 = r2;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| values[i])
    }

    /// Sample a scalar field using a compact-support Wendland C2 Shepard kernel
    /// of support `radius`: `w(q) = (1 - q)^4 * (4q + 1)` for `q = r / radius < 1`.
    ///
    /// Reproduces constant fields exactly and returns `None` if no particle lies
    /// strictly inside `radius`.
    pub fn sample_kernel(&self, values: &[f64], point: [f64; 3], radius: f64) -> Option<f64> {
        if values.len() != self.positions.len() || !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let r2_max = radius * radius;
        let inv_r = 1.0 / radius;
        let mut w_sum = 0.0;
        let mut wf_sum = 0.0;
        for (p, &val) in self.positions.iter().zip(values.iter()) {
            let dx = p[0] - point[0];
            let dy = p[1] - point[1];
            let dz = p[2] - point[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < r2_max {
                let q = r2.sqrt() * inv_r;
                let omq = 1.0 - q;
                let w = omq * omq * omq * omq * (4.0 * q + 1.0);
                w_sum += w;
                wf_sum += w * val;
            }
        }
        if w_sum > 0.0 {
            Some(wf_sum / w_sum)
        } else {
            None
        }
    }

    /// Sample a 3-vector field using the same Wendland C2 Shepard kernel.
    pub fn sample_kernel_vector(
        &self,
        values: &[[f64; 3]],
        point: [f64; 3],
        radius: f64,
    ) -> Option<[f64; 3]> {
        if values.len() != self.positions.len() || !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        let r2_max = radius * radius;
        let inv_r = 1.0 / radius;
        let mut w_sum = 0.0;
        let mut wf = [0.0; 3];
        for (p, val) in self.positions.iter().zip(values.iter()) {
            let dx = p[0] - point[0];
            let dy = p[1] - point[1];
            let dz = p[2] - point[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 < r2_max {
                let q = r2.sqrt() * inv_r;
                let omq = 1.0 - q;
                let w = omq * omq * omq * omq * (4.0 * q + 1.0);
                w_sum += w;
                wf[0] += w * val[0];
                wf[1] += w * val[1];
                wf[2] += w * val[2];
            }
        }
        if w_sum > 0.0 {
            Some([wf[0] / w_sum, wf[1] / w_sum, wf[2] / w_sum])
        } else {
            None
        }
    }
}

/// Specification of a single named point probe.
#[derive(Debug, Clone, PartialEq)]
pub struct PointProbeSpec {
    /// Human-readable probe label (e.g. `"inlet_center"`).
    pub name: String,
    /// Physical probe coordinates `[x, y, z]`.
    pub position: [f64; 3],
}

/// OpenFOAM-style point probe set (`probes` function object) recording
/// time-series histories at fixed spatial coordinates.
#[derive(Debug, Clone)]
pub struct PointProbeSet {
    field_name: String,
    probes: Vec<PointProbeSpec>,
    history: Vec<(f64, Vec<Option<f64>>)>,
}

impl PointProbeSet {
    /// Create a new point probe set for `field_name`.
    pub fn new(field_name: impl Into<String>, probes: Vec<PointProbeSpec>) -> Self {
        Self {
            field_name: field_name.into(),
            probes,
            history: Vec::new(),
        }
    }

    /// Borrow the probe definitions.
    pub fn probes(&self) -> &[PointProbeSpec] {
        &self.probes
    }

    /// Borrow the recorded `(time, values)` history.
    pub fn history(&self) -> &[(f64, Vec<Option<f64>>)] {
        &self.history
    }

    /// Record a snapshot directly (e.g. after combining MPI rank samples).
    pub fn record(&mut self, time: f64, values: Vec<Option<f64>>) -> Result<()> {
        if values.len() != self.probes.len() {
            return Err(VtkError::DimensionMismatch {
                context: format!("PointProbeSet '{}'", self.field_name),
                expected: self.probes.len(),
                actual: values.len(),
            });
        }
        self.history.push((time, values));
        Ok(())
    }

    /// Sample a structured grid at `time` and append the snapshot to history.
    pub fn sample_structured(
        &mut self,
        time: f64,
        grid: &StructuredGridView,
        values: &[f64],
        mode: InterpolationMode,
    ) -> Vec<Option<f64>> {
        let row: Vec<Option<f64>> = self
            .probes
            .iter()
            .map(|p| grid.sample_scalar(values, p.position, mode))
            .collect();
        self.history.push((time, row.clone()));
        row
    }

    /// Sample a particle cloud at `time` using a Wendland C2 kernel of `radius`.
    pub fn sample_particles(
        &mut self,
        time: f64,
        cloud: &ParticleCloudView<'_>,
        values: &[f64],
        radius: f64,
    ) -> Vec<Option<f64>> {
        let row: Vec<Option<f64>> = self
            .probes
            .iter()
            .map(|p| cloud.sample_kernel(values, p.position, radius))
            .collect();
        self.history.push((time, row.clone()));
        row
    }

    /// Write an OpenFOAM-style whitespace-delimited probe table with `# Probe i (x y z)`
    /// header comments.
    pub fn write_openfoam_table<W: Write>(&self, writer: &mut W) -> Result<()> {
        for (i, p) in self.probes.iter().enumerate() {
            writeln!(
                writer,
                "# Probe {i} ({:.6e} {:.6e} {:.6e}) {}",
                p.position[0], p.position[1], p.position[2], p.name
            )?;
        }
        write!(writer, "# Time")?;
        for (i, p) in self.probes.iter().enumerate() {
            write!(writer, "  {}_{}", self.field_name, if p.name.is_empty() { i.to_string() } else { p.name.clone() })?;
        }
        writeln!(writer)?;
        for (t, row) in &self.history {
            write!(writer, "{t:.12e}")?;
            for val in row {
                match val {
                    Some(v) => write!(writer, "  {v:.12e}")?,
                    None => write!(writer, "  nan")?,
                }
            }
            writeln!(writer)?;
        }
        Ok(())
    }

    /// Write the recorded probe history to a file in OpenFOAM table format.
    pub fn write_openfoam_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_openfoam_table(&mut writer)?;
        writer.flush()?;
        Ok(())
    }
}

/// OpenFOAM-style line probe (`singleGraph` / `lineUniform` equivalent).
#[derive(Debug, Clone, PartialEq)]
pub struct LineProbe {
    /// Start point of the line segment.
    pub start: [f64; 3],
    /// End point of the line segment.
    pub end: [f64; 3],
    /// Sample coordinates along the line.
    pub points: Vec<[f64; 3]>,
    /// Cumulative arc-length coordinate `s` in `[0, L]`.
    pub arc_length: Vec<f64>,
}

impl LineProbe {
    /// Construct a uniformly spaced line probe with `num_samples >= 2` points
    /// from `start` to `end` (inclusive).
    pub fn uniform(start: [f64; 3], end: [f64; 3], num_samples: usize) -> Result<Self> {
        if num_samples < 2 {
            return Err(VtkError::InvalidConfig(
                "LineProbe::uniform requires num_samples >= 2".into(),
            ));
        }
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let dz = end[2] - start[2];
        let length = (dx * dx + dy * dy + dz * dz).sqrt();

        let mut points = Vec::with_capacity(num_samples);
        let mut arc_length = Vec::with_capacity(num_samples);
        let denom = (num_samples - 1) as f64;
        for i in 0..num_samples {
            let f = i as f64 / denom;
            points.push([start[0] + f * dx, start[1] + f * dy, start[2] + f * dz]);
            arc_length.push(f * length);
        }
        Ok(Self {
            start,
            end,
            points,
            arc_length,
        })
    }

    /// Sample one or more named scalar fields on a [`StructuredGridView`].
    pub fn sample_structured_scalars(
        &self,
        grid: &StructuredGridView,
        fields: &[(&str, &[f64])],
        mode: InterpolationMode,
    ) -> Result<LineSample> {
        let mut sampled_fields = Vec::with_capacity(fields.len());
        for &(name, data) in fields {
            if data.len() != grid.extent.num_cells() {
                return Err(VtkError::DimensionMismatch {
                    context: format!("LineProbe structured field '{name}'"),
                    expected: grid.extent.num_cells(),
                    actual: data.len(),
                });
            }
            let vals: Vec<Option<f64>> = self
                .points
                .iter()
                .map(|&pt| grid.sample_scalar(data, pt, mode))
                .collect();
            sampled_fields.push((name.to_string(), vals));
        }
        Ok(LineSample {
            arc_length: self.arc_length.clone(),
            points: self.points.clone(),
            fields: sampled_fields,
        })
    }

    /// Sample one or more named scalar fields on a [`ParticleCloudView`] using
    /// a Wendland C2 Shepard kernel of support `radius`.
    pub fn sample_particle_scalars(
        &self,
        cloud: &ParticleCloudView<'_>,
        fields: &[(&str, &[f64])],
        radius: f64,
    ) -> Result<LineSample> {
        let mut sampled_fields = Vec::with_capacity(fields.len());
        for &(name, data) in fields {
            if data.len() != cloud.positions.len() {
                return Err(VtkError::DimensionMismatch {
                    context: format!("LineProbe particle field '{name}'"),
                    expected: cloud.positions.len(),
                    actual: data.len(),
                });
            }
            let vals: Vec<Option<f64>> = self
                .points
                .iter()
                .map(|&pt| cloud.sample_kernel(data, pt, radius))
                .collect();
            sampled_fields.push((name.to_string(), vals));
        }
        Ok(LineSample {
            arc_length: self.arc_length.clone(),
            points: self.points.clone(),
            fields: sampled_fields,
        })
    }
}

/// Result of sampling one or more fields along a [`LineProbe`].
#[derive(Debug, Clone, PartialEq)]
pub struct LineSample {
    /// Arc-length coordinates `s`.
    pub arc_length: Vec<f64>,
    /// Physical sample coordinates `[x, y, z]`.
    pub points: Vec<[f64; 3]>,
    /// Named sampled scalar arrays (`None` where a point fell outside the local rank).
    pub fields: Vec<(String, Vec<Option<f64>>)>,
}

impl LineSample {
    /// Combine two partial line samples (e.g. from different MPI ranks):
    /// wherever `self` has `None`, take the value from `other`.
    pub fn merge_mpi(&self, other: &Self) -> Result<Self> {
        if self.points.len() != other.points.len() || self.fields.len() != other.fields.len() {
            return Err(VtkError::DimensionMismatch {
                context: "LineSample::merge_mpi".into(),
                expected: self.points.len(),
                actual: other.points.len(),
            });
        }
        let mut merged = Vec::with_capacity(self.fields.len());
        for ((name_a, vals_a), (name_b, vals_b)) in self.fields.iter().zip(other.fields.iter()) {
            if name_a != name_b {
                return Err(VtkError::InvalidConfig(format!(
                    "LineSample::merge_mpi field name mismatch: '{name_a}' vs '{name_b}'"
                )));
            }
            let combined: Vec<Option<f64>> = vals_a
                .iter()
                .zip(vals_b.iter())
                .map(|(&a, &b)| a.or(b))
                .collect();
            merged.push((name_a.clone(), combined));
        }
        Ok(Self {
            arc_length: self.arc_length.clone(),
            points: self.points.clone(),
            fields: merged,
        })
    }

    /// Export this line sample as a CSV table (`s,x,y,z,<field1>,...`).
    pub fn write_csv<W: Write>(&self, writer: &mut W) -> Result<()> {
        write!(writer, "s,x,y,z")?;
        for (name, _) in &self.fields {
            write!(writer, ",{name}")?;
        }
        writeln!(writer)?;
        for i in 0..self.points.len() {
            let p = self.points[i];
            write!(
                writer,
                "{:.12e},{:.12e},{:.12e},{:.12e}",
                self.arc_length[i], p[0], p[1], p[2]
            )?;
            for (_, vals) in &self.fields {
                match vals[i] {
                    Some(v) => write!(writer, ",{v:.12e}")?,
                    None => write!(writer, ",nan")?,
                }
            }
            writeln!(writer)?;
        }
        Ok(())
    }

    /// Write this line sample as a CSV file on disk.
    pub fn write_csv_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_csv(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Convert this sampled line into a [`VtpCloud`] polyline so it can be
    /// overlaid directly in ParaView alongside `.vti`/`.vtp` datasets.
    pub fn to_vtp(&self) -> Result<VtpCloud> {
        let lines: Vec<(usize, usize)> = (0..self.points.len().saturating_sub(1))
            .map(|i| (i, i + 1))
            .collect();
        let mut cloud = VtpCloud::with_lines(self.points.clone(), lines)?;
        cloud.add_point_scalar_f64("arc_length", self.arc_length.clone())?;
        for (name, vals) in &self.fields {
            let dense: Vec<f64> = vals.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
            cloud.add_point_scalar_f64(name.clone(), dense)?;
        }
        Ok(cloud)
    }
}
