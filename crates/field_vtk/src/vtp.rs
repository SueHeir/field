//! VTK XML PolyData (`.vtp`) and Parallel PolyData (`.pvtp`) writers for
//! Lagrangian particle clouds, DEM/SPH/peridynamics states, and optional
//! bond/contact line segments.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::array::{
    escape_xml_attr, write_appended_data, write_data_array_xml, ArrayDescriptor, BinaryEncoding,
    DataArray, DataValues,
};
use crate::error::{Result, VtkError};
use crate::vti::write_p_data_array;

/// Particle cloud / polydata dataset written to `.vtp` (VTK XML `PolyData`).
///
/// Designed for particle methods (`dirt`, `dev_soil_sph`, `dev_soil_peri`) and
/// Lagrangian tracers / probe geometries in `field`.
///
/// - When [`lines`](Self::lines) is empty, `<Verts>` is automatically emitted
///   with one 1-vertex cell per particle so ParaView renders the cloud
///   immediately in Points/Surface mode and supports Threshold/Clip/Glyph
///   filters.
/// - When [`lines`](Self::lines) is non-empty (e.g. peridynamic bonds or DEM
///   contact force chains), `<Lines>` is emitted with 2-point segments and
///   [`cell_data`](Self::cell_data) attaches per-line attributes (such as bond
///   damage or contact force magnitude).
#[derive(Debug, Clone, PartialEq)]
pub struct VtpCloud {
    /// Particle / vertex coordinates `[x, y, z]`.
    pub positions: Vec<[f64; 3]>,
    /// Optional 2-point line segments `(i, j)` indexing into `positions`.
    pub lines: Vec<(usize, usize)>,
    /// Per-point data arrays (`len_tuples() == positions.len()`).
    pub point_data: Vec<DataArray>,
    /// Per-cell data arrays (`len_tuples() == lines.len()` if `lines` is
    /// non-empty, otherwise `len_tuples() == positions.len()`).
    pub cell_data: Vec<DataArray>,
    /// Optional dataset-level metadata arrays (e.g., `TimeValue`).
    pub field_data: Vec<DataArray>,
}

impl VtpCloud {
    /// Create a particle cloud from `[x, y, z]` coordinates.
    pub fn new(positions: Vec<[f64; 3]>) -> Self {
        Self {
            positions,
            lines: Vec::new(),
            point_data: Vec::new(),
            cell_data: Vec::new(),
            field_data: Vec::new(),
        }
    }

    /// Create a line-segment polydata cloud (e.g. bonds, contact chains, or
    /// probe lines), validating that all endpoint indices are in bounds.
    pub fn with_lines(positions: Vec<[f64; 3]>, lines: Vec<(usize, usize)>) -> Result<Self> {
        let n = positions.len();
        for &(a, b) in &lines {
            if a >= n || b >= n {
                return Err(VtkError::InvalidGeometry(format!(
                    "line endpoint ({a}, {b}) out of bounds for {n} points"
                )));
            }
        }
        Ok(Self {
            positions,
            lines,
            point_data: Vec::new(),
            cell_data: Vec::new(),
            field_data: Vec::new(),
        })
    }

    /// Number of points (particles) in this cloud.
    pub fn num_points(&self) -> usize {
        self.positions.len()
    }

    /// Number of cells (lines if `lines` is non-empty, otherwise vertex cells).
    pub fn num_cells(&self) -> usize {
        if self.lines.is_empty() {
            self.positions.len()
        } else {
            self.lines.len()
        }
    }

    /// Attach a per-point [`DataArray`], validating its tuple count.
    pub fn add_point_data(&mut self, array: DataArray) -> Result<&mut Self> {
        let expected = self.positions.len();
        let actual = array.len_tuples();
        if actual != expected {
            return Err(VtkError::DimensionMismatch {
                context: format!("VtpCloud point array '{}'", array.name),
                expected,
                actual,
            });
        }
        self.point_data.push(array);
        Ok(self)
    }

    /// Convenience helper to attach a per-point scalar `f64` field.
    pub fn add_point_scalar_f64(
        &mut self,
        name: impl Into<String>,
        values: Vec<f64>,
    ) -> Result<&mut Self> {
        self.add_point_data(DataArray::scalar_f64(name, values))
    }

    /// Convenience helper to attach a per-point 3-vector `f64` field.
    pub fn add_point_vector_f64(
        &mut self,
        name: impl Into<String>,
        vectors: &[[f64; 3]],
    ) -> Result<&mut Self> {
        self.add_point_data(DataArray::vector_f64(name, vectors))
    }

    /// Attach a per-cell [`DataArray`], validating its tuple count against
    /// [`num_cells`](Self::num_cells).
    pub fn add_cell_data(&mut self, array: DataArray) -> Result<&mut Self> {
        let expected = self.num_cells();
        let actual = array.len_tuples();
        if actual != expected {
            return Err(VtkError::DimensionMismatch {
                context: format!("VtpCloud cell array '{}'", array.name),
                expected,
                actual,
            });
        }
        self.cell_data.push(array);
        Ok(self)
    }

    /// Convenience helper to attach a per-cell scalar `f64` field.
    pub fn add_cell_scalar_f64(
        &mut self,
        name: impl Into<String>,
        values: Vec<f64>,
    ) -> Result<&mut Self> {
        self.add_cell_data(DataArray::scalar_f64(name, values))
    }

    /// Attach a `TimeValue` field-data entry recognized by ParaView.
    pub fn add_time_value(&mut self, time: f64) -> &mut Self {
        self.field_data
            .push(DataArray::scalar_f64("TimeValue", vec![time]));
        self
    }

    /// Attach an arbitrary dataset-level `<FieldData>` array.
    pub fn add_field_data(&mut self, array: DataArray) -> &mut Self {
        self.field_data.push(array);
        self
    }

    /// Serialize this `.vtp` dataset to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: &mut W, encoding: BinaryEncoding) -> Result<()> {
        let n_pts = self.positions.len();
        let emit_verts = self.lines.is_empty();
        let n_verts = if emit_verts { n_pts } else { 0 };
        let n_lines = self.lines.len();
        let mut appended = Vec::new();

        writeln!(writer, "<?xml version=\"1.0\"?>")?;
        writeln!(
            writer,
            "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"
        )?;
        writeln!(writer, "  <PolyData>")?;

        if !self.field_data.is_empty() {
            writeln!(writer, "    <FieldData>")?;
            for arr in &self.field_data {
                write_data_array_xml(
                    writer,
                    "      ",
                    Some(&arr.name),
                    arr.num_components,
                    &arr.values,
                    encoding,
                    &mut appended,
                )?;
            }
            writeln!(writer, "    </FieldData>")?;
        }

        writeln!(
            writer,
            "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfVerts=\"{n_verts}\" NumberOfLines=\"{n_lines}\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">"
        )?;

        if !self.point_data.is_empty() {
            writeln!(writer, "      <PointData>")?;
            for arr in &self.point_data {
                write_data_array_xml(
                    writer,
                    "        ",
                    Some(&arr.name),
                    arr.num_components,
                    &arr.values,
                    encoding,
                    &mut appended,
                )?;
            }
            writeln!(writer, "      </PointData>")?;
        }

        if !self.cell_data.is_empty() {
            writeln!(writer, "      <CellData>")?;
            for arr in &self.cell_data {
                write_data_array_xml(
                    writer,
                    "        ",
                    Some(&arr.name),
                    arr.num_components,
                    &arr.values,
                    encoding,
                    &mut appended,
                )?;
            }
            writeln!(writer, "      </CellData>")?;
        }

        // <Points>
        let mut flat_pts = Vec::with_capacity(n_pts * 3);
        for p in &self.positions {
            flat_pts.extend_from_slice(p);
        }
        writeln!(writer, "      <Points>")?;
        write_data_array_xml(
            writer,
            "        ",
            Some("Points"),
            3,
            &DataValues::F64(flat_pts),
            encoding,
            &mut appended,
        )?;
        writeln!(writer, "      </Points>")?;

        // <Verts> when emitting a pure point cloud
        if emit_verts {
            let conn: Vec<i64> = (0..n_verts as i64).collect();
            let offsets: Vec<i64> = (1..=n_verts as i64).collect();
            writeln!(writer, "      <Verts>")?;
            write_data_array_xml(
                writer,
                "        ",
                Some("connectivity"),
                1,
                &DataValues::I64(conn),
                encoding,
                &mut appended,
            )?;
            write_data_array_xml(
                writer,
                "        ",
                Some("offsets"),
                1,
                &DataValues::I64(offsets),
                encoding,
                &mut appended,
            )?;
            writeln!(writer, "      </Verts>")?;
        }

        // <Lines> when emitting line segments
        if !self.lines.is_empty() {
            let mut conn = Vec::with_capacity(n_lines * 2);
            let mut offsets = Vec::with_capacity(n_lines);
            for (idx, &(a, b)) in self.lines.iter().enumerate() {
                conn.push(a as i64);
                conn.push(b as i64);
                offsets.push(((idx + 1) * 2) as i64);
            }
            writeln!(writer, "      <Lines>")?;
            write_data_array_xml(
                writer,
                "        ",
                Some("connectivity"),
                1,
                &DataValues::I64(conn),
                encoding,
                &mut appended,
            )?;
            write_data_array_xml(
                writer,
                "        ",
                Some("offsets"),
                1,
                &DataValues::I64(offsets),
                encoding,
                &mut appended,
            )?;
            writeln!(writer, "      </Lines>")?;
        }

        writeln!(writer, "    </Piece>")?;
        writeln!(writer, "  </PolyData>")?;
        write_appended_data(writer, encoding, &appended)?;
        writeln!(writer, "</VTKFile>")?;
        Ok(())
    }

    /// Write this `.vtp` dataset to a file on disk.
    pub fn write_file(&self, path: impl AsRef<Path>, encoding: BinaryEncoding) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer, encoding)?;
        writer.flush()?;
        Ok(())
    }
}

/// Parallel PolyData (`.pvtp`) master file referencing per-rank `.vtp` pieces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvtpFile {
    /// Number of ghost layers included in pieces (typically `0`).
    pub ghost_level: usize,
    /// Per-point array descriptors shared by all pieces.
    pub point_data: Vec<ArrayDescriptor>,
    /// Per-cell array descriptors shared by all pieces.
    pub cell_data: Vec<ArrayDescriptor>,
    /// Relative or absolute paths to per-rank `.vtp` piece files.
    pub piece_sources: Vec<String>,
}

impl PvtpFile {
    /// Build a `.pvtp` header using the schema from a representative [`VtpCloud`].
    pub fn from_cloud_schema(cloud: &VtpCloud, piece_sources: Vec<String>) -> Self {
        Self {
            ghost_level: 0,
            point_data: cloud
                .point_data
                .iter()
                .map(ArrayDescriptor::from_array)
                .collect(),
            cell_data: cloud
                .cell_data
                .iter()
                .map(ArrayDescriptor::from_array)
                .collect(),
            piece_sources,
        }
    }

    /// Serialize this `.pvtp` master file to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        writeln!(writer, "<?xml version=\"1.0\"?>")?;
        writeln!(
            writer,
            "<VTKFile type=\"PPolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"
        )?;
        writeln!(writer, "  <PPolyData GhostLevel=\"{}\">", self.ghost_level)?;

        if !self.point_data.is_empty() {
            writeln!(writer, "    <PPointData>")?;
            for d in &self.point_data {
                write_p_data_array(writer, "      ", d)?;
            }
            writeln!(writer, "    </PPointData>")?;
        }

        if !self.cell_data.is_empty() {
            writeln!(writer, "    <PCellData>")?;
            for d in &self.cell_data {
                write_p_data_array(writer, "      ", d)?;
            }
            writeln!(writer, "    </PCellData>")?;
        }

        writeln!(writer, "    <PPoints>")?;
        writeln!(
            writer,
            "      <PDataArray type=\"Float64\" Name=\"Points\" NumberOfComponents=\"3\"/>"
        )?;
        writeln!(writer, "    </PPoints>")?;

        for src in &self.piece_sources {
            writeln!(writer, "    <Piece Source=\"{}\"/>", escape_xml_attr(src))?;
        }

        writeln!(writer, "  </PPolyData>")?;
        writeln!(writer, "</VTKFile>")?;
        Ok(())
    }

    /// Write this `.pvtp` master file to disk.
    pub fn write_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }
}
