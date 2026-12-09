//! VTK XML ImageData (`.vti`) and Parallel ImageData (`.pvti`) writers for
//! structured Cartesian grids.
//!
//! # Ordering convention
//!
//! VTK `ImageData` orders both cells and points with **x varying fastest, then
//! y, then z**:
//!
//! ```text
//! cell_index(ix, iy, iz) = ix + nx * (iy + ny * iz)
//! ```
//!
//! Use [`vtk_index`] to compute this index explicitly.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::array::{
    escape_xml_attr, write_appended_data, write_data_array_xml, ArrayDescriptor, BinaryEncoding,
    DataArray,
};
use crate::error::{Result, VtkError};

/// Compute the VTK structured-grid linear index (`x` fastest, then `y`, then `z`).
#[inline]
pub const fn vtk_index(ix: usize, iy: usize, iz: usize, nx: usize, ny: usize) -> usize {
    ix + nx * (iy + ny * iz)
}

/// Inclusive point-index extent `[x0..=x1, y0..=y1, z0..=z1]` in VTK `ImageData`.
///
/// A structured grid with `(nx, ny, nz)` cells has point extent
/// `Extent3D { x0: 0, x1: nx, y0: 0, y1: ny, z0: 0, z1: nz }`,
/// `(nx, ny, nz)` cells, and `(nx + 1) * (ny + 1) * (nz + 1)` points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent3D {
    /// Minimum x point index (inclusive).
    pub x0: usize,
    /// Maximum x point index (inclusive).
    pub x1: usize,
    /// Minimum y point index (inclusive).
    pub y0: usize,
    /// Maximum y point index (inclusive).
    pub y1: usize,
    /// Minimum z point index (inclusive).
    pub z0: usize,
    /// Maximum z point index (inclusive).
    pub z1: usize,
}

impl Extent3D {
    /// Construct a validated extent `[x0..=x1, y0..=y1, z0..=z1]`.
    pub fn new(x0: usize, x1: usize, y0: usize, y1: usize, z0: usize, z1: usize) -> Result<Self> {
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return Err(VtkError::InvalidExtent(format!(
                "invalid extent [{x0} {x1} {y0} {y1} {z0} {z1}]: lower bound exceeds upper bound"
            )));
        }
        Ok(Self {
            x0,
            x1,
            y0,
            y1,
            z0,
            z1,
        })
    }

    /// Construct an extent starting at `(0, 0, 0)` for `(nx, ny, nz)` cells.
    pub const fn from_cells(nx: usize, ny: usize, nz: usize) -> Self {
        Self {
            x0: 0,
            x1: nx,
            y0: 0,
            y1: ny,
            z0: 0,
            z1: nz,
        }
    }

    /// Number of cells along `(x, y, z)`.
    pub const fn cell_dims(&self) -> [usize; 3] {
        [self.x1 - self.x0, self.y1 - self.y0, self.z1 - self.z0]
    }

    /// Number of points along `(x, y, z)`.
    pub const fn point_dims(&self) -> [usize; 3] {
        [
            self.x1 - self.x0 + 1,
            self.y1 - self.y0 + 1,
            self.z1 - self.z0 + 1,
        ]
    }

    /// Total number of cells in this extent.
    ///
    /// For degenerate 2D/1D slices where an axis has `x0 == x1`, VTK counts
    /// that axis as having 1 cell along the collapsed dimension only when all
    /// other axes are non-empty; for standard 3D volumes `nx * ny * nz`.
    pub const fn num_cells(&self) -> usize {
        let [nx, ny, nz] = self.cell_dims();
        nx * ny * nz
    }

    /// Total number of points in this extent.
    pub const fn num_points(&self) -> usize {
        let [px, py, pz] = self.point_dims();
        px * py * pz
    }

    /// Returns `true` if `self` is contained within `whole`.
    pub const fn is_within(&self, whole: &Self) -> bool {
        self.x0 >= whole.x0
            && self.x1 <= whole.x1
            && self.y0 >= whole.y0
            && self.y1 <= whole.y1
            && self.z0 >= whole.z0
            && self.z1 <= whole.z1
    }

    /// Format as the 6-integer VTK attribute string `"x0 x1 y0 y1 z0 z1"`.
    pub fn to_vtk_string(&self) -> String {
        format!(
            "{} {} {} {} {} {}",
            self.x0, self.x1, self.y0, self.y1, self.z0, self.z1
        )
    }

    /// Parse a 6-integer VTK extent attribute string.
    pub fn from_vtk_string(s: &str) -> Result<Self> {
        let parts: Vec<&str> = s.split_whitespace().collect();
        if parts.len() != 6 {
            return Err(VtkError::ParseError(format!(
                "expected 6 integers in extent '{s}', got {}",
                parts.len()
            )));
        }
        let parse_u = |tok: &str| {
            tok.parse::<usize>()
                .map_err(|_| VtkError::ParseError(format!("invalid extent integer '{tok}'")))
        };
        Self::new(
            parse_u(parts[0])?,
            parse_u(parts[1])?,
            parse_u(parts[2])?,
            parse_u(parts[3])?,
            parse_u(parts[4])?,
            parse_u(parts[5])?,
        )
    }
}

/// Structured Cartesian grid dataset written to `.vti` (VTK XML `ImageData`).
#[derive(Debug, Clone, PartialEq)]
pub struct VtiGrid {
    /// Global point extent (`WholeExtent` in `<ImageData>`).
    pub whole_extent: Extent3D,
    /// Local piece point extent (`Extent` in `<Piece>`). Equal to
    /// `whole_extent` for serial outputs, or a subdomain slice under MPI.
    pub piece_extent: Extent3D,
    /// Physical coordinates of point `(0, 0, 0)`.
    pub origin: [f64; 3],
    /// Uniform grid spacing `(dx, dy, dz)`.
    pub spacing: [f64; 3],
    /// Cell-centered data arrays (`len_tuples() == piece_extent.num_cells()`).
    pub cell_data: Vec<DataArray>,
    /// Point-centered data arrays (`len_tuples() == piece_extent.num_points()`).
    pub point_data: Vec<DataArray>,
    /// Optional dataset-level metadata arrays (e.g., `TimeValue`).
    pub field_data: Vec<DataArray>,
}

impl VtiGrid {
    /// Create a serial 3D structured grid with `(nx, ny, nz)` cells.
    pub fn new_cells(
        nx: usize,
        ny: usize,
        nz: usize,
        origin: [f64; 3],
        spacing: [f64; 3],
    ) -> Result<Self> {
        let extent = Extent3D::from_cells(nx, ny, nz);
        Self::new_piece(extent, extent, origin, spacing)
    }

    /// Create a structured grid piece for either serial or MPI-decomposed output.
    pub fn new_piece(
        whole_extent: Extent3D,
        piece_extent: Extent3D,
        origin: [f64; 3],
        spacing: [f64; 3],
    ) -> Result<Self> {
        if !piece_extent.is_within(&whole_extent) {
            return Err(VtkError::InvalidExtent(format!(
                "piece extent {} is not contained within whole extent {}",
                piece_extent.to_vtk_string(),
                whole_extent.to_vtk_string()
            )));
        }
        if spacing.iter().any(|&d| !d.is_finite() || d <= 0.0) {
            return Err(VtkError::InvalidGeometry(format!(
                "grid spacing must be finite and positive, got {spacing:?}"
            )));
        }
        if origin.iter().any(|&o| !o.is_finite()) {
            return Err(VtkError::InvalidGeometry(format!(
                "grid origin must be finite, got {origin:?}"
            )));
        }
        Ok(Self {
            whole_extent,
            piece_extent,
            origin,
            spacing,
            cell_data: Vec::new(),
            point_data: Vec::new(),
            field_data: Vec::new(),
        })
    }

    /// Attach a cell-centered [`DataArray`], validating its tuple count.
    pub fn add_cell_data(&mut self, array: DataArray) -> Result<&mut Self> {
        let expected = self.piece_extent.num_cells();
        let actual = array.len_tuples();
        if actual != expected {
            return Err(VtkError::DimensionMismatch {
                context: format!("VtiGrid cell array '{}'", array.name),
                expected,
                actual,
            });
        }
        self.cell_data.push(array);
        Ok(self)
    }

    /// Convenience helper to attach a cell-centered scalar `f64` field.
    pub fn add_cell_scalar_f64(
        &mut self,
        name: impl Into<String>,
        values: Vec<f64>,
    ) -> Result<&mut Self> {
        self.add_cell_data(DataArray::scalar_f64(name, values))
    }

    /// Convenience helper to attach a cell-centered 3-vector `f64` field.
    pub fn add_cell_vector_f64(
        &mut self,
        name: impl Into<String>,
        vectors: &[[f64; 3]],
    ) -> Result<&mut Self> {
        self.add_cell_data(DataArray::vector_f64(name, vectors))
    }

    /// Attach a point-centered [`DataArray`], validating its tuple count.
    pub fn add_point_data(&mut self, array: DataArray) -> Result<&mut Self> {
        let expected = self.piece_extent.num_points();
        let actual = array.len_tuples();
        if actual != expected {
            return Err(VtkError::DimensionMismatch {
                context: format!("VtiGrid point array '{}'", array.name),
                expected,
                actual,
            });
        }
        self.point_data.push(array);
        Ok(self)
    }

    /// Convenience helper to attach a point-centered scalar `f64` field.
    pub fn add_point_scalar_f64(
        &mut self,
        name: impl Into<String>,
        values: Vec<f64>,
    ) -> Result<&mut Self> {
        self.add_point_data(DataArray::scalar_f64(name, values))
    }

    /// Convenience helper to attach a point-centered 3-vector `f64` field.
    pub fn add_point_vector_f64(
        &mut self,
        name: impl Into<String>,
        vectors: &[[f64; 3]],
    ) -> Result<&mut Self> {
        self.add_point_data(DataArray::vector_f64(name, vectors))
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

    /// Serialize this `.vti` dataset to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: &mut W, encoding: BinaryEncoding) -> Result<()> {
        let mut appended = Vec::new();
        writeln!(writer, "<?xml version=\"1.0\"?>")?;
        writeln!(
            writer,
            "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"
        )?;
        writeln!(
            writer,
            "  <ImageData WholeExtent=\"{}\" Origin=\"{:.17e} {:.17e} {:.17e}\" Spacing=\"{:.17e} {:.17e} {:.17e}\">",
            self.whole_extent.to_vtk_string(),
            self.origin[0],
            self.origin[1],
            self.origin[2],
            self.spacing[0],
            self.spacing[1],
            self.spacing[2],
        )?;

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
            "    <Piece Extent=\"{}\">",
            self.piece_extent.to_vtk_string()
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

        writeln!(writer, "    </Piece>")?;
        writeln!(writer, "  </ImageData>")?;
        write_appended_data(writer, encoding, &appended)?;
        writeln!(writer, "</VTKFile>")?;
        Ok(())
    }

    /// Write this `.vti` dataset to a file on disk.
    pub fn write_file(&self, path: impl AsRef<Path>, encoding: BinaryEncoding) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer, encoding)?;
        writer.flush()?;
        Ok(())
    }
}

/// Piece reference inside a parallel `.pvti` master file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvtiPiece {
    /// Point extent owned by this piece (rank).
    pub extent: Extent3D,
    /// Relative or absolute path to the piece `.vti` file.
    pub source: String,
}

/// Parallel ImageData (`.pvti`) master file referencing per-rank `.vti` pieces.
#[derive(Debug, Clone, PartialEq)]
pub struct PvtiFile {
    /// Global point extent across all pieces.
    pub whole_extent: Extent3D,
    /// Physical origin of global point `(0, 0, 0)`.
    pub origin: [f64; 3],
    /// Uniform grid spacing `(dx, dy, dz)`.
    pub spacing: [f64; 3],
    /// Number of ghost layers included in the pieces (typically `0`).
    pub ghost_level: usize,
    /// Point-data array descriptors shared by all pieces.
    pub point_data: Vec<ArrayDescriptor>,
    /// Cell-data array descriptors shared by all pieces.
    pub cell_data: Vec<ArrayDescriptor>,
    /// Per-rank `.vti` piece references.
    pub pieces: Vec<PvtiPiece>,
}

impl PvtiFile {
    /// Build a `.pvti` header using the schema from a representative local [`VtiGrid`].
    pub fn from_grid_schema(grid: &VtiGrid, pieces: Vec<PvtiPiece>) -> Self {
        Self {
            whole_extent: grid.whole_extent,
            origin: grid.origin,
            spacing: grid.spacing,
            ghost_level: 0,
            point_data: grid
                .point_data
                .iter()
                .map(ArrayDescriptor::from_array)
                .collect(),
            cell_data: grid
                .cell_data
                .iter()
                .map(ArrayDescriptor::from_array)
                .collect(),
            pieces,
        }
    }

    /// Serialize this `.pvti` master file to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        writeln!(writer, "<?xml version=\"1.0\"?>")?;
        writeln!(
            writer,
            "<VTKFile type=\"PImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"
        )?;
        writeln!(
            writer,
            "  <PImageData WholeExtent=\"{}\" GhostLevel=\"{}\" Origin=\"{:.17e} {:.17e} {:.17e}\" Spacing=\"{:.17e} {:.17e} {:.17e}\">",
            self.whole_extent.to_vtk_string(),
            self.ghost_level,
            self.origin[0],
            self.origin[1],
            self.origin[2],
            self.spacing[0],
            self.spacing[1],
            self.spacing[2],
        )?;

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

        for piece in &self.pieces {
            writeln!(
                writer,
                "    <Piece Extent=\"{}\" Source=\"{}\"/>",
                piece.extent.to_vtk_string(),
                escape_xml_attr(&piece.source)
            )?;
        }

        writeln!(writer, "  </PImageData>")?;
        writeln!(writer, "</VTKFile>")?;
        Ok(())
    }

    /// Write this `.pvti` master file to disk.
    pub fn write_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }
}

pub(crate) fn write_p_data_array<W: Write>(
    writer: &mut W,
    indent: &str,
    desc: &ArrayDescriptor,
) -> Result<()> {
    write!(
        writer,
        "{indent}<PDataArray type=\"{}\" Name=\"{}\"",
        desc.data_type.vtk_name(),
        escape_xml_attr(&desc.name)
    )?;
    if desc.num_components != 1 {
        write!(writer, " NumberOfComponents=\"{}\"", desc.num_components)?;
    }
    writeln!(writer, "/>")?;
    Ok(())
}
