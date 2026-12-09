//! ParaView Data (`.pvd`) XML time-series collection writer.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::array::escape_xml_attr;
use crate::error::Result;

/// A single `<DataSet .../>` entry inside a `.pvd` collection.
#[derive(Debug, Clone, PartialEq)]
pub struct PvdEntry {
    /// Physical simulation time (`timestep="..."`).
    pub timestep: f64,
    /// Optional dataset group label (`group="..."`).
    pub group: String,
    /// Part index (`part="..."`), typically `0` for serial/parallel-master
    /// files or the MPI rank when referencing per-rank piece files directly.
    pub part: usize,
    /// Relative or absolute path to the `.vti`, `.vtp`, `.pvti`, or `.pvtp` file.
    pub file: String,
}

/// ParaView `.pvd` time-series collection manifest.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PvdCollection {
    /// Ordered dataset entries.
    pub entries: Vec<PvdEntry>,
}

impl PvdCollection {
    /// Create an empty `.pvd` collection.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Append a single-part entry (`part = 0`, empty `group`) at `timestep`.
    pub fn add(&mut self, timestep: f64, file: impl Into<String>) -> &mut Self {
        self.entries.push(PvdEntry {
            timestep,
            group: String::new(),
            part: 0,
            file: file.into(),
        });
        self
    }

    /// Append an entry with explicit `part` index (e.g. MPI rank or domain id).
    pub fn add_part(&mut self, timestep: f64, part: usize, file: impl Into<String>) -> &mut Self {
        self.entries.push(PvdEntry {
            timestep,
            group: String::new(),
            part,
            file: file.into(),
        });
        self
    }

    /// Append an entry with explicit `group` and `part`.
    pub fn add_grouped(
        &mut self,
        timestep: f64,
        group: impl Into<String>,
        part: usize,
        file: impl Into<String>,
    ) -> &mut Self {
        self.entries.push(PvdEntry {
            timestep,
            group: group.into(),
            part,
            file: file.into(),
        });
        self
    }

    /// Number of entries in this collection.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the collection has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Serialize the `.pvd` XML document to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        writeln!(writer, "<?xml version=\"1.0\"?>")?;
        writeln!(
            writer,
            "<VTKFile type=\"Collection\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">"
        )?;
        writeln!(writer, "  <Collection>")?;
        for e in &self.entries {
            writeln!(
                writer,
                "    <DataSet timestep=\"{:.17e}\" group=\"{}\" part=\"{}\" file=\"{}\"/>",
                e.timestep,
                escape_xml_attr(&e.group),
                e.part,
                escape_xml_attr(&e.file),
            )?;
        }
        writeln!(writer, "  </Collection>")?;
        writeln!(writer, "</VTKFile>")?;
        Ok(())
    }

    /// Write the `.pvd` manifest to disk.
    pub fn write_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }
}
