//! Rank-aware parallel VTK output layout (`.vti`/`.pvti`, `.vtp`/`.pvtp`, `.pvd`).
//!
//! This module deliberately takes plain `(rank, num_ranks)` integers rather than
//! an MPI communicator type so it works with zero runtime dependencies across
//! `grass_mpi`, raw MPI, multi-threaded partitions, and serial runs (`rank = 0`,
//! `num_ranks = 1`).

use std::fs;
use std::path::{Path, PathBuf};

use crate::array::BinaryEncoding;
use crate::error::{Result, VtkError};
use crate::pvd::PvdCollection;
use crate::vti::{Extent3D, PvtiFile, PvtiPiece, VtiGrid};
use crate::vtp::{PvtpFile, VtpCloud};

/// Coordinator for serial or multi-rank VTK time-series output.
///
/// Naming convention (deterministic across all ranks):
/// - Serial (`num_ranks == 1`):
///   - Structured grid: `<stem>_<step:06>.vti` referenced by `<stem>.pvd`
///   - Particle cloud:  `<stem>_<step:06>.vtp` referenced by `<stem>.pvd`
/// - Multi-rank (`num_ranks > 1`):
///   - Each rank writes `<stem>_<step:06>_r<rank:04>.vti` (or `.vtp`)
///   - Rank 0 writes `<stem>_<step:06>.pvti` (or `.pvtp`) referencing all ranks
///   - Rank 0 updates `<stem>.pvd` referencing the `.pvti` (or `.pvtp`) master
#[derive(Debug, Clone)]
pub struct ParallelWriter {
    output_dir: PathBuf,
    stem: String,
    rank: usize,
    num_ranks: usize,
    pvd: PvdCollection,
}

impl ParallelWriter {
    /// Create a new parallel writer for `(rank, num_ranks)` targeting `output_dir`.
    pub fn new(
        output_dir: impl AsRef<Path>,
        stem: impl Into<String>,
        rank: usize,
        num_ranks: usize,
    ) -> Result<Self> {
        if num_ranks == 0 {
            return Err(VtkError::InvalidConfig("num_ranks must be >= 1".into()));
        }
        if rank >= num_ranks {
            return Err(VtkError::InvalidConfig(format!(
                "rank {rank} out of range for num_ranks {num_ranks}"
            )));
        }
        let stem = stem.into();
        if stem.is_empty() {
            return Err(VtkError::InvalidConfig("stem must not be empty".into()));
        }
        let output_dir = output_dir.as_ref().to_path_buf();
        if rank == 0 {
            fs::create_dir_all(&output_dir)?;
        }
        Ok(Self {
            output_dir,
            stem,
            rank,
            num_ranks,
            pvd: PvdCollection::new(),
        })
    }

    /// This writer's MPI rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Total number of ranks.
    pub fn num_ranks(&self) -> usize {
        self.num_ranks
    }

    /// Path to the `.pvd` collection file written by rank 0.
    pub fn pvd_path(&self) -> PathBuf {
        self.output_dir.join(format!("{}.pvd", self.stem))
    }

    /// Borrow the accumulated `.pvd` collection (populated on rank 0).
    pub fn pvd(&self) -> &PvdCollection {
        &self.pvd
    }

    /// File name (relative to `output_dir`) for a rank's `.vti` piece at `step`.
    pub fn vti_piece_filename(&self, step: usize, rank: usize) -> String {
        if self.num_ranks == 1 {
            format!("{}_{:06}.vti", self.stem, step)
        } else {
            format!("{}_{:06}_r{:04}.vti", self.stem, step, rank)
        }
    }

    /// File name (relative to `output_dir`) for the `.pvti` master at `step`.
    pub fn pvti_master_filename(&self, step: usize) -> String {
        format!("{}_{:06}.pvti", self.stem, step)
    }

    /// File name (relative to `output_dir`) for a rank's `.vtp` piece at `step`.
    pub fn vtp_piece_filename(&self, step: usize, rank: usize) -> String {
        if self.num_ranks == 1 {
            format!("{}_{:06}.vtp", self.stem, step)
        } else {
            format!("{}_{:06}_r{:04}.vtp", self.stem, step, rank)
        }
    }

    /// File name (relative to `output_dir`) for the `.pvtp` master at `step`.
    pub fn pvtp_master_filename(&self, step: usize) -> String {
        format!("{}_{:06}.pvtp", self.stem, step)
    }

    /// Write a structured-grid timestep.
    ///
    /// - Every rank writes its own `.vti` piece file.
    /// - When `num_ranks > 1`, rank 0 also writes the `.pvti` master file using
    ///   `all_rank_extents` (length must equal `num_ranks`, indexed by rank) and
    ///   updates `<stem>.pvd`.
    /// - When `num_ranks == 1`, rank 0 writes `<stem>_<step:06>.vti` and updates
    ///   `<stem>.pvd` directly.
    ///
    /// Note: callers using MPI should ensure `output_dir` exists on all ranks
    /// (e.g. via a barrier after `ParallelWriter::new` or pre-creating the dir).
    pub fn write_vti_step(
        &mut self,
        step: usize,
        time: f64,
        grid: &VtiGrid,
        all_rank_extents: &[Extent3D],
        encoding: BinaryEncoding,
    ) -> Result<PathBuf> {
        fs::create_dir_all(&self.output_dir)?;
        let piece_name = self.vti_piece_filename(step, self.rank);
        let piece_path = self.output_dir.join(&piece_name);
        grid.write_file(&piece_path, encoding)?;

        if self.rank == 0 {
            if self.num_ranks == 1 {
                self.pvd.add(time, piece_name);
            } else {
                if all_rank_extents.len() != self.num_ranks {
                    return Err(VtkError::DimensionMismatch {
                        context: "all_rank_extents for .pvti master".into(),
                        expected: self.num_ranks,
                        actual: all_rank_extents.len(),
                    });
                }
                let pieces: Vec<PvtiPiece> = all_rank_extents
                    .iter()
                    .enumerate()
                    .map(|(r, &extent)| PvtiPiece {
                        extent,
                        source: self.vti_piece_filename(step, r),
                    })
                    .collect();
                let master_name = self.pvti_master_filename(step);
                let master = PvtiFile::from_grid_schema(grid, pieces);
                master.write_file(self.output_dir.join(&master_name))?;
                self.pvd.add(time, master_name);
            }
            self.pvd.write_file(self.pvd_path())?;
        }

        Ok(piece_path)
    }

    /// Write a particle-cloud timestep.
    ///
    /// - Every rank writes its own `.vtp` piece file.
    /// - When `num_ranks > 1`, rank 0 also writes the `.pvtp` master file
    ///   referencing all ranks' `.vtp` files and updates `<stem>.pvd`.
    /// - When `num_ranks == 1`, rank 0 writes `<stem>_<step:06>.vtp` and updates
    ///   `<stem>.pvd` directly.
    pub fn write_vtp_step(
        &mut self,
        step: usize,
        time: f64,
        cloud: &VtpCloud,
        encoding: BinaryEncoding,
    ) -> Result<PathBuf> {
        fs::create_dir_all(&self.output_dir)?;
        let piece_name = self.vtp_piece_filename(step, self.rank);
        let piece_path = self.output_dir.join(&piece_name);
        cloud.write_file(&piece_path, encoding)?;

        if self.rank == 0 {
            if self.num_ranks == 1 {
                self.pvd.add(time, piece_name);
            } else {
                let sources: Vec<String> = (0..self.num_ranks)
                    .map(|r| self.vtp_piece_filename(step, r))
                    .collect();
                let master_name = self.pvtp_master_filename(step);
                let master = PvtpFile::from_cloud_schema(cloud, sources);
                master.write_file(self.output_dir.join(&master_name))?;
                self.pvd.add(time, master_name);
            }
            self.pvd.write_file(self.pvd_path())?;
        }

        Ok(piece_path)
    }
}
