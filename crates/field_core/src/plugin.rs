//! GRASS plugins that wire the FIELD substrate into an [`App`].
//!
//! These install the comm backend, the mesh, and the field registry, and keep
//! field storage sized to the mesh. They contain no physics; a CFD crate adds its
//! own plugins (EOS, flux, integrator, …) on top, exactly as DIRT layers granular
//! plugins onto SOIL's `CorePlugins`.
//!
//! The easiest entry point is [`FieldDefaultPlugins`], which bundles the three in
//! the right order:
//!
//! ```rust,ignore
//! App::new()
//!     .add_plugins(FieldDefaultPlugins { mesh: my_config })
//!     .add_plugins(MyCfdPlugins)   // registers ConsVar, fluxes, BCs, …
//!     .start();
//! ```

use crate::halo::{HaloPeriodicity, HaloTopology};
use crate::uniform::{factor_decomposition, rank_position};
use crate::{FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig};
use grass_app::prelude::*;
use grass_mpi::CommResource;
use grass_scheduler::{Res, ResMut};

/// Installs the [`grass_mpi::CommResource`] — the serial no-op backend by default,
/// or the real MPI backend under the `mpi_backend` feature. Provides the `"comm"`
/// capability the mesh plugin requires.
pub struct CommPlugin;

impl Plugin for CommPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(not(feature = "mpi_backend"))]
        app.add_resource(CommResource(Box::new(grass_mpi::SingleProcessComm::new())));
        #[cfg(feature = "mpi_backend")]
        app.add_resource(CommResource(Box::new(grass_mpi::MpiCommBackend::new(
            grass_mpi::get_mpi_world(),
        ))));
    }

    fn provides(&self) -> Vec<&str> {
        vec!["comm"]
    }
}

/// Installs the [`FieldRegistry`] resource so physics can `register_field_data!`.
pub struct FieldRegistryPlugin;

impl Plugin for FieldRegistryPlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(FieldRegistry::new());
    }

    fn provides(&self) -> Vec<&str> {
        vec!["field_registry"]
    }
}

/// Installs a [`UniformMesh`] resource. The mesh is built single-process at
/// `build` time and then **decomposed in place** by a `PreSetup` system once the
/// comm backend's rank count is known — so the same plugin works serial or under
/// MPI with no change at the call site.
pub struct UniformMeshPlugin {
    /// Grid configuration used to build the mesh.
    pub config: UniformMeshConfig,
    /// Which neighbour directions the decomposed mesh's halo plan covers.
    pub halo_topology: HaloTopology,
    /// Which axes the halo plan wraps periodically.
    pub halo_periodicity: HaloPeriodicity,
}

impl UniformMeshPlugin {
    /// Creates the plugin from a mesh configuration, with a face-only halo plan
    /// (six axis-face slabs — the historical behaviour).
    pub fn new(config: UniformMeshConfig) -> Self {
        Self {
            config,
            halo_topology: HaloTopology::FaceOnly,
            halo_periodicity: HaloPeriodicity::NONE,
        }
    }

    /// Request a halo [`HaloTopology`] for the decomposed mesh. Physics that
    /// reads a diagonal (edge or corner) ghost — a mixed derivative, a 27-point
    /// stencil, D3Q19/D3Q27 streaming, a corner-straddling trilinear sample, an
    /// IBM image point — must set [`HaloTopology::Full26`], because the
    /// face-only default never writes those ghosts and reports no error when
    /// they are read.
    ///
    /// ```rust,ignore
    /// app.add_plugins(UniformMeshPlugin::new(grid).with_halo_topology(HaloTopology::Full26));
    /// ```
    ///
    /// This belongs to the physics tier, not to the user's TOML: a scheme that
    /// needs diagonals needs them in every run, so it should not be possible to
    /// configure it wrongly.
    pub fn with_halo_topology(mut self, topology: HaloTopology) -> Self {
        self.halo_topology = topology;
        self
    }

    /// Request a periodic halo wrap on the given axes ([`HaloPeriodicity`]).
    ///
    /// On a wrapped axis the ranks at the two ends of the process grid become
    /// neighbours, every ghost cell on the axis has an owner (possibly this rank
    /// itself, when the axis is not split), and the faces on that axis stop being
    /// physical boundaries — so no boundary condition is applied on top of the
    /// halo.
    ///
    /// ```rust,ignore
    /// // A streamwise-periodic channel, wall-normal walls kept physical.
    /// app.add_plugins(
    ///     UniformMeshPlugin::new(grid)
    ///         .with_halo_topology(HaloTopology::Full26)
    ///         .with_halo_periodicity(HaloPeriodicity::on([true, false, true])),
    /// );
    /// ```
    ///
    /// Like [`with_halo_topology`](Self::with_halo_topology) this belongs to the
    /// tier that owns the problem, not to the user's TOML: the wrap has to agree
    /// with the boundary conditions, and a run where it does not is wrong rather
    /// than merely misconfigured.
    pub fn with_halo_periodicity(mut self, periodicity: HaloPeriodicity) -> Self {
        self.halo_periodicity = periodicity;
        self
    }
}

impl Plugin for UniformMeshPlugin {
    fn build(&self, app: &mut App) {
        // Config is stashed as a resource so the setup systems can read it; the
        // mesh starts single-process and is replaced once the rank grid is known.
        app.add_resource(self.config.clone());
        // The single-process mesh carries the requested topology *and*
        // periodicity, so the `PreSetup` decomposition system can read both back
        // off the mesh it replaces and does not need a second resource. Unlike
        // the topology, the periodicity is already live on the single-process
        // mesh: a periodic axis wraps onto this rank, so a serial run gets its
        // periodic ghosts from `HaloPlan::local_copies`.
        app.add_resource(UniformMesh::from_config_periodic(
            &self.config,
            self.halo_topology,
            self.halo_periodicity,
        ));
        app.add_setup_system(decompose_mesh, ScheduleSetupSet::PreSetup);
        // `resize_fields` is mesh-type-generic (it only needs `n_cells_total`), so
        // a future `ForestMeshPlugin` reuses it as `resize_fields::<ForestMesh>`.
        app.add_setup_system(resize_fields::<UniformMesh>, ScheduleSetupSet::Setup);
    }

    fn provides(&self) -> Vec<&str> {
        vec!["mesh", "structured_mesh"]
    }

    fn requires(&self) -> Vec<&str> {
        vec!["field_registry", "comm"]
    }
}

/// `PreSetup`: factor the rank count into a process grid, record it on the comm
/// backend, and rebuild the local mesh partition. A serial run (`size == 1`)
/// leaves the single-process mesh untouched.
fn decompose_mesh(
    cfg: Res<UniformMeshConfig>,
    mut comm: ResMut<CommResource>,
    mut mesh: ResMut<UniformMesh>,
) {
    let size = comm.size();
    if size <= 1 {
        return;
    }
    let rank = comm.rank();
    let decomp = factor_decomposition(size, [cfg.nx, cfg.ny, cfg.nz])
        .unwrap_or_else(|e| panic!("UniformMesh decomposition failed: {e}"));
    let pos = rank_position(rank, decomp);
    comm.set_processor_grid(decomp, pos);
    let topology = mesh.halo_topology();
    let periodicity = mesh.halo_periodicity();
    // A refusal here is per-rank (remainder partitions give different extents),
    // so the message names the rank: an aborting rank in an MPI job is otherwise
    // hard to attribute.
    *mesh =
        UniformMesh::try_from_config_decomposed_periodic(&cfg, decomp, pos, topology, periodicity)
            .unwrap_or_else(|e| panic!("rank {rank} of {size}: {e}"));
}

/// `Setup`: size every registered field to the (now-final) mesh cell count, once.
/// Generic over the mesh type so any `FvMesh` plugin can reuse it (e.g. a forest
/// solver bundle registers `resize_fields::<ForestMesh>`).
pub fn resize_fields<M: FvMesh>(mesh: Res<M>, reg: Res<FieldRegistry>) {
    reg.resize_all(mesh.n_cells_total());
}

/// The standard FIELD substrate bundle: comm backend, field registry, and a
/// structured mesh built from `mesh`. Mirror of DIRT's `CorePlugins`.
pub struct FieldDefaultPlugins {
    /// Grid configuration for the structured mesh in the bundle.
    pub mesh: UniformMeshConfig,
}

impl PluginGroup for FieldDefaultPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(CommPlugin)
            .add(FieldRegistryPlugin)
            .add(UniformMeshPlugin::new(self.mesh))
    }
}
