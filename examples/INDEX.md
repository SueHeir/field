# FIELD examples — generated index

<!-- GENERATED FILE. Do not edit by hand: run `python3 .github/scripts/registry.py index`.
     Source of truth is one `bench.toml` per example directory. -->

One row per directory under `examples/`, generated from each example's
own `examples/<name>/bench.toml`. This file exists so that adding a
benchmark does not mean editing a hand-written list: see
[`ADDING-AN-EXAMPLE.md`](ADDING-AN-EXAMPLE.md).

It is an **index, not evidence**. Tiers, pass bands, measured results and
the honest statement of where each check is weak live in
[`VALIDATION.md`](VALIDATION.md) and [`VERIFICATION.md`](VERIFICATION.md),
which are hand-written; the *Write-up* column links to the entry for each
example. Nothing here restates a number, deliberately — a generated copy
of a pass band is a second source of truth that can silently drift from
the one that was measured.

| Example | Default member | Gate | Write-up | What it is |
|---|---|---|---|---|
| [`bench_amr_conservation`](bench_amr_conservation/) | yes | [`sweep.py`](bench_amr_conservation/sweep.py) | [Verification](VERIFICATION.md#amr-coarsefine-conservation-bench_amr_conservation-added-2026-12-05) | Does FIELD's coarse/fine AMR interface conserve? A strong blast (Mach 412-602) across a 2:1 refinement jump in a closed box, gated against an unrefined-forest control and a UniformMesh control at the same finest h, on a three-rung ladder. |
| [`bench_conduction_transient`](bench_conduction_transient/) | yes | [`sweep.py`](bench_conduction_transient/sweep.py) | [Verification](VERIFICATION.md#transient-conduction-against-closed-form-solutions-bench_conduction_transient) | Transient conduction (`∂T/∂t = α ∇²T`) against three closed-form solutions: spatial and temporal order, the discrete maximum principle, insulated enthalpy conservation, AMR restriction of a solver-produced field, and a 1/2/4/8-rank bitwise ladder. |
| [`bench_ghost_band_bc_order`](bench_ghost_band_bc_order/) | yes | [`sweep.py`](bench_ghost_band_bc_order/sweep.py) | [Verification](VERIFICATION.md#ghost-band-continuation-rule-and-boundary-condition-order-on-a-graded-axis-bench_ghost_band_bc_order) | Which out-of-domain ghost-band continuation rule keeps a boundary condition second order on a strongly graded axis: measured orders for linear (today's FIELD rule), geometric and mirrored continuation, Dirichlet and Neumann, against the uniform-mesh control. |
| [`bench_graded_x_axis`](bench_graded_x_axis/) | yes | [`sweep.py`](bench_graded_x_axis/sweep.py) | [Verification](VERIFICATION.md#x-axis-mesh-grading-closure-grading-law-ghost-exactness-graded-ladder-transfer-bench_graded_x_axis) | Gate for UniformMeshConfig::x_edges: per-cell volume and face closure on an x-graded mesh, interior spacing against the closed-form grading law, bitwise ghost/halo exactness and digest invariance at 1/2/4 ranks, and the restrict/prolong pair on an x-graded multi-level ladder. Includes two falsifications. |
| [`bench_halo_partition`](bench_halo_partition/) | yes | [`sweep.py`](bench_halo_partition/sweep.py) | [Verification](VERIFICATION.md#uniformmesh-halo-exactness-partition-invariance-halo-plan-refusal-amr-transfer-bench_halo_partition) | Multi-rank `UniformMesh` halo exactness, partition invariance (axis-only and 27-point stencils), halo-plan refusal, AMR transfer conservation. |
| [`bench_hierarchy_restrict`](bench_hierarchy_restrict/) | yes | [`sweep.py`](bench_hierarchy_restrict/sweep.py) | [Verification](VERIFICATION.md#meshhierarchy-volume-weighted-restriction-on-a-stretched-ladder-bench_hierarchy_restrict) | `MeshHierarchy` restriction/prolongation on a four-level stretched ladder: cell-integral conservation, adjointness, and exactness against the closed-form cell average of a multilinear field. |
| [`bench_mesh_identities`](bench_mesh_identities/) | yes | [`sweep.py`](bench_mesh_identities/sweep.py) | [Verification](VERIFICATION.md#mesh-metrics-against-closed-form-bench_mesh_identities) | Exact geometric-metric identities (closed-surface closure, divergence-theorem volume, stored area/centroid against the analytic box, normal antisymmetry within a rank and across the ghost layer and a 2:1 face, translation/dilation scaling) on FIELD's three mesh families (identities only; the order-of-accuracy ladder is bench_mesh_operators). |
| [`bench_mesh_operators`](bench_mesh_operators/) | yes | [`sweep.py`](bench_mesh_operators/sweep.py) | [Verification](VERIFICATION.md#operator-order-of-accuracy-by-mms-on-three-mesh-families-bench_mesh_operators) | Observed order of accuracy by MMS for the face divergence and the two-point Laplacian, on FIELD's three mesh families (MMS only; the exact metric identities are gated in bench_mesh_identities). |
| [`bench_multigrid_vcycle`](bench_multigrid_vcycle/) | yes | [`sweep.py`](bench_multigrid_vcycle/sweep.py) | [Verification](VERIFICATION.md#multigrid-v-cycle-convergence-factor-and-rank-invariance-bench_multigrid_vcycle) | Observed convergence factor of a geometric-multigrid V-cycle driven on FIELD's MeshHierarchy, with examples/matrixfree_laplacian's finite-volume Laplacian as the operator, gated against Briggs/Henson/McCormick A Multigrid Tutorial 2nd ed. Table 4.2 (p. 67) on two mesh ladders, three level counts, two smoothing schedules and both damped-Jacobi weights the text gives; plus rank invariance of the cycle at 1, 2 and 4 ranks. |
| [`bench_p4est_mpi`](bench_p4est_mpi/) | **no** | [`sweep.py`](bench_p4est_mpi/sweep.py) (needs p4est) | [Verification](VERIFICATION.md#the-multi-rank-p4est-gate-in-ci-over-a-rank-ladder-with-values-bench_p4est_mpi) | Multi-rank `field_p4est` forest gate over a 1/2/3/4/6/8 rank ladder: ghost/mirror bookkeeping, and forward + reverse halo exchange proved to move the owner's values. |
| [`bench_periodic_halo`](bench_periodic_halo/) | yes | [`sweep.py`](bench_periodic_halo/sweep.py) | [Verification](VERIFICATION.md#haloperiodicity--the-per-axis-periodic-wrap-bench_periodic_halo-periodic_halo_ladderrs) | The periodic rank-wrap halo: a wrapped ghost is bitwise its owner's value, a fully periodic 27-point relaxation is byte-identical at 1/2/3/4/6/8 ranks, and the wrap-off run differs. |
| [`bench_precice_coupling`](bench_precice_coupling/) | yes | [`sweep.py`](bench_precice_coupling/sweep.py) | [Verification](VERIFICATION.md#partitioned-multiphysics-coupling-and-mismatched-grid-mapping-bench_precice_coupling) | preCICE-parity partitioned coupling (IQN-ILS, Aitken) and conservative/consistent mismatched-grid mapping (RBF, Nearest-Projection) verified on stiff added-mass FSI oscillators (converging where explicit diverges) and two-domain coupled CHT conservation. |
| [`bench_stretched_ghost_geometry`](bench_stretched_ghost_geometry/) | yes | [`sweep.py`](bench_stretched_ghost_geometry/sweep.py) | [Verification](VERIFICATION.md#stretched-mesh-ghost-geometry--centre-volume-and-face-area-closure-bench_stretched_ghost_geometry) | Exact geometric identity gate for the ghost band on a stretched mesh: every ghost centre and volume against the closed form of the continued stretching law, a per-cell face-area closure, and an in-domain ghost bitwise equal to its owner, serial and at 2 and 4 ranks. |
| [`fem_poisson`](fem_poisson/) | yes | [`sweep.py`](fem_poisson/sweep.py) | [Validation](VALIDATION.md#fem_poisson--p1-finite-elements-against-a-manufactured-solution), [Verification](VERIFICATION.md#mesh-refinement-convergence-fem_poisson) | P1 finite elements for steady Poisson on a FIELD mesh, against a manufactured solution; the repo's only order-of-accuracy ladder. |
| [`lbm_poiseuille`](lbm_poiseuille/) | yes | [`sweep.py`](lbm_poiseuille/sweep.py) | [Validation](VALIDATION.md#lbm_poiseuille--d2q9-bgk-channel-flow-against-the-exact-parabola) | D2Q9 BGK channel flow on a FIELD mesh against the exact plane-Poiseuille profile. |
| [`matrixfree_laplacian`](matrixfree_laplacian/) | yes | — (no sweep; see write-up) | [Validation](VALIDATION.md#matrixfree_laplacian--laplacian_apply_matches_hand_computed_case--hand-computed-stencil-output) | Worked matrix-free `LinearOperator` on FIELD's mesh/vector seam; prints the hand-computed stencil output. |
| [`mpm_elastic_bar`](mpm_elastic_bar/) | yes | [`sweep.py`](mpm_elastic_bar/sweep.py) | [Verification](VERIFICATION.md#particlemesh-transfer-conservation-mpm_elastic_bar) | MPM elastic bar exercising FIELD's particle->mesh transfer: mass, momentum, density-integral and affine-gather conservation. |
| [`p4est_crossrank_halo`](p4est_crossrank_halo/) | **no** | [`sweep.py`](p4est_crossrank_halo/sweep.py) (needs p4est) | [Verification](VERIFICATION.md#cross-rank-p4est-ghost-exchange-p4est_crossrank_halo) | Cross-rank forward ghost exchange on a `field_p4est` forest mesh across an AMR seam, at np = 2. |

**18** example directories, **17** with an executable gate.

Run every gate exactly as CI does:

```sh
python3 .github/scripts/registry.py gates            # all of them, in this order
python3 .github/scripts/registry.py gates --only fem_poisson
python3 .github/scripts/registry.py check            # invariants + this file's freshness
```
