# `bench_precice_coupling`

Verification benchmark for preCICE-parity partitioned multiphysics coupling
accelerators (`IqnIlsAccelerator`, `AitkenAccelerator`) and conservative /
consistent mismatched-grid interface mappers (`RbfMapper`,
`NearestProjectionMapper`) in `field_transfer`.

## What is verified

1. **Stiff added-mass FSI oscillator** (Causin, Gerbeau & Nobile 2005; Degroote,
   Bathe & Vierendeels 2009):
   - 1-DOF Backward-Euler oscillator over 25 time steps across added-mass ratios
     $m_a / m_s \in \{2, 10, 25, 100\}$.
   - Independent reference: the exact discrete monolithic step.
   - Pass band: explicit coupling ($\omega = 1$) diverges ($|d| > 10^4$ after 10
     iterations for $m_a / m_s \ge 10$); both Aitken and IQN-ILS converge on
     every step with $\max |d - d_{\text{mono}}| < 10^{-10}$, and IQN-ILS with
     time-window reuse averages $\le 4$ iterations/step.
2. **Two-domain coupled Conjugate Heat Transfer (CHT) across mismatched grids**:
   - Two 2D finite-volume slabs ($k_1 = 10$, $k_2 = 1$, $k_1/k_2 = 10$ where
     unrelaxed Dirichlet–Neumann coupling diverges with amplification $-10$)
     meeting across coprime mismatched interface meshes ($N_{y,1} = 13$ vs
     $N_{y,2} = 19$) under a non-uniform left boundary profile
     $T_L(y) = 400 + 40 \cos(\pi y / H)$ and right wall $T_R = 300$.
   - Independent reference: exact interface heat-rate conservation
     $\int_\Gamma q_1 \, dA = \int_\Gamma q_2 \, dA$, global two-domain energy
     balance $Q_{\text{in}} = Q_{\text{out}}$, and closed-form mean heat rate
     $Q_{\text{exact}} = (T_{L,\text{avg}} - T_R) H / (L_1/k_1 + L_2/k_2)$.
   - Tested with three mappers: `RbfMapper` (Thin-Plate Spline + integrated
     polynomial), `RbfMapper` (Wendland $C^2$ + integrated polynomial), and
     `NearestProjectionMapper` (1D edge chain).
   - Pass band: interface conservation relative error $< 10^{-12}$, global
     energy balance relative error $< 10^{-11}$, mean heat rate within $1\%$ of
     the 1D exact value.

## Running

```sh
python3 examples/bench_precice_coupling/sweep.py
```

## Where this check is weak

- **Dense RBF factorization scales as $O(N^3)$**: `RbfMapper` uses dense LU
  factorization suitable for small-to-medium coupling interfaces (hundreds of
  interface vertices). Large 3D surfaces with $10^4+$ interface vertices would
  need a partition-of-unity RBF or iterative sparse/FMM solver.
- **Serial inner products in accelerators**: `AitkenAccelerator` and
  `IqnIlsAccelerator` compute dot products on the local slice; MPI-distributed
  interface vectors require an all-reduce hook (analogous to
  `identity::IdentityReduction`) before scaling across partitioned interface
  ranks.
- **No dynamic mesh motion**: both mappers assume a static interface geometry
  per construction; large-deformation FSI rebuilds the mapper when the mesh
  moves.
