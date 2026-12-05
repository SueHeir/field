# field_amr

Pure-Rust AMR demonstration crate for the FIELD substrate.

## Role

`field_amr` provides a two-level block-adaptive Cartesian `ForestMesh`. It
implements `field_core::FvMesh + field_core::AdaptiveMesh` so finite-volume
physics can run on refined cells through the same mesh contract used by
`field_core::UniformMesh`.

## Contract

This crate proves the AMR substrate shape without bringing physics into FIELD.
It describes refinement geometry, leaf volumes, faces, and coarse/fine
interfaces. It does not own flux formulas, refinement criteria tied to a
particular equation set, or solver state.

### Face geometry

One statement fixes what a `Face` from `for_each_face` means on this mesh:

> **The face between two leaves is the shared side of the finer of them.**

So its `area_normal` magnitude is the finer leaf's side area, its `centroid` is
that side's true geometric centre (the finer leaf's centre on the two transverse
axes, the plane where the leaves meet along the normal), and a `(owner, other)`
pair is emitted **exactly once** — a 2:1 interface being four *distinct* faces,
one per fine leaf, which is what makes the two-sided scatter conservative with
no separate reflux pass.

Both halves of that used to be wrong, were measured by
`examples/bench_mesh_identities`, and are now gated by it and by this crate's
own tests. The centroid was the midpoint of the two cell *centres*, which is the
face centre only at a same-level face and across a 2:1 jump is off by `dc/8`
along the normal and on both transverse axes — enough to make
`V = (1/3)∮x·n dA`, read back from the mesh's own stored metrics, 25% high in a
jump-adjacent fine leaf. And a same-level coarse interface was emitted as its
four byte-identical fine sub-slots, breaking `FvMesh::for_each_face`'s
"visit every face exactly once" for any face count, per-face limiter,
face-indexed array or write-rather-than-accumulate scheme.

## Example

```rust,ignore
use field_amr::{ForestConfig, ForestMesh};
use field_core::FvMesh;

let mesh = ForestMesh::from_config(&ForestConfig {
    ncx: 4,
    ncy: 4,
    ncz: 4,
    bounds_lo: [0.0, 0.0, 0.0],
    bounds_hi: [1.0, 1.0, 1.0],
    refine: vec![[1, 1, 1]],
});

assert!(mesh.n_cells_total() > mesh.n_local_cells());
```

## License

MIT OR Apache-2.0
