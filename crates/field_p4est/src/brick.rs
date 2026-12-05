//! The brick-cell ⇄ root-tree map, built once per forest at construction.
//!
//! A forest built by [`ForestGrid::new`](crate::ForestGrid::new) is a brick of
//! `Tx × Ty × Tz` unit-cube root trees mapped affinely onto the physical box.
//! Nearly every spatial question about such a forest starts with "which root
//! tree holds this part of space?" — and the answer is **not** arithmetic.
//!
//! `p8est_connectivity_new_brick` pads `(Tx, Ty, Tz)` up to powers of two and
//! numbers its trees by walking that padded box in a bit-interleaved,
//! Morton-like order, keeping the in-range cells. So the tree index of brick
//! cell `(cx, cy, cz)` is **not** `cx + Tx*(cy + Ty*cz)`, and the two orders
//! disagree almost everywhere. Measured, by
//! `tests/brick_tree_map.rs::map_agrees_with_p4est_on_every_padding_shape`:
//! **27 of 30** trees differ on a 3×5×2 brick, 94 of 105 on a 3×5×7, 80 of 90
//! on a 5×3×6 — and **56 of 64 on a 4×4×4**, whose every tree count is a power
//! of two. Padding is not the only thing that reorders: a Morton interleave is
//! not a row-major walk even over an exact power-of-two box.
//!
//! Assuming the lexicographic order is a defect this crate has already shipped
//! once: `owner_rank_at` computed it that way, and from np = 4 up it routed
//! strictly interior points to a rank that did not hold their cell (measured
//! 2026-12-05; see `examples/VERIFICATION.md`). The fix is not to stop doing
//! arithmetic — it is to do it **once**, at construction, against p4est's own
//! answer, and then index the result:
//!
//! > tree `t`'s lower corner, `p8est_qcoord_to_vertex(conn, t, 0, 0, 0)`, *is*
//! > `t`'s integer brick cell.
//!
//! The C shim asks that question once per tree in `amr_forest_new`, refuses to
//! build a forest whose map is not a bijection onto the brick's cells, and every
//! later query — [`ForestGrid::owner_rank_at`](crate::ForestGrid::owner_rank_at),
//! [`ForestGrid::find_leaf_at`](crate::ForestGrid::find_leaf_at), and this type —
//! is an array index into it.
//!
//! # Who this is for
//!
//! Coupling tiers that route a physical position to a fluid rank or cell:
//! `dev_couple_dem_cfd` does it for every particle every step, and
//! `dev_field_mr`'s conduction tier will do it for every surface sample. Both
//! need the *tree* of a point (to shard work, to group samples per tree, to
//! cross-check a `LeafInfo::tree_id`), and neither should re-derive the
//! numbering. [`BrickTreeMap::cell_of_tree`] is the inverse they want when they
//! already hold a leaf and need its brick cell.

/// Brick-cell ⇄ root-tree index map for one forest, built at construction.
///
/// Both directions are plain table lookups. Get one from
/// [`ForestGrid::brick_tree_map`](crate::ForestGrid::brick_tree_map); the
/// physical-point side is [`ForestGrid::brick_cell_at`](crate::ForestGrid::brick_cell_at)
/// and [`ForestGrid::tree_at_point`](crate::ForestGrid::tree_at_point), which
/// stay on the grid because they go through the shim's single point reduction
/// rather than repeating it here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrickTreeMap {
    trees: [i32; 3],
    /// Lexicographic cell order `cx + Tx*(cy + Ty*cz)` → p4est tree index.
    tree_of_cell: Vec<i32>,
    /// The inverse: tree index → brick cell. Same length; built by inverting
    /// `tree_of_cell`, so it cannot disagree with it.
    cell_of_tree: Vec<[i32; 3]>,
}

impl BrickTreeMap {
    /// Build from the shim's table (lexicographic cell order) and tree counts.
    ///
    /// The shim has already validated that the table is a bijection — a forest
    /// whose map is not one does not get constructed — so this only inverts it.
    pub(crate) fn from_table(trees: [i32; 3], tree_of_cell: Vec<i32>) -> Self {
        let n = tree_of_cell.len();
        let mut cell_of_tree = vec![[0i32; 3]; n];
        for (lex, &tree) in tree_of_cell.iter().enumerate() {
            let cx = lex as i32 % trees[0];
            let cy = (lex as i32 / trees[0]) % trees[1];
            let cz = lex as i32 / (trees[0] * trees[1]);
            if tree >= 0 && (tree as usize) < n {
                cell_of_tree[tree as usize] = [cx, cy, cz];
            }
        }
        Self {
            trees,
            tree_of_cell,
            cell_of_tree,
        }
    }

    /// Root trees along each axis: `[Tx, Ty, Tz]`.
    pub fn trees(&self) -> [i32; 3] {
        self.trees
    }

    /// Total root trees, `Tx * Ty * Tz` — also the length of both tables.
    pub fn n_trees(&self) -> usize {
        self.tree_of_cell.len()
    }

    /// p4est root-tree index of brick cell `[cx, cy, cz]`, or `None` when the
    /// cell is outside `0..Tx × 0..Ty × 0..Tz`.
    pub fn tree_at_cell(&self, cell: [i32; 3]) -> Option<i32> {
        if cell
            .iter()
            .zip(self.trees.iter())
            .any(|(&c, &t)| c < 0 || c >= t)
        {
            return None;
        }
        let lex = cell[0] as usize
            + self.trees[0] as usize
                * (cell[1] as usize + self.trees[1] as usize * cell[2] as usize);
        self.tree_of_cell.get(lex).copied()
    }

    /// Brick cell of root tree `tree`, or `None` when `tree` is out of range.
    ///
    /// The inverse direction, for a consumer holding a
    /// [`LeafInfo::tree_id`](crate::LeafInfo::tree_id) that wants to know where
    /// in the brick that leaf lives.
    pub fn cell_of_tree(&self, tree: i32) -> Option<[i32; 3]> {
        if tree < 0 {
            return None;
        }
        self.cell_of_tree.get(tree as usize).copied()
    }

    /// The whole map in lexicographic cell order `cx + Tx*(cy + Ty*cz)`.
    pub fn tree_ids(&self) -> &[i32] {
        &self.tree_of_cell
    }

    /// Whether p4est's numbering happens to coincide with the lexicographic
    /// order `cx + Tx*(cy + Ty*cz)` on this brick.
    ///
    /// It coincides only when the bit-interleave has nothing to shuffle:
    /// **at most one axis with more than one tree**, or **every tree count ≤ 2**
    /// (one bit per axis, where the interleave *is* the lexicographic index).
    /// Being all powers of two is **not** enough — measured false on `4×4×1`
    /// (8 of 16 trees differ) and `4×4×4` (56 of 64), measured true on `6×1×1`,
    /// `1×6×1`, `1×1×6`, `2×2×1` and `2×2×2`.
    ///
    /// Exposed so a test can assert it is **false** on the brick it checks — a
    /// map test on a `2×2×2` brick would pass against the buggy arithmetic too.
    /// `tests/brick_tree_map.rs::map_agrees_with_p4est_on_every_padding_shape`
    /// is where the shapes above are measured rather than assumed.
    pub fn is_lexicographic(&self) -> bool {
        self.tree_of_cell
            .iter()
            .enumerate()
            .all(|(lex, &t)| t as usize == lex)
    }
}
