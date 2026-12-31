#include "shim.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <mpi.h>

#include <p8est_bits.h>
#include <p8est_communication.h>
#include <p8est_extended.h>
#include <p8est_ghost.h>
#include <p8est_mesh.h>
#include <p8est_search.h>
#include <p8est_vtk.h>

struct AmrForest {
  p8est_connectivity_t *conn;
  p8est_t              *p8est;
  p8est_ghost_t        *ghost;   /* (re)built after every refine */
  p8est_mesh_t         *mesh;    /* (re)built after every refine */
  /* Physical-domain affine map: phys = origin + scale * (logical brick coord).
   * For a brick of (Tx, Ty, Tz) unit-cube trees mapped onto
   * [xmin,xmax]×[ymin,ymax]×[zmin,zmax], the brick's logical coord runs
   * [0,Tx]×[0,Ty]×[0,Tz] and scale = (Lx/Tx, Ly/Ty, Lz/Tz). */
  double origin[3];
  double scale[3];
  int    trees[3];
  /* Brick cell -> root-tree index, in lexicographic cell order
   * `cx + Tx*(cy + Ty*cz)`. Built ONCE by build_brick_tree_map below from
   * p4est's own vertex query; never re-derived. Length trees[0]*trees[1]*trees[2]. */
  p4est_topidx_t *tree_of_cell;
};

/* ─── The brick-cell -> root-tree map ────────────────────────────────────
 *
 * `p8est_connectivity_new_brick` pads (Tx, Ty, Tz) up to powers of two and
 * numbers the trees by walking that padded box in a bit-interleaved
 * (Morton-like) order, keeping only the in-range cells. The resulting tree
 * index is therefore NOT `cx + Tx*(cy + Ty*cz)`; assuming it was is the defect
 * this map exists to make unrepeatable (it sent coupling points to a rank that
 * did not hold their cell -- see examples/VERIFICATION.md, 2026-12-05).
 *
 * The connectivity is the only authority on the numbering, and it answers
 * directly: tree t's lower corner, `p8est_qcoord_to_vertex(conn, t, 0, 0, 0)`,
 * IS t's integer brick cell. We ask it once per tree at construction and
 * invert, so every later query is an array index.
 *
 * Returns 1 on success, 0 if the map is not a bijection onto the brick's cells
 * -- which would mean p4est's brick numbering is not what this code believes,
 * and is reported by refusing to construct the forest rather than by silently
 * answering about the wrong tree later. */
static size_t brick_cell_index(const AmrForest *f, const int cell[3]) {
  return (size_t) cell[0]
       + (size_t) f->trees[0] * ((size_t) cell[1]
       + (size_t) f->trees[1] * (size_t) cell[2]);
}

static int build_brick_tree_map(AmrForest *f) {
  size_t n;
  for (int d = 0; d < 3; ++d) {
    if (f->trees[d] < 1) return 0;
  }
  n = (size_t) f->trees[0] * (size_t) f->trees[1] * (size_t) f->trees[2];
  if ((size_t) f->conn->num_trees != n) return 0;

  f->tree_of_cell = (p4est_topidx_t *) malloc(n * sizeof(p4est_topidx_t));
  if (!f->tree_of_cell) return 0;
  for (size_t i = 0; i < n; ++i) f->tree_of_cell[i] = -1;

  for (p4est_topidx_t t = 0; t < (p4est_topidx_t) f->conn->num_trees; ++t) {
    double v0[3];
    int    cell[3];
    size_t idx;
    p8est_qcoord_to_vertex(f->conn, t, 0, 0, 0, v0);
    for (int d = 0; d < 3; ++d) {
      /* v0 is an integer brick coordinate; round rather than truncate so a
       * representation wobble in the vertex blend cannot drop a cell. */
      cell[d] = (int) floor(v0[d] + 0.5);
      if (cell[d] < 0 || cell[d] >= f->trees[d]) return 0;
    }
    idx = brick_cell_index(f, cell);
    if (f->tree_of_cell[idx] >= 0) return 0;   /* two trees in one cell */
    f->tree_of_cell[idx] = t;
  }
  for (size_t i = 0; i < n; ++i) {
    if (f->tree_of_cell[i] < 0) return 0;      /* a cell with no tree */
  }
  return 1;
}

/* ─── The one point -> (brick cell, tree-local coordinate) reduction ─────
 *
 * Every physical-point query in this shim goes through here, so there is one
 * containment rule and one place it can be got wrong. Cells are half-open,
 * `[lo, hi)` on every axis: the domain's lower bound is inside, its upper
 * bound is not, and a point on an interior face belongs to the upper cell.
 *
 * `qc[d]` is the tree-local integer coordinate of the P8EST_MAXLEVEL quadrant
 * containing the point -- the finest coordinate p4est has, 2^-30 of a tree, so
 * a point is resolved to a unique descendant of whatever leaf contains it at
 * any level p4est can store (<= P8EST_QMAXLEVEL).
 *
 * Written as `(u >= 0 && u < T)` rather than `!(u < 0 || u >= T)` so a NaN
 * coordinate is REJECTED (both comparisons false) instead of reducing to a
 * bogus cell. A degenerate axis (scale == 0) makes u infinite or NaN and is
 * rejected the same way.
 *
 * Returns 1 on success, 0 when the point is outside the half-open domain. */
static int amr_point_reduce(const AmrForest *f, const double p[3],
                            int cell[3], p4est_qcoord_t qc[3]) {
  for (int d = 0; d < 3; ++d) {
    double u, w;
    int    c;
    p4est_qcoord_t k;
    u = (p[d] - f->origin[d]) / f->scale[d];
    if (!(u >= 0.0 && u < (double) f->trees[d])) return 0;
    c = (int) floor(u);
    if (c < 0) c = 0;                       /* unreachable given u >= 0 ... */
    if (c >= f->trees[d]) c = f->trees[d] - 1;   /* ... and u < trees[d] */
    /* u in [c, c+1) with c a small integer, so this subtraction is exact. */
    w = u - (double) c;
    k = (p4est_qcoord_t) (w * (double) P8EST_ROOT_LEN);
    if (k < 0) k = 0;
    if (k >= P8EST_ROOT_LEN) k = P8EST_ROOT_LEN - 1;
    cell[d] = c;
    qc[d]   = k;
  }
  return 1;
}

/* The reduction, plus the map lookup: point -> (root tree, tree-local
 * MAXLEVEL coordinate). Returns 1 on success, 0 when the point has no cell. */
static int amr_point_to_tree(const AmrForest *f, const double p[3],
                             p4est_topidx_t *tree, p4est_qcoord_t qc[3]) {
  int cell[3];
  p4est_topidx_t t;
  if (!amr_point_reduce(f, p, cell, qc)) return 0;
  t = f->tree_of_cell[brick_cell_index(f, cell)];
  if (t < 0) return 0;                      /* refused at construction */
  *tree = t;
  return 1;
}

static void rebuild_mesh(AmrForest *f) {
  if (f->mesh)  { p8est_mesh_destroy(f->mesh);  f->mesh  = NULL; }
  if (f->ghost) { p8est_ghost_destroy(f->ghost); f->ghost = NULL; }
  f->ghost = p8est_ghost_new(f->p8est, P8EST_CONNECT_FULL);
  f->mesh  = p8est_mesh_new(f->p8est, f->ghost, P8EST_CONNECT_FULL);
}

typedef struct {
  AmrRefineFn  fn;
  void        *ctx;
  int          max_level;
  AmrForest   *forest;
} refine_ctx_t;

static int amr_initialized = 0;
static int amr_owns_mpi = 0;

int amr_init(void) {
  if (amr_initialized) return 0;
  // Cooperate with hosts that already initialized MPI themselves
  // (e.g., grass_mpi via rsmpi). Skip sc_MPI_Init in that case so we
  // don't trigger Open MPI's "MPI_INIT called more than once" abort.
  int mpi_already = 0;
  MPI_Initialized(&mpi_already);
  if (!mpi_already) {
    int mpiret = sc_MPI_Init(NULL, NULL);
    if (mpiret != sc_MPI_SUCCESS) return -1;
    amr_owns_mpi = 1;
  } else {
    amr_owns_mpi = 0;
  }
  sc_init(sc_MPI_COMM_WORLD, 1, 1, NULL, SC_LP_ERROR);
  p4est_init(NULL, SC_LP_ERROR);
  amr_initialized = 1;
  return 0;
}

void amr_finalize(void) {
  if (!amr_initialized) return;
  sc_finalize();
  // Only finalize MPI if we initialized it ourselves; otherwise the
  // host owns the lifecycle.
  if (amr_owns_mpi) {
    MPI_Finalize();
    amr_owns_mpi = 0;
  }
  amr_initialized = 0;
}

AmrForest *amr_forest_new(int trees_x, int trees_y, int trees_z,
                          double xmin, double xmax,
                          double ymin, double ymax,
                          double zmin, double zmax,
                          int min_level) {
  AmrForest *f = (AmrForest *) calloc(1, sizeof(AmrForest));

  f->conn = p8est_connectivity_new_brick(trees_x, trees_y, trees_z, 0, 0, 0);

  f->origin[0] = xmin;
  f->origin[1] = ymin;
  f->origin[2] = zmin;
  f->scale[0]  = (xmax - xmin) / (double) trees_x;
  f->scale[1]  = (ymax - ymin) / (double) trees_y;
  f->scale[2]  = (zmax - zmin) / (double) trees_z;
  f->trees[0]  = trees_x;
  f->trees[1]  = trees_y;
  f->trees[2]  = trees_z;

  /* Built before the forest, and fatal if it is not a bijection: every point
   * query below indexes it, so a brick numbering this code cannot invert must
   * stop construction rather than surface later as a wrong owner rank. */
  if (!build_brick_tree_map(f)) {
    if (f->tree_of_cell) free(f->tree_of_cell);
    p8est_connectivity_destroy(f->conn);
    free(f);
    return NULL;
  }

  f->p8est = p8est_new_ext(sc_MPI_COMM_WORLD,
                           f->conn,
                           /* min_quadrants */ 0,
                           /* min_level     */ min_level,
                           /* fill_uniform  */ 1,
                           /* data_size     */ 0,
                           /* init_fn       */ NULL,
                           /* user_pointer  */ NULL);
  p8est_partition(f->p8est, /* allow_for_coarsening */ 1, NULL);
  rebuild_mesh(f);
  return f;
}

void amr_forest_brick_trees(const AmrForest *f, int32_t out[3]) {
  for (int d = 0; d < 3; ++d) out[d] = (int32_t) f->trees[d];
}

int64_t amr_forest_brick_tree_at_cell(const AmrForest *f,
                                      int cx, int cy, int cz) {
  const int cell[3] = { cx, cy, cz };
  for (int d = 0; d < 3; ++d) {
    if (cell[d] < 0 || cell[d] >= f->trees[d]) return -1;
  }
  return (int64_t) f->tree_of_cell[brick_cell_index(f, cell)];
}

void amr_forest_fill_brick_tree_map(const AmrForest *f, int32_t *out) {
  size_t n = (size_t) f->trees[0] * (size_t) f->trees[1] * (size_t) f->trees[2];
  for (size_t i = 0; i < n; ++i) out[i] = (int32_t) f->tree_of_cell[i];
}

int amr_forest_brick_cell_of_point(const AmrForest *f,
                                   double x, double y, double z,
                                   int32_t out[3]) {
  const double p[3] = { x, y, z };
  int cell[3];
  p4est_qcoord_t qc[3];
  if (!amr_point_reduce(f, p, cell, qc)) return 0;
  for (int d = 0; d < 3; ++d) out[d] = (int32_t) cell[d];
  return 1;
}

int amr_forest_tree_lower_corner(const AmrForest *f, int64_t tree,
                                 double out[3]) {
  double v0[3];
  if (tree < 0 || tree >= (int64_t) f->conn->num_trees) return 0;
  p8est_qcoord_to_vertex(f->conn, (p4est_topidx_t) tree, 0, 0, 0, v0);
  for (int d = 0; d < 3; ++d) out[d] = f->origin[d] + v0[d] * f->scale[d];
  return 1;
}

void amr_forest_destroy(AmrForest *f) {
  if (!f) return;
  if (f->mesh)  p8est_mesh_destroy(f->mesh);
  if (f->ghost) p8est_ghost_destroy(f->ghost);
  if (f->p8est) p8est_destroy(f->p8est);
  if (f->conn)  p8est_connectivity_destroy(f->conn);
  if (f->tree_of_cell) free(f->tree_of_cell);
  free(f);
}

static int refine_trampoline(p8est_t *p8est,
                             p4est_topidx_t which_tree,
                             p8est_quadrant_t *q) {
  refine_ctx_t *rctx = (refine_ctx_t *) p8est->user_pointer;
  AmrForest    *f    = rctx->forest;

  if ((int) q->level >= rctx->max_level) return 0;

  /* Use p8est_qcoord_to_vertex to get the cell's two opposing corners in
   * the brick's logical coord system [0,Tx]×[0,Ty]×[0,Tz]. */
  double v0[3], v1[3];
  p4est_qcoord_t qlen = P8EST_QUADRANT_LEN(q->level);
  p8est_qcoord_to_vertex(f->conn, which_tree, q->x,        q->y,        q->z,        v0);
  p8est_qcoord_to_vertex(f->conn, which_tree, q->x + qlen, q->y + qlen, q->z + qlen, v1);

  /* Center and edge length in physical units. The brick map is uniform
   * per axis (scale[i] is the per-tree physical extent), so a cube in
   * logical space stays a cube in physical space iff scale[0]==scale[1]==scale[2]. */
  double cx = f->origin[0] + 0.5 * (v0[0] + v1[0]) * f->scale[0];
  double cy = f->origin[1] + 0.5 * (v0[1] + v1[1]) * f->scale[1];
  double cz = f->origin[2] + 0.5 * (v0[2] + v1[2]) * f->scale[2];
  double hx = (v1[0] - v0[0]) * f->scale[0];
  double hy = (v1[1] - v0[1]) * f->scale[1];
  double hz = (v1[2] - v0[2]) * f->scale[2];

  /* Conservative for isotropic distance criteria: pass the max edge. */
  double h = hx;
  if (hy > h) h = hy;
  if (hz > h) h = hz;

  return rctx->fn(cx, cy, cz, h, rctx->ctx);
}

void amr_forest_refine(AmrForest *f, int max_level, AmrRefineFn fn, void *ctx) {
  refine_ctx_t rctx = { fn, ctx, max_level, f };
  void *prev_user = f->p8est->user_pointer;
  f->p8est->user_pointer = &rctx;

  p8est_refine(f->p8est, /* recursive */ 1, refine_trampoline, NULL);
  p8est_balance(f->p8est, P8EST_CONNECT_FULL, NULL);
  p8est_partition(f->p8est, /* allow_for_coarsening */ 1, NULL);

  f->p8est->user_pointer = prev_user;
  rebuild_mesh(f);
}

/* ─── Phase 6: coarsen / adapt ─────────────────────────────────────────
 *
 * Coarsen merges 8 sibling fine quadrants back into their common parent
 * when `fn(cx, cy, cz, h, ctx)` returns non-zero on each of the 8
 * children (we evaluate on the BARYCENTER of the 8 — siblings share a
 * parent and have identical "should-coarsen" intent in our callback
 * model, so we just check the parent's center).
 */

typedef struct {
  AmrCoarsenFn fn;
  void        *ctx;
  int          min_level;
  AmrForest   *forest;
} coarsen_ctx_t;

static int coarsen_trampoline(p8est_t *p8est,
                              p4est_topidx_t which_tree,
                              p8est_quadrant_t *children[]) {
  coarsen_ctx_t *cctx = (coarsen_ctx_t *) p8est->user_pointer;
  AmrForest     *f    = cctx->forest;

  /* Don't coarsen below `min_level`. children[0] is one of 8 siblings
   * — their level is one finer than the parent, so the parent would
   * be at children[0]->level - 1. */
  int parent_level = (int) children[0]->level - 1;
  if (parent_level < cctx->min_level) return 0;

  /* Parent center: average of any sibling pair across the parent's
   * extent. Take child 0 (the lowest-corner sibling) and project to
   * its parent's bbox. The parent has 2x the side length and starts
   * at the same lo corner as children[0]. */
  p4est_qcoord_t plen = P8EST_QUADRANT_LEN(parent_level);
  double v0[3], v1[3];
  p8est_qcoord_to_vertex(f->conn, which_tree,
                         children[0]->x, children[0]->y, children[0]->z, v0);
  p8est_qcoord_to_vertex(f->conn, which_tree,
                         children[0]->x + plen, children[0]->y + plen,
                         children[0]->z + plen, v1);
  double cx = f->origin[0] + 0.5 * (v0[0] + v1[0]) * f->scale[0];
  double cy = f->origin[1] + 0.5 * (v0[1] + v1[1]) * f->scale[1];
  double cz = f->origin[2] + 0.5 * (v0[2] + v1[2]) * f->scale[2];
  double h  = (v1[0] - v0[0]) * f->scale[0];
  /* Use max axis if scales differ. */
  double hy = (v1[1] - v0[1]) * f->scale[1]; if (hy > h) h = hy;
  double hz = (v1[2] - v0[2]) * f->scale[2]; if (hz > h) h = hz;

  return cctx->fn(cx, cy, cz, h, cctx->ctx);
}

void amr_forest_coarsen(AmrForest *f, int min_level, AmrCoarsenFn fn, void *ctx) {
  coarsen_ctx_t cctx = { fn, ctx, min_level, f };
  void *prev_user = f->p8est->user_pointer;
  f->p8est->user_pointer = &cctx;

  if (f->p8est->mpisize == 1) {
    p8est_coarsen(f->p8est, /* recursive */ 1, coarsen_trampoline, NULL);
  } else {
    /* Partitioning keeps siblings together for only one level. Use the
     * global count so empty ranks participate until all merges finish. */
    for (;;) {
      p4est_gloidx_t before = f->p8est->global_num_quadrants;
      p8est_coarsen(f->p8est, /* recursive */ 0, coarsen_trampoline, NULL);
      if (f->p8est->global_num_quadrants == before) break;
      p8est_partition(f->p8est, /* allow_for_coarsening */ 1, NULL);
    }
  }
  p8est_balance(f->p8est, P8EST_CONNECT_FULL, NULL);
  p8est_partition(f->p8est, /* allow_for_coarsening */ 1, NULL);

  f->p8est->user_pointer = prev_user;
  rebuild_mesh(f);
}

void amr_forest_write_vtk(AmrForest *f, const char *filename) {
  p8est_vtk_write_file(f->p8est, NULL, filename);
}

int64_t amr_forest_leaf_count(const AmrForest *f) {
  return (int64_t) f->p8est->global_num_quadrants;
}

int64_t amr_forest_n_local_leaves(const AmrForest *f) {
  return (int64_t) f->p8est->local_num_quadrants;
}

void amr_forest_fill_leaves(const AmrForest *f, AmrLeafInfo *out) {
  /* Walk every local tree's flat quadrant array. p8est stores leaves
   * tree-by-tree in Morton order within each tree; concatenating them
   * gives the rank-local Morton order. */
  size_t out_idx = 0;
  for (p4est_topidx_t t = f->p8est->first_local_tree;
       t <= f->p8est->last_local_tree;
       ++t) {
    p8est_tree_t *tree = p8est_tree_array_index(f->p8est->trees, t);
    sc_array_t   *quads = &tree->quadrants;
    size_t        nq = quads->elem_count;
    for (size_t q = 0; q < nq; ++q) {
      p8est_quadrant_t *quadrant = p8est_quadrant_array_index(quads, q);
      p4est_qcoord_t    qlen = P8EST_QUADRANT_LEN(quadrant->level);

      double v0[3], v1[3];
      p8est_qcoord_to_vertex(f->conn, t,
                             quadrant->x,        quadrant->y,        quadrant->z,        v0);
      p8est_qcoord_to_vertex(f->conn, t,
                             quadrant->x + qlen, quadrant->y + qlen, quadrant->z + qlen, v1);

      AmrLeafInfo *info = &out[out_idx++];
      info->tree_id   = (int32_t) t;
      info->level     = (int8_t)  quadrant->level;
      info->center[0] = f->origin[0] + 0.5 * (v0[0] + v1[0]) * f->scale[0];
      info->center[1] = f->origin[1] + 0.5 * (v0[1] + v1[1]) * f->scale[1];
      info->center[2] = f->origin[2] + 0.5 * (v0[2] + v1[2]) * f->scale[2];
      info->size[0]   = (v1[0] - v0[0]) * f->scale[0];
      info->size[1]   = (v1[1] - v0[1]) * f->scale[1];
      info->size[2]   = (v1[2] - v0[2]) * f->scale[2];
    }
  }
}

double amr_forest_cell_size_at_level(const AmrForest *f, int level) {
  /* Returns the smaller of the per-axis cell sizes at the given level.
   * For an isotropic brick (scale[*] all equal), all axes agree. */
  double s = f->scale[0];
  if (f->scale[1] < s) s = f->scale[1];
  if (f->scale[2] < s) s = f->scale[2];
  return s / (double) (1 << level);
}

/* ─── Phase 3a: face neighbors via p8est_mesh ────────────────────────── */

void amr_forest_face_neighbors(const AmrForest *f,
                               int64_t leaf_idx,
                               int     face,
                               AmrFaceNeighbors *out) {
  out->kind  = AMR_NB_BOUNDARY;
  out->count = 0;
  out->idx[0] = -1; out->idx[1] = -1; out->idx[2] = -1; out->idx[3] = -1;
  out->ghost_mask = 0;

  p8est_mesh_t  *mesh  = f->mesh;
  p4est_locidx_t local = mesh->local_num_quadrants;

  /* Guard the i64->locidx(i32) narrowing: a leaf_idx past the local count (or
   * one that would overflow the 6*leaf_idx index) is out of contract; return
   * BOUNDARY rather than read out of bounds in quad_to_quad/quad_to_face. */
  if (leaf_idx < 0 || leaf_idx >= (int64_t) local || face < 0 || face >= 6) {
    return;
  }
  p4est_locidx_t entry = (p4est_locidx_t)(6 * leaf_idx + face);

  p4est_locidx_t qq = mesh->quad_to_quad[entry];
  int8_t         qf = mesh->quad_to_face[entry];

  /* Boundary: a leaf on the domain boundary "sees itself" with the same
   * face index, per the p8est_mesh docs. */
  if (qq == (p4est_locidx_t) leaf_idx && qf == (int8_t) face) {
    return;
  }

  if (qf >= 0 && qf < 24) {
    /* Same-size neighbor. */
    if (qq < local) {
      out->kind  = AMR_NB_SAME;
      out->count = 1;
      out->idx[0] = (int64_t) qq;
    } else {
      out->kind  = AMR_NB_GHOST;
      out->count = 1;
      out->idx[0] = (int64_t)(qq - local);
    }
  } else if (qf >= 24 && qf < 120) {
    /* Double-size neighbor: this leaf is on a hanging face of a coarser
     * neighbor. Single neighbor, idx points at the coarser cell. */
    if (qq < local) {
      out->kind  = AMR_NB_COARSER;
      out->count = 1;
      out->idx[0] = (int64_t) qq;
    } else {
      out->kind  = AMR_NB_GHOST;
      out->count = 1;
      out->idx[0] = (int64_t)(qq - local);
    }
  } else if (qf >= -24 && qf < 0) {
    /* Half-size: four finer neighbors. qq indexes into quad_to_half,
     * which is an sc_array of struct { p4est_locidx_t [4] }. Each half may be
     * local (idx < local) or a ghost on another rank (idx >= local); we report
     * the split per slot via ghost_mask so the caller can emit the cross-rank
     * coarse/fine sub-faces. */
    p4est_locidx_t *halves = (p4est_locidx_t *)
      sc_array_index_int(mesh->quad_to_half, (int) qq);
    out->kind  = AMR_NB_FINER;
    out->count = 4;
    for (int h = 0; h < 4; ++h) {
      if (halves[h] >= local) {
        out->idx[h]      = (int64_t)(halves[h] - local); /* ghost-layer index */
        out->ghost_mask |= (1 << h);
      } else {
        out->idx[h] = (int64_t) halves[h];               /* local leaf index */
      }
    }
  }
}

/* ─── Phase 3a: spatial point query via p8est_search_local ──────────── */

typedef struct {
  p4est_topidx_t  tree;    /* the ONE root tree that can contain the point */
  p4est_qcoord_t  qc[3];   /* tree-local MAXLEVEL coordinate of the point */
  int64_t         result;
} search_ctx_t;

/* Does this branch contain the point? Pure integer containment against the
 * tree-local coordinate `amr_point_reduce` produced, which is what makes this
 * answer about the same cell as `amr_forest_owner_rank`: they share the
 * reduction, so no float wobble can put the two on opposite sides of a face.
 *
 * Half-open on the high side (`q->x <= qc < q->x + qlen`), so a point on an
 * interior face belongs to the upper cell and no face is double-claimed. A
 * non-target tree is pruned in three integer compares instead of two vertex
 * queries and a bbox build, which is also what makes the local search cheap
 * on a brick with many root trees. */
static int search_point_qf(p8est_t *p4est,
                           p4est_topidx_t which_tree,
                           p8est_quadrant_t *q,
                           p4est_locidx_t local_num,
                           void *point) {
  (void) point;
  search_ctx_t *ctx = (search_ctx_t *) p4est->user_pointer;
  p4est_qcoord_t qlen = P8EST_QUADRANT_LEN(q->level);

  if (which_tree != ctx->tree) return 0;
  if (ctx->qc[0] < q->x || ctx->qc[0] >= q->x + qlen) return 0;
  if (ctx->qc[1] < q->y || ctx->qc[1] >= q->y + qlen) return 0;
  if (ctx->qc[2] < q->z || ctx->qc[2] >= q->z + qlen) return 0;

  if (local_num >= 0) {
    ctx->result = (int64_t) local_num;
  }
  return 1;
}

/* The reference leaf search: the float basis `amr_forest_search_point` used
 * before the brick map. It builds each visited quadrant's physical bounding box
 * from two `p8est_qcoord_to_vertex` calls and tests `[x0, x1)` containment --
 * including once per root tree, since it has no way to know which tree can
 * contain the point.
 *
 * Kept, exported, and sharing no code with the fast path, for the same reason
 * `amr_forest_owner_rank_by_partition_walk` is: it is the oracle that says the
 * integer reduction resolves the same leaf as p4est's own vertex arithmetic
 * (tests/brick_tree_map.rs) and the "before" number in
 * examples/point_query_cost.rs.
 *
 * The two bases are NOT identical for a point within an ulp of a cell face on a
 * non-dyadic brick: this one compares against `origin + v*scale`, the fast path
 * divides the affine map out, and at an exact face those can land on opposite
 * sides by half an ulp. That is a tie between two adjacent cells, and the
 * invariant that matters -- owner_rank and search_point answering about the
 * same cell -- is preserved because those two share the reduction, not this. */
typedef struct {
  double            x, y, z;
  int64_t           result;
  const AmrForest  *forest;
} bbox_search_ctx_t;

static int search_point_bbox_qf(p8est_t *p4est,
                                p4est_topidx_t which_tree,
                                p8est_quadrant_t *q,
                                p4est_locidx_t local_num,
                                void *point) {
  (void) point;
  bbox_search_ctx_t *ctx = (bbox_search_ctx_t *) p4est->user_pointer;
  const AmrForest *f = ctx->forest;

  double v0[3], v1[3];
  p4est_qcoord_t qlen = P8EST_QUADRANT_LEN(q->level);
  p8est_qcoord_to_vertex(f->conn, which_tree, q->x,        q->y,        q->z,        v0);
  p8est_qcoord_to_vertex(f->conn, which_tree, q->x + qlen, q->y + qlen, q->z + qlen, v1);

  double x0 = f->origin[0] + v0[0] * f->scale[0];
  double y0 = f->origin[1] + v0[1] * f->scale[1];
  double z0 = f->origin[2] + v0[2] * f->scale[2];
  double x1 = f->origin[0] + v1[0] * f->scale[0];
  double y1 = f->origin[1] + v1[1] * f->scale[1];
  double z1 = f->origin[2] + v1[2] * f->scale[2];

  if (ctx->x <  x0 || ctx->x >= x1 ||
      ctx->y <  y0 || ctx->y >= y1 ||
      ctx->z <  z0 || ctx->z >= z1) {
    return 0;
  }
  if (local_num >= 0) {
    ctx->result = (int64_t) local_num;
  }
  return 1;
}

int64_t amr_forest_search_point_by_vertex_bbox(const AmrForest *f,
                                               double x, double y, double z) {
  bbox_search_ctx_t ctx = { x, y, z, -1, f };
  void *prev = f->p8est->user_pointer;
  f->p8est->user_pointer = &ctx;
  p8est_search_local(f->p8est,
                     /* call_post */ 0,
                     search_point_bbox_qf,
                     /* point_fn  */ NULL,
                     /* points    */ NULL);
  f->p8est->user_pointer = prev;
  return ctx.result;
}

int64_t amr_forest_search_point(const AmrForest *f, double x, double y, double z) {
  const double p[3] = { x, y, z };
  search_ctx_t ctx;
  p4est_topidx_t tree;
  p4est_qcoord_t qc[3];
  void *prev;

  if (!amr_point_to_tree(f, p, &tree, qc)) return -1;

  ctx.tree = tree;
  ctx.qc[0] = qc[0]; ctx.qc[1] = qc[1]; ctx.qc[2] = qc[2];
  ctx.result = -1;

  prev = f->p8est->user_pointer;
  f->p8est->user_pointer = &ctx;
  p8est_search_local(f->p8est,
                     /* call_post */ 0,
                     search_point_qf,
                     /* point_fn  */ NULL,
                     /* points    */ NULL);
  f->p8est->user_pointer = prev;
  return ctx.result;
}

typedef struct {
  const AmrForest *forest;
  double lo[3];
  double hi[3];
  int32_t *owners;
} partition_search_ctx_t;

static int partition_bounds(const AmrForest *f, p4est_topidx_t which_tree,
                            const p8est_quadrant_t *q,
                            double lo[3], double hi[3]) {
  double v0[3], v1[3];
  p4est_qcoord_t qlen = P8EST_QUADRANT_LEN(q->level);
  p8est_qcoord_to_vertex(f->conn, which_tree,
                         q->x, q->y, q->z, v0);
  p8est_qcoord_to_vertex(f->conn, which_tree,
                         q->x + qlen, q->y + qlen, q->z + qlen, v1);
  for (int d = 0; d < 3; ++d) {
    lo[d] = f->origin[d] + v0[d] * f->scale[d];
    hi[d] = f->origin[d] + v1[d] * f->scale[d];
  }
  return 1;
}

static int partition_overlap_cb(p8est_t *p8est,
                                p4est_topidx_t which_tree,
                                p8est_quadrant_t *q,
                                int pfirst, int plast, void *point) {
  (void) p8est;
  partition_search_ctx_t *ctx = (partition_search_ctx_t *) point;
  double qlo[3], qhi[3];
  partition_bounds(ctx->forest, which_tree, q, qlo, qhi);
  for (int d = 0; d < 3; ++d) {
    if (!(qlo[d] < ctx->hi[d] && ctx->lo[d] < qhi[d])) return 0;
  }
  if (pfirst == plast) {
    ctx->owners[pfirst] = 1;
    return 0;
  }
  return 1;
}

/* Point-ownership search context. `owner` stays -1 until a branch of the
 * global partition that contains the point turns out to have a single owner. */
typedef struct {
  const AmrForest *forest;
  double           p[3];
  int              owner;
} point_owner_ctx_t;

/* Owner of one point, as a `p8est_search_partition` point callback.
 *
 * Containment uses the SAME half-open rule as `search_point_qf` above --
 * `[qlo, qhi)` on every axis -- which is what makes `amr_forest_owner_rank`
 * and `amr_forest_search_point` answer about the same cell. Written as
 * `!(lo <= p && p < hi)` rather than `p < lo || p >= hi` so a NaN coordinate
 * is *rejected* (both comparisons false) instead of descending to a bogus
 * owner.
 *
 * Returning 0 prunes this point from the branch; returning 1 descends.
 * p8est only recurses into branches split across several ranks, so the first
 * containing branch with `pfirst == plast` is the answer. */
static int partition_point_owner_cb(p8est_t *p8est,
                                    p4est_topidx_t which_tree,
                                    p8est_quadrant_t *q,
                                    int pfirst, int plast, void *point) {
  (void) p8est;
  point_owner_ctx_t *ctx = (point_owner_ctx_t *) point;
  if (ctx->owner >= 0) return 0;              /* already decided */
  double qlo[3], qhi[3];
  partition_bounds(ctx->forest, which_tree, q, qlo, qhi);
  for (int d = 0; d < 3; ++d) {
    if (!(ctx->p[d] >= qlo[d] && ctx->p[d] < qhi[d])) return 0;
  }
  if (pfirst == plast) {
    ctx->owner = pfirst;
    return 0;
  }
  return 1;
}

/* The reference point-owner query: p8est walks its own global partition and
 * supplies `which_tree`, so this path assumes nothing at all about the brick
 * numbering. It costs one point callback per ROOT TREE (each returns 0 at once
 * unless it contains the point) plus a descent of the one split branch that
 * does -- O(trees) per point, independent of the leaf count.
 *
 * It is kept, exported, and shares no line of code with the fast path below,
 * because that makes it a usable oracle: `tests/brick_tree_map.rs` asserts the
 * two agree point for point, and `examples/point_query_cost.rs` times both. */
int amr_forest_owner_rank_by_partition_walk(const AmrForest *f,
                                            double x, double y, double z) {
  point_owner_ctx_t ctx = { .forest = f, .p = {x, y, z}, .owner = -1 };
  sc_array_t points;
  sc_array_init_data(&points, &ctx, sizeof(ctx), 1);
  p8est_search_partition(f->p8est, 0, NULL, partition_point_owner_cb, &points);
  return ctx.owner;
}

/* `p8est_comm_find_owner`'s initial guess. A CONSTANT on purpose: the binary
 * search reads only `global_first_position`, which is replicated
 * bit-identically, so the answer does not depend on the guess -- but passing
 * `f->p8est->mpirank` (what this function did before 2026-12-05) made the
 * answer formally a function of who asked, which is not a property a coupling
 * directory should have to argue about. */
#define AMR_OWNER_GUESS 0

/* Owner rank of a physical point, or -1 when no cell contains it.
 *
 * Reduce the point to its brick cell, look the root tree up in the map built
 * at construction, and binary-search p8est's replicated partition markers:
 * O(log mpisize) per point, with no per-tree work and no communication.
 *
 * The two defects this replaced, both measured on 2026-12-05 and recorded in
 * examples/VERIFICATION.md, were in the two halves of exactly this shape:
 *
 *  1. The tree index was computed as `cx + Tx*(cy + Ty*cz)`.
 *     `p8est_connectivity_new_brick` numbers trees in a bit-interleaved order
 *     over a power-of-two padded box instead, so on the 4x4x1 brick 8 of 16
 *     trees got a different index and, from np = 4 up, strictly interior
 *     points were routed to a rank that did not hold their cell. The fix is
 *     not "stop doing arithmetic" -- it is to do the arithmetic once, at
 *     construction, against p4est's own vertex query (`build_brick_tree_map`),
 *     and to index that map here. The intervening fix walked the whole
 *     partition per point, which was correct but gave up the O(log P) query.
 *  2. A point on the domain's upper boundary was clamped into the last
 *     quadrant of the last tree, naming an owner whose own leaf search
 *     answers None there. `amr_point_reduce` is half-open on every axis, and
 *     is the same reduction `amr_forest_search_point` uses, so
 *     `owner_rank(p) == r  <=>  rank r's search_point(p) finds a leaf` now
 *     holds by construction.
 *
 * Empty ranks: `p8est_comm_find_owner` can name a rank whose partition range
 * is empty when several ranks share a marker, where the partition walk's
 * `pfirst` is documented "guaranteed to be non-empty". The loop below steps
 * to the first non-empty rank at or after the answer, so both paths name a
 * rank that actually holds the quadrant. (Not gated: the in-process tests
 * cannot produce an empty rank, since a forest at min_level >= 1 has at least
 * 8 leaves per tree.) */
int amr_forest_owner_rank(const AmrForest *f, double x, double y, double z) {
  const double p[3] = { x, y, z };
  p4est_topidx_t tree;
  p4est_qcoord_t qc[3];
  p8est_quadrant_t q;
  int rank;

  if (!amr_point_to_tree(f, p, &tree, qc)) return -1;

  memset(&q, 0, sizeof(q));
  q.x = qc[0];
  q.y = qc[1];
  q.z = qc[2];
  q.level = P8EST_MAXLEVEL;

  rank = p8est_comm_find_owner(f->p8est, tree, &q, AMR_OWNER_GUESS);
  if (rank < 0 || rank >= f->p8est->mpisize) return -1;
  while (rank + 1 < f->p8est->mpisize &&
         f->p8est->global_first_quadrant[rank] ==
         f->p8est->global_first_quadrant[rank + 1]) {
    ++rank;
  }
  return rank;
}

int amr_forest_overlapping_ranks(const AmrForest *f,
                                 const double lo[3], const double hi[3],
                                 int32_t *out) {
  memset(out, 0, (size_t) f->p8est->mpisize * sizeof(*out));
  int degenerate = 1;
  for (int d = 0; d < 3; ++d) {
    if (lo[d] > hi[d]) return 0;
    if (lo[d] != hi[d]) degenerate = 0;
  }
  if (degenerate) {
    int owner = amr_forest_owner_rank(f, lo[0], lo[1], lo[2]);
    if (owner >= 0) out[owner] = 1;
    return owner >= 0;
  }
  partition_search_ctx_t ctx = { .forest = f, .owners = out };
  memcpy(ctx.lo, lo, sizeof(ctx.lo));
  memcpy(ctx.hi, hi, sizeof(ctx.hi));
  sc_array_t points;
  sc_array_init_data(&points, &ctx, sizeof(ctx), 1);
  p8est_search_partition(f->p8est, 0, NULL, partition_overlap_cb, &points);
  int count = 0;
  for (int r = 0; r < f->p8est->mpisize; ++r) count += out[r] != 0;
  return count;
}

/* ─── Phase 7: cross-rank ghost layer exposure ───────────────────────────
 *
 * p4est's ghost layer already underlies the AMR_NB_GHOST neighbor results.
 * These accessors expose it for field exchange: the (received) ghost
 * quadrants' geometry + owner-rank ranges, and the local "mirror" quadrants
 * other ranks need. p4est guarantees the mirrors this rank sends to rank R
 * are in the SAME order as the ghosts rank R receives from this rank, so a
 * matched send/recv halo plan lines up by construction. */

int amr_forest_mpisize(const AmrForest *f) { return f->p8est->mpisize; }
int amr_forest_mpirank(const AmrForest *f) { return f->p8est->mpirank; }

int64_t amr_forest_ghost_count(const AmrForest *f) {
  return (int64_t) f->ghost->ghosts.elem_count;
}

/* Geometry of every ghost (received) quadrant, in ghost-layer order
 * (grouped by owner rank ascending — matching ghost_proc_offsets). */
void amr_forest_fill_ghosts(const AmrForest *f, AmrLeafInfo *out) {
  p8est_ghost_t  *g = f->ghost;
  size_t          n = g->ghosts.elem_count;
  p4est_topidx_t  num_trees = (p4est_topidx_t) f->conn->num_trees;
  p4est_topidx_t  t = 0;
  for (size_t i = 0; i < n; ++i) {
    while (t + 1 < num_trees && (size_t) g->tree_offsets[t + 1] <= i) ++t;
    p8est_quadrant_t *q = p8est_quadrant_array_index(&g->ghosts, i);
    p4est_qcoord_t    qlen = P8EST_QUADRANT_LEN(q->level);
    double v0[3], v1[3];
    p8est_qcoord_to_vertex(f->conn, t, q->x,        q->y,        q->z,        v0);
    p8est_qcoord_to_vertex(f->conn, t, q->x + qlen, q->y + qlen, q->z + qlen, v1);
    AmrLeafInfo *info = &out[i];
    info->tree_id   = (int32_t) t;
    info->level     = (int8_t)  q->level;
    info->center[0] = f->origin[0] + 0.5 * (v0[0] + v1[0]) * f->scale[0];
    info->center[1] = f->origin[1] + 0.5 * (v0[1] + v1[1]) * f->scale[1];
    info->center[2] = f->origin[2] + 0.5 * (v0[2] + v1[2]) * f->scale[2];
    info->size[0]   = (v1[0] - v0[0]) * f->scale[0];
    info->size[1]   = (v1[1] - v0[1]) * f->scale[1];
    info->size[2]   = (v1[2] - v0[2]) * f->scale[2];
  }
}

/* Ghost recv ranges by owner rank: out[0..mpisize] — ghosts [out[r],out[r+1])
 * are owned by rank r. */
void amr_forest_ghost_proc_offsets(const AmrForest *f, int32_t *out) {
  p8est_ghost_t *g = f->ghost;
  int mpisize = f->p8est->mpisize;
  for (int r = 0; r <= mpisize; ++r) out[r] = (int32_t) g->proc_offsets[r];
}

/* Total mirror-send slots across all ranks. */
int64_t amr_forest_mirror_send_count(const AmrForest *f) {
  int mpisize = f->p8est->mpisize;
  return (int64_t) f->ghost->mirror_proc_offsets[mpisize];
}

/* Mirror send ranges by target rank: out[0..mpisize]. */
void amr_forest_mirror_proc_offsets(const AmrForest *f, int32_t *out) {
  p8est_ghost_t *g = f->ghost;
  int mpisize = f->p8est->mpisize;
  for (int r = 0; r <= mpisize; ++r) out[r] = (int32_t) g->mirror_proc_offsets[r];
}

/* Local quadrant index of each mirror-send slot k in [0, mirror_send_count).
 * Ordered by mirror_proc_offsets, matching the receiver's ghost order. */
void amr_forest_mirror_locals(const AmrForest *f, int32_t *out) {
  p8est_ghost_t *g = f->ghost;
  int mpisize = f->p8est->mpisize;
  int64_t total = (int64_t) g->mirror_proc_offsets[mpisize];
  for (int64_t k = 0; k < total; ++k) {
    p4est_locidx_t    mi = g->mirror_proc_mirrors[k];
    p8est_quadrant_t *mq = p8est_quadrant_array_index(&g->mirrors, mi);
    out[k] = (int32_t) mq->p.piggy3.local_num;
  }
}
