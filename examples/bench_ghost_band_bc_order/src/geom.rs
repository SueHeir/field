//! The axis geometry under test: the interior edges of a graded axis, plus the
//! **out-of-domain ghost band** built by each of the three candidate
//! continuation rules.
//!
//! # The defect this exists to settle
//!
//! On a non-periodic axis a ghost cell outside the physical domain has no
//! owner, so its edges cannot be sliced out of the global edge array the way
//! every other ghost's are. `field_core::UniformMesh` continues the **end
//! spacing linearly**: every out-of-domain ghost gets the outermost interior
//! cell's width. Two other rules are equally defensible:
//!
//! | rule | low-side widths, outward | high-side widths, outward |
//! |---|---|---|
//! | `linear` (today's FIELD rule) | `d₀, d₀, d₀, …` | `d_{n−1}, d_{n−1}, …` |
//! | `geometric` (continue the grading) | `d₀/q, d₀/q², …` | `d_{n−1}·q, d_{n−1}·q², …` |
//! | `mirrored` (reflect the interior) | `d₀, d₁, d₂, …` | `d_{n−1}, d_{n−2}, …` |
//!
//! Note the identity that the whole study turns on: **at the first ghost layer
//! `linear` and `mirrored` are the same cell**, on both ends, for every `q`.
//! The low-side mirror of cell `0` has width `d₀`, which is exactly what the
//! linear continuation gives; the high-side mirror of cell `n−1` has width
//! `d_{n−1}`, ditto. They diverge only from the second layer outward. A
//! consumer that reads one ghost layer therefore *cannot* distinguish them, and
//! this bench — whose operator is two-point by construction — says so rather
//! than pretending to have measured a difference. [`RULES`] still carries all
//! three, and [`AxisGeom::layer_deltas`] reports how far apart they get.
//!
//! # What ties this to FIELD
//!
//! [`AxisGeom::from_rule`] with [`Rule::Linear`] is asserted, in `main.rs`,
//! **bitwise** equal to the centroids and widths a real
//! `field_core::UniformMesh` reports for the same configuration. That assertion
//! is a gate. Without it this file would be a model of FIELD's rule and a
//! conclusion drawn here would be a conclusion about the model.

/// Which continuation rule builds the out-of-domain band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// Continue the **end spacing** outward: every out-of-domain ghost gets the
    /// outermost interior cell's width. This is `field_core::UniformMesh`'s rule
    /// today (`uniform.rs`, `edge_at`: `global_edges[0] + g·d_first`).
    Linear,
    /// Continue the **grading**: widths keep the geometric ratio `q` outward,
    /// so the band is the stretching map's own continuation.
    Geometric,
    /// **Mirror** the interior about the boundary face: `E(−k) = 2E(0) − E(k)`.
    Mirrored,
}

/// The three rules, with their report labels, in a fixed order.
pub const RULES: [(Rule, &str); 3] =
    [(Rule::Linear, "linear"), (Rule::Geometric, "geometric"), (Rule::Mirrored, "mirrored")];

/// One axis's full cell geometry, ghost band included, indexed by **raw**
/// (ghost-inclusive) index `jr ∈ 0..n + 2·ng` exactly as
/// `StructuredMesh::idx_raw` indexes it. Interior cell `j` is `jr = j + ng`.
#[derive(Debug, Clone)]
pub struct AxisGeom {
    /// Interior cell count.
    pub n: usize,
    /// Ghost layers per side.
    pub ng: usize,
    /// Interior cell edges, length `n + 1`. `edges[0]` and `edges[n]` are the
    /// physical boundary faces the conditions are imposed on.
    pub edges: Vec<f64>,
    /// Cell centres by raw index, length `n + 2·ng`.
    pub c: Vec<f64>,
    /// Cell widths by raw index, length `n + 2·ng`.
    pub d: Vec<f64>,
}

impl AxisGeom {
    /// Build the band for `rule` on top of the given interior `edges`.
    ///
    /// `q` is the per-cell grading ratio the interior edges were built with; it
    /// is only read by [`Rule::Geometric`], which is the one rule that needs to
    /// know the *law* rather than just the sampled edges. That is itself a fact
    /// worth stating: a geometric continuation is only implementable in FIELD
    /// because the end ratio can be recovered from the last two interior widths
    /// (`d_last / d_second_last`), which is what a one-line change there would
    /// do — it does not need the user's `ratio` argument.
    #[must_use]
    pub fn from_rule(edges: &[f64], ng: usize, rule: Rule, q: f64) -> Self {
        let n = edges.len() - 1;
        assert!(n >= 1, "an axis with no cells has no band to continue");
        assert!(ng <= n, "a mirrored band needs ng <= n; got ng={ng}, n={n}");
        let d_first = edges[1] - edges[0];
        let d_last = edges[n] - edges[n - 1];

        // Extended edge array, index `g + ng` for g in -ng ..= n + ng.
        let mut e = vec![0.0f64; n + 1 + 2 * ng];
        for g in 0..=n {
            e[g + ng] = edges[g];
        }
        for k in 1..=ng {
            let (lo, hi) = match rule {
                Rule::Linear => (
                    edges[0] - (k as f64) * d_first,
                    edges[n] + (k as f64) * d_last,
                ),
                Rule::Geometric => {
                    // Accumulate the continued widths rather than closing the
                    // geometric sum, so that at q == 1 every term is bitwise
                    // `d_first` / `d_last` and the rule collapses onto `Linear`
                    // exactly instead of to within a rounding of it.
                    let mut slo = 0.0;
                    let mut shi = 0.0;
                    for m in 1..=k {
                        slo += d_first / q.powi(m as i32);
                        shi += d_last * q.powi(m as i32);
                    }
                    (edges[0] - slo, edges[n] + shi)
                }
                Rule::Mirrored => (
                    2.0 * edges[0] - edges[k],
                    2.0 * edges[n] - edges[n - k],
                ),
            };
            e[ng - k] = lo;
            e[ng + n + k] = hi;
        }

        let mut c = Vec::with_capacity(n + 2 * ng);
        let mut d = Vec::with_capacity(n + 2 * ng);
        for jr in 0..n + 2 * ng {
            let a = e[jr];
            let b = e[jr + 1];
            d.push(b - a);
            c.push(0.5 * (a + b));
        }
        Self { n, ng, edges: edges.to_vec(), c, d }
    }

    /// Raw index of interior cell `j`.
    #[must_use]
    pub fn raw(&self, j: usize) -> usize {
        j + self.ng
    }

    /// Centre of interior cell `j`.
    #[must_use]
    pub fn cc(&self, j: usize) -> f64 {
        self.c[self.raw(j)]
    }

    /// Width of interior cell `j`.
    #[must_use]
    pub fn dd(&self, j: usize) -> f64 {
        self.d[self.raw(j)]
    }

    /// Centre of the `k`-th out-of-domain ghost beyond the **low** end
    /// (`k = 1` is the first ghost).
    #[must_use]
    pub fn ghost_lo_c(&self, k: usize) -> f64 {
        self.c[self.ng - k]
    }

    /// Centre of the `k`-th out-of-domain ghost beyond the **high** end.
    #[must_use]
    pub fn ghost_hi_c(&self, k: usize) -> f64 {
        self.c[self.ng + self.n + k - 1]
    }

    /// Width of the `k`-th out-of-domain ghost beyond the low end.
    #[must_use]
    pub fn ghost_lo_d(&self, k: usize) -> f64 {
        self.d[self.ng - k]
    }

    /// Width of the `k`-th out-of-domain ghost beyond the high end.
    #[must_use]
    pub fn ghost_hi_d(&self, k: usize) -> f64 {
        self.d[self.ng + self.n + k - 1]
    }

    /// Edges of the `k`-th low-end out-of-domain ghost, `(lo, hi)` — what the
    /// `prescribed` arm integrates the manufactured solution over.
    #[must_use]
    pub fn ghost_lo_span(&self, k: usize) -> (f64, f64) {
        let cc = self.ghost_lo_c(k);
        let dd = self.ghost_lo_d(k);
        (cc - 0.5 * dd, cc + 0.5 * dd)
    }

    /// Edges of the `k`-th high-end out-of-domain ghost, `(lo, hi)`.
    #[must_use]
    pub fn ghost_hi_span(&self, k: usize) -> (f64, f64) {
        let cc = self.ghost_hi_c(k);
        let dd = self.ghost_hi_d(k);
        (cc - 0.5 * dd, cc + 0.5 * dd)
    }

    /// The axis extent, which every geometric deviation is reported relative to.
    #[must_use]
    pub fn extent(&self) -> f64 {
        self.edges[self.n] - self.edges[0]
    }

    /// Largest `|h_{j+1}/h_j − 1|` over the interior — the per-cell grading
    /// ratio minus one, measured rather than taken from the argument.
    ///
    /// This is the bench's **precondition on the mesh family**. For an order of
    /// accuracy to mean anything the sequence of meshes must be one fixed smooth
    /// stretching map sampled more finely, which requires this number to decay
    /// like `h`. Holding the per-cell ratio fixed instead (the `fixed` family)
    /// leaves it constant, and then the coarse end of the axis never refines at
    /// all. Reported at every rung; see README.md.
    #[must_use]
    pub fn grade_dq(&self) -> f64 {
        let mut m = 0.0f64;
        for j in 0..self.n - 1 {
            m = m.max((self.dd(j + 1) / self.dd(j) - 1.0).abs());
        }
        m
    }

    /// `max_j h_j / min_j h_j` over interior cells — the spread of the mesh, and
    /// the proxy this bench withholds a rung on when the tridiagonal system it
    /// produces is dominated by round-off.
    #[must_use]
    pub fn spread(&self) -> f64 {
        let mut lo = f64::INFINITY;
        let mut hi: f64 = 0.0;
        for j in 0..self.n {
            lo = lo.min(self.dd(j));
            hi = hi.max(self.dd(j));
        }
        hi / lo
    }

    /// Per-layer `|Δ centre|` against `other`, as a fraction of the axis
    /// extent: `[(layer, low-end Δ, high-end Δ)]` for layers `1..=ng`.
    ///
    /// This is the quantity `bench_stretched_ghost_geometry` measured and
    /// refused to gate. Reporting it here from an independent implementation is
    /// the cross-check on that number.
    #[must_use]
    pub fn layer_deltas(&self, other: &AxisGeom) -> Vec<(usize, f64, f64)> {
        let l = self.extent();
        (1..=self.ng)
            .map(|k| {
                (
                    k,
                    (self.ghost_lo_c(k) - other.ghost_lo_c(k)).abs() / l,
                    (self.ghost_hi_c(k) - other.ghost_hi_c(k)).abs() / l,
                )
            })
            .collect()
    }
}
