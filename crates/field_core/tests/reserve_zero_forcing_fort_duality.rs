use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

struct Grid {
    mesh: UniformMesh,
    bit: Vec<u16>,
    full: u16,
}

impl Grid {
    fn new(nx: usize, ny: usize, nz: usize) -> Self {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx,
            ny,
            nz,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [nx as f64, ny as f64, nz as f64],
            ..Default::default()
        });
        // Ghost cells keep bit zero, so a face is interior iff both bits are nonzero.
        let mut bit = vec![0; mesh.n_cells_total()];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    bit[StructuredMesh::idx(&mesh, i, j, k)] = 1 << (i + nx * (j + ny * k));
                }
            }
        }
        Self {
            mesh,
            bit,
            full: (1 << (nx * ny * nz)) - 1,
        }
    }

    fn divergence(&self, set: u16) -> Vec<f64> {
        let u = |c: usize| f64::from(u8::from(self.bit[c] & set != 0));
        face_divergence(&self.mesh, |f| {
            if self.bit[f.owner] == 0 || self.bit[f.other] == 0 {
                0.0
            } else {
                u(f.other) - u(f.owner)
            }
        })
    }

    fn rounds(&self, black: u16) -> Option<usize> {
        let mut white = self.full ^ black;
        let mut rounds = 0;
        while white != 0 {
            let div = self.divergence(white);
            let mut targets = 0;
            self.mesh.for_each_face(&mut |f| {
                for (a, b) in [(f.owner, f.other), (f.other, f.owner)] {
                    if self.bit[a] != 0
                        && self.bit[a] & white == 0
                        && self.bit[b] & white != 0
                        && div[a] == 1.0
                    {
                        targets |= self.bit[b];
                    }
                }
            });
            if targets == 0 {
                return None;
            }
            white &= !targets;
            rounds += 1;
        }
        Some(rounds)
    }
}

#[test]
fn cube_forcing_by_size_and_rounds() {
    let grid = Grid::new(2, 2, 2);
    let mut counts = BTreeMap::new();
    for black in 0..=grid.full {
        if let Some(rounds) = grid.rounds(black) {
            *counts.entry((black.count_ones(), rounds)).or_insert(0) += 1;
        }
    }
    assert_eq!(
        counts,
        BTreeMap::from([
            ((4, 1), 6),
            ((4, 2), 24),
            ((5, 1), 24),
            ((5, 2), 24),
            ((6, 1), 28),
            ((7, 1), 8),
            ((8, 0), 1),
        ])
    );
}

fn histogram(sets: &[u16]) -> [usize; 13] {
    let mut counts = [0; 13];
    for set in sets {
        counts[set.count_ones() as usize] += 1;
    }
    counts
}

#[test]
fn rectangle_minimal_fort_transversals_equal_forcing_sets() {
    let grid = Grid::new(3, 4, 1);
    let forts: Vec<_> = (1..=grid.full)
        .filter(|&set| {
            let div = grid.divergence(set);
            grid.bit
                .iter()
                .enumerate()
                .all(|(c, &bit)| bit == 0 || bit & set != 0 || div[c] != 1.0)
        })
        .collect();
    assert_eq!(
        histogram(&forts),
        [0, 0, 0, 0, 0, 6, 54, 132, 197, 146, 58, 12, 1]
    );

    let minimal: Vec<_> = forts
        .iter()
        .copied()
        .filter(|&set| {
            !forts
                .iter()
                .any(|&other| other != set && other & set == other)
        })
        .collect();
    assert_eq!(
        histogram(&minimal),
        [0, 0, 0, 0, 0, 6, 32, 8, 0, 0, 0, 0, 0]
    );

    let hitting: Vec<_> = (0..=grid.full)
        .filter(|&black| minimal.iter().all(|&fort| black & fort != 0))
        .collect();
    let forcing: Vec<_> = (0..=grid.full)
        .filter(|&black| grid.rounds(black).is_some())
        .collect();
    assert_eq!(
        histogram(&hitting),
        [0, 0, 0, 26, 186, 556, 854, 786, 495, 220, 66, 12, 1]
    );
    assert_eq!(histogram(&forcing), histogram(&hitting));
    assert_eq!(forcing, hitting);
}
