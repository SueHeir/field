use field_core::{Bounds3, PartitionDirectory, PartitionExtent};

fn slab(lo: f64, hi: f64) -> Bounds3 {
    Bounds3::new([lo, 0.0, 0.0], [hi, 1.0, 1.0])
}

fn directories() -> [PartitionDirectory; 2] {
    let mut pieces =
        [(3, 4.0), (2, 5.0), (3, 0.0), (0, 1.0), (3, 2.0)].map(|(role_rank, x)| PartitionExtent {
            role_rank,
            bounds: slab(x, x + 1.0),
        });
    let shuffled = PartitionDirectory::new(4, slab(0.0, 6.0), pieces.to_vec());
    pieces.reverse();
    [
        shuffled,
        PartitionDirectory::new(4, slab(0.0, 6.0), pieces.to_vec()),
    ]
}

#[test]
fn point_ownership_respects_seams_and_the_gap_in_either_order() {
    for directory in directories() {
        for (point, expected) in [
            ([0.0; 3], Some(3)),
            ([0.5, 0.5, 0.5], Some(3)),
            ([1.0, 0.5, 0.5], Some(0)),
            ([2.0, 0.5, 0.5], Some(3)),
            ([2.5, 0.5, 0.5], Some(3)),
            ([3.0, 0.5, 0.5], None),
            ([3.5, 0.5, 0.5], None),
            ([4.0, 0.5, 0.5], Some(3)),
            ([4.5, 0.5, 0.5], Some(3)),
            ([5.0, 0.5, 0.5], Some(2)),
            ([6.0, 1.0, 1.0], Some(2)),
            ([6.5, 0.5, 0.5], None),
        ] {
            assert_eq!(directory.owner_rank(point), expected, "{point:?}");
            assert_eq!(
                directory.overlapping_ranks(Bounds3::new(point, point)),
                expected.as_slice(),
                "{point:?}"
            );
        }
    }
}

#[test]
fn supports_return_sorted_unique_ranks_in_either_order() {
    for directory in directories() {
        for (support, expected) in [
            (slab(0.0, 6.0), &[0, 2, 3][..]),
            (slab(0.5, 2.5), &[0, 3]),
            (slab(1.0, 2.0), &[0]),
            (slab(2.5, 4.5), &[3]),
            (slab(3.0, 4.0), &[]),
            (slab(4.5, 5.5), &[2, 3]),
            (slab(6.0, 7.0), &[]),
        ] {
            assert_eq!(
                directory.overlapping_ranks(support),
                expected,
                "{support:?}"
            );
        }
    }
}
