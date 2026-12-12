use field_core::{CachedGeometry, FvMesh, UniformMesh, UniformMeshConfig};

fn tracked_mesh() -> UniformMesh {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        ..Default::default()
    });
    assert!(mesh.geometry_revision().is_tracked());
    mesh
}

fn tagged_block<'a>(
    cache: &'a mut CachedGeometry<f64>,
    mesh: &UniformMesh,
    rows: usize,
    fills: &mut usize,
) -> &'a [f64] {
    cache
        .columns_with(mesh, rows, |_, mut columns| {
            *fills += 1;
            for col in 0..3 {
                for (row, value) in columns.column_mut(col).iter_mut().enumerate() {
                    *value = (100 * *fills + 10 * col + row) as f64;
                }
            }
        })
        .as_flat()
}

#[test]
fn flat_blocks_use_only_the_live_column_stride() {
    let mesh = tracked_mesh();
    let mut cache = CachedGeometry::<f64>::new(3);
    cache.reserve(7);
    let mut fills = 0;

    assert_eq!(
        tagged_block(&mut cache, &mesh, 7, &mut fills),
        &[
            100., 101., 102., 103., 104., 105., 106., 110., 111., 112., 113., 114., 115., 116.,
            120., 121., 122., 123., 124., 125., 126.,
        ]
    );
    let short = &[200., 201., 210., 211., 220., 221.];
    assert_eq!(tagged_block(&mut cache, &mesh, 2, &mut fills), short);
    assert_eq!(tagged_block(&mut cache, &mesh, 2, &mut fills), short);
    assert_eq!(
        tagged_block(&mut cache, &mesh, 5, &mut fills),
        &[
            300., 301., 302., 303., 304., 310., 311., 312., 313., 314., 320., 321., 322., 323.,
            324.,
        ]
    );
}

#[test]
fn only_the_repeated_row_count_skips_the_fill() {
    let mesh = tracked_mesh();
    let mut cache = CachedGeometry::<f64>::new(3);
    cache.reserve(7);
    let mut fills = 0;

    for (rows, expected_fills, expected_hits) in [(7, 1, 0), (2, 2, 0), (2, 2, 1), (5, 3, 1)] {
        tagged_block(&mut cache, &mesh, rows, &mut fills);
        assert_eq!(fills, expected_fills);
        assert_eq!(cache.recomputes(), expected_fills as u64);
        assert_eq!(cache.hits(), expected_hits);
    }
}
