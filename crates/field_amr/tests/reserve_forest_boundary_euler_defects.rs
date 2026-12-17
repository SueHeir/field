use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;
use std::collections::{BTreeMap, BTreeSet};

type Vertex = [i32; 3];
type Tile = [Vertex; 4];
type Edge = (Vertex, Vertex);

fn boundary(keep: impl Fn([i32; 3]) -> bool) -> BTreeSet<Tile> {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 3,
        ncz: 3,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0; 3],
        depth: vec![([1, 0, 1], 2), ([0, 1, 1], 1)],
    });
    let selected =
        |c| mesh.is_local_cell(c) && keep(mesh.cell_centroid(c).map(|x| x.floor() as i32));
    let mut tiles = BTreeSet::new();
    mesh.for_each_face(&mut |face| {
        if selected(face.owner) == selected(face.other) {
            return;
        }
        let normal = face.area_normal;
        let axis = normal.iter().position(|&x| x != 0.0).expect("zero normal");
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        assert_eq!([normal[u], normal[v]], [0.0; 2]);
        let area = normal[axis].abs() * 16.0;
        let side = area.sqrt() as i32;
        assert!(matches!(side, 1 | 2 | 4));
        assert_eq!(area, f64::from(side * side));

        let mut corner = face.centroid.map(|x| x * 4.0);
        for d in [u, v] {
            corner[d] -= f64::from(side) / 2.0;
        }
        let origin = corner.map(|x| {
            assert_eq!(x.fract(), 0.0, "off-grid corner {corner:?}");
            x as i32
        });
        for i in 0..side {
            for j in 0..side {
                let tile = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(du, dv)| {
                    let mut p = origin;
                    p[u] += i + du;
                    p[v] += j + dv;
                    assert!(p.iter().all(|x| (0..=12).contains(x)));
                    p
                });
                assert!(tiles.insert(tile), "duplicate tile {tile:?}");
            }
        }
    });
    tiles
}

fn edges([a, b, c, d]: Tile) -> [Edge; 4] {
    [(a, b), (b, c), (c, d), (d, a)].map(|(p, q)| (p.min(q), p.max(q)))
}

fn components(mut tiles: BTreeSet<Tile>) -> Vec<BTreeSet<Tile>> {
    let mut incident = BTreeMap::<Edge, Vec<Tile>>::new();
    for &tile in &tiles {
        for edge in edges(tile) {
            incident.entry(edge).or_default().push(tile);
        }
    }
    for (edge, neighbors) in &incident {
        assert_eq!(neighbors.len(), 2, "edge {edge:?}");
    }

    let mut result = Vec::new();
    while let Some(seed) = tiles.pop_first() {
        let mut pending = vec![seed];
        let mut component = BTreeSet::new();
        while let Some(tile) = pending.pop() {
            component.insert(tile);
            for edge in edges(tile) {
                for &neighbor in &incident[&edge] {
                    if tiles.remove(&neighbor) {
                        pending.push(neighbor);
                    }
                }
            }
        }
        result.push(component);
    }
    result.sort_by_key(BTreeSet::len);
    result
}

fn check(
    surface: &BTreeSet<Tile>,
    area: usize,
    counts: (usize, usize, usize),
    euler: usize,
    valences: &[(usize, usize)],
) {
    let edges: BTreeSet<_> = surface.iter().copied().flat_map(edges).collect();
    let mut degree = BTreeMap::<Vertex, usize>::new();
    for &(a, b) in &edges {
        *degree.entry(a).or_default() += 1;
        *degree.entry(b).or_default() += 1;
    }
    let (v, e, f) = (degree.len(), edges.len(), surface.len());
    assert_eq!(f, 16 * area);
    assert_eq!((v, e, f), counts);
    assert_eq!(v + f - e, euler);
    let mut histogram = BTreeMap::new();
    for n in degree.into_values() {
        *histogram.entry(n).or_insert(0usize) += 1;
    }
    assert_eq!(histogram, valences.iter().copied().collect());
}

#[test]
fn central_cavity_has_two_spherical_boundaries() {
    let surfaces = components(boundary(|cell| cell != [1, 1, 1]));
    assert_eq!(surfaces.len(), 2);
    check(&surfaces[0], 6, (98, 192, 96), 2, &[(3, 8), (4, 90)]);
    check(&surfaces[1], 54, (866, 1728, 864), 2, &[(3, 8), (4, 858)]);
}

#[test]
fn central_z_tunnel_has_one_toroidal_boundary() {
    let surfaces = components(boundary(|[x, y, _]| [x, y] != [1, 1]));
    assert_eq!(surfaces.len(), 1);
    check(
        &surfaces[0],
        64,
        (1024, 2048, 1024),
        0,
        &[(3, 8), (4, 1008), (5, 8)],
    );
}
