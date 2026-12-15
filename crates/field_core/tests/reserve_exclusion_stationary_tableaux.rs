use std::collections::BTreeMap;

use field_core::{operators::face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

fn line(nx: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, 2.0, 3.0],
        ..Default::default()
    })
}

fn interior_moves(word: &[u8]) -> impl Iterator<Item = usize> + '_ {
    (1..word.len()).filter(|&j| word[j - 1] == 1 && word[j] == 0)
}

fn jump<const N: usize>(mesh: &UniformMesh, word: [u8; N], j: usize) -> [u8; N] {
    let div = face_divergence(mesh, |f| {
        if f.centroid[0] == j as f64 {
            f.area_normal[0]
        } else {
            0.0
        }
    });
    std::array::from_fn(|i| {
        let value = f64::from(word[i]) - div[mesh.idx(i, 0, 0)];
        let bit = match value {
            0.0 => 0,
            1.0 => 1,
            _ => panic!("{word:?}, plane {j}, cell {i}: nonbinary result {value}"),
        };
        let expected = if i + 1 == j {
            0
        } else if i == j {
            1
        } else {
            word[i]
        };
        assert_eq!(bit, expected, "{word:?}, plane {j}, cell {i}");
        bit
    })
}

fn weight(word: &[u8]) -> i32 {
    let Some(i) = word.windows(2).position(|pair| pair == [1, 0]) else {
        return 1;
    };
    let mut shorter = word.to_vec();
    shorter.remove(i + 1);
    let keep_one = weight(&shorter);
    shorter[i] = 0;
    keep_one + weight(&shorter)
}

#[test]
fn open_chain_balances_matrix_product_weights() {
    let mesh = line(5);
    let mut residual = BTreeMap::new();
    let mut total = 0;
    let mut occupied = [0; 5];
    let mut current = [0; 6];

    for mask in 0_u8..32 {
        let word: [u8; 5] = std::array::from_fn(|i| (mask >> (4 - i)) & 1);
        let w = weight(&word);
        total += w;
        for (sum, bit) in occupied.iter_mut().zip(word) {
            *sum += w * i32::from(bit);
        }
        let injection = (word[0] == 0).then_some(0);
        let exit = (word[4] == 1).then_some(5);
        for j in injection
            .into_iter()
            .chain(interior_moves(&word))
            .chain(exit)
        {
            let next = jump(&mesh, word, j);
            *residual.entry(word).or_insert(0) -= w;
            *residual.entry(next).or_insert(0) += w;
            current[j] += w;
        }
    }
    assert_eq!(residual.len(), 32);
    for (word, balance) in residual {
        assert_eq!(balance, 0, "{word:?}");
    }
    assert_eq!(total, 132);
    assert_eq!(occupied, [90, 76, 66, 56, 42]);
    assert_eq!(current, [42; 6]);
}

#[test]
fn closed_chain_histories_match_rectangular_hook_length() {
    let mesh = line(6);
    let mut paths = BTreeMap::from([([1, 1, 1, 0, 0, 0], 1_u32)]);
    for (layer, expected) in [1, 2, 4, 8, 16, 26, 42, 42, 42].into_iter().enumerate() {
        let mut next = BTreeMap::new();
        for (word, count) in paths {
            for j in interior_moves(&word) {
                *next.entry(jump(&mesh, word, j)).or_insert(0) += count;
            }
        }
        assert_eq!(next.values().sum::<u32>(), expected, "layer {}", layer + 1);
        paths = next;
    }
    let hooks = 5 * 4_u32.pow(2) * 3_u32.pow(3) * 2_u32.pow(2);
    let tableaux = (1..=9).product::<u32>() / hooks;
    assert_eq!(tableaux, 42);
    let terminal = [0, 0, 0, 1, 1, 1];
    assert_eq!(paths, BTreeMap::from([(terminal, tableaux)]));
    assert_eq!(interior_moves(&terminal).next(), None);
}
