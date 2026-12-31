use field_p4est::{transfer_recursive, ForestGrid, ForestLayout};
use std::{env, process::Command};

const CHILD: &str = "FIELD_MISSING_SOURCE_CHILD";

fn child() {
    let grid = ForestGrid::new(ForestLayout {
        trees_x: 2,
        trees_y: 1,
        trees_z: 1,
        xmin: 0.0,
        xmax: 2.0,
        ymin: 0.0,
        ymax: 1.0,
        zmin: 0.0,
        zmax: 1.0,
        min_level: 0,
    })
    .unwrap();
    let size = grid.mpisize();
    println!("rank-test size={size}");
    let rank = grid.mpirank();
    let geom: Vec<_> = grid.leaves().iter().map(|l| (l.center, l.size)).collect();
    let values = vec![7.0; geom.len()];
    for (fault, x) in [(0, 1.75), (size - 1, 0.25)] {
        // Only the faulting rank has a destination leaf in this batch.
        if rank == fault {
            let point = [x, 0.25, 0.75];
            let owner = grid.owner_rank_at(point).unwrap();
            assert_ne!(owner, rank as i32);
            let result = transfer_recursive(&geom, &values, point, [0.5; 3], &|_| unreachable!());
            println!("fault={fault} error={}", result.unwrap_err());
        }
    }
    drop(grid);
    field_p4est::finalize();
    println!("finished rank={rank} cells={}", geom.len());
}

fn main() {
    if env::var_os(CHILD).is_some() {
        return child();
    }
    let mut passed = true;
    for size in [2, 4] {
        let output = Command::new("mpirun")
            .args([
                "--timeout",
                "60",
                "--oversubscribe",
                "-np",
                &size.to_string(),
            ])
            .arg(env::current_exe().unwrap())
            .arg("--nocapture")
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        print!("{stdout}");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            stdout
                .lines()
                .filter(|l| *l == format!("rank-test size={size}"))
                .count(),
            size
        );
        for rank in 0..size {
            assert!(stdout.contains(&format!("finished rank={rank} cells=")));
        }
        if size == 4 {
            assert!(stdout.contains("cells=0"));
        }
        for (fault, x) in [(0, 1.75), (size - 1, 0.25)] {
            passed &= stdout.lines().any(|line| {
                line.starts_with(&format!("fault={fault} error="))
                    && line.contains(&format!("[{x}, 0.25, 0.75]"))
            });
        }
    }
    assert!(
        passed,
        "missing source must return an error naming the point"
    );
}
