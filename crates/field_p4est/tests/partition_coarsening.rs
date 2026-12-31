use field_p4est::{ForestGrid, ForestLayout};
use std::{env, process::Command};

const CHILD: &str = "FIELD_P4EST_COARSEN_CHILD";

fn run_rank() {
    let mut grid = ForestGrid::new(ForestLayout {
        trees_x: 1,
        trees_y: 1,
        trees_z: 1,
        xmin: 0.0,
        xmax: 1.0,
        ymin: 0.0,
        ymax: 1.0,
        zmin: 0.0,
        zmax: 1.0,
        min_level: 2,
    })
    .unwrap();
    println!("rank-test size={}", grid.mpisize());
    assert_eq!(grid.leaf_count(), 64);
    grid.coarsen(0, |_, _, _, _| true);
    println!(
        "global={} local={}",
        grid.leaf_count(),
        grid.n_local_leaves()
    );
    drop(grid);
    field_p4est::finalize();
}

fn main() {
    if env::var_os(CHILD).is_some() {
        return run_rank();
    }

    let mut failures = Vec::new();
    for size in 1..=4 {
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
            .expect("launch mpirun");
        let stdout = String::from_utf8(output.stdout).unwrap();
        print!("{stdout}");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let count = |line: &str| stdout.lines().filter(|s| *s == line).count();
        assert_eq!(count(&format!("rank-test size={size}")), size);
        if count("global=1 local=1") != 1 || count("global=1 local=0") != size - 1 {
            failures.push(size);
        }
    }
    assert!(
        failures.is_empty(),
        "expected one global leaf and one owner; failed sizes: {failures:?}"
    );
}
