//! Compiles the p4est C shim and links the p4est + `sc` libraries.
//!
//! # How the p4est install is found
//!
//! p4est is a C library cargo cannot provision, so this script searches for an
//! install and uses the **first** hit:
//!
//! 1. **`P4EST_PREFIX`** — an explicit install prefix (holding `include/` and
//!    `lib/`). If it is set but holds no p4est, the script panics instead of
//!    falling through: a build that quietly links a *different* p4est than the
//!    one asked for is worse than a build that fails.
//! 2. **`pkg-config p4est`** — any install that ships a `p4est.pc`, including
//!    one in a user directory reached via `PKG_CONFIG_PATH`. This is the same
//!    mechanism the MPI half of this script already uses. Note that Debian and
//!    Ubuntu name their file `p4est-<version>.pc`, so `libp4est-dev` is *not*
//!    found this way — step 3 is what covers the distro package.
//! 3. **Standard prefixes**, system scope first: `/usr/local`, `/usr`,
//!    `$HOME/.local`, `/opt/homebrew`, `/opt/local`. `apt install libp4est-dev`
//!    (what CI does) lands in `/usr` and needs no environment variable at all.
//!    A user-level install that must win over a distro one is named explicitly
//!    with `P4EST_PREFIX` or `PKG_CONFIG_PATH`.
//! 4. **Homebrew**, via `brew --prefix p4est` then `brew --prefix` — covers a
//!    Homebrew at a non-default prefix (Intel Macs, custom `HOMEBREW_PREFIX`).
//! 5. **`../toy-cfd/third_party/p4est-install`**, relative to the FIELD
//!    checkout (`../../../toy-cfd/...` from this crate's directory, which is
//!    the path the old hard-coded fallback used) — the prebuilt install on
//!    the original development box. Last, because it exists on exactly one
//!    machine; it used to be the only fallback, which is why this crate could
//!    not be built anywhere else without a hand-set environment variable.
//!
//! If every probe misses, the panic lists each location that was tried, in
//! order, with what it would have taken to make it match. On success the chosen
//! install is echoed as a one-line `cargo:warning`, so a build that picked up an
//! unexpected p4est says so up front rather than failing obscurely at link time
//! or, worse, producing numbers from a library nobody meant to use.
//!
//! Headers found, libraries not: a prefix counts as a p4est install only if it
//! has **both** the header the shim includes and a directory holding
//! `libp4est.{a,so,dylib}` (`lib/`, `lib64/`, or a multiarch subdirectory such
//! as `lib/x86_64-linux-gnu/`). Static archives are preferred when present,
//! which keeps the link self-contained as it has always been here.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The header `csrc/shim.c` actually includes. Probing for *this file* rather
/// than for an `include/` directory is what makes a candidate like `/usr`
/// meaningful: `/usr/include` exists on every machine, p4est or no p4est.
const PROBE_HEADER: &str = "p8est_bits.h";

/// p4est libraries, in link order (`p4est` depends on `sc`).
const P4EST_LIBS: [&str; 2] = ["p4est", "sc"];

/// A resolved p4est install — everything the rest of the script needs.
struct P4est {
    /// Which probe produced this, for the `cargo:warning` breadcrumb.
    source: String,
    include_dirs: Vec<PathBuf>,
    lib_dirs: Vec<PathBuf>,
    /// `cargo:rustc-link-lib` specs in link order, e.g. `static=p4est`.
    link_libs: Vec<String>,
}

fn main() {
    let p4est = discover_p4est();
    println!(
        "cargo:warning=field_p4est: p4est from {} (libs: {})",
        p4est.source,
        p4est.link_libs.join(", ")
    );

    // Ask pkg-config for the active Open MPI installation. Keep the historical
    // Homebrew paths as a fallback for machines where `ompi.pc` is absent.
    let mpi = pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("ompi")
        .ok();
    let mpi_includes = mpi
        .as_ref()
        .map(|lib| lib.include_paths.clone())
        .unwrap_or_else(|| vec![PathBuf::from("/opt/homebrew/Cellar/open-mpi/5.0.9/include")]);
    let mpi_libs = mpi
        .as_ref()
        .map(|lib| lib.link_paths.clone())
        .unwrap_or_else(|| vec![PathBuf::from("/opt/homebrew/Cellar/open-mpi/5.0.9/lib")]);

    let mut build = cc::Build::new();
    build.file("csrc/shim.c");
    for include in p4est.include_dirs.iter().chain(mpi_includes.iter()) {
        build.include(include);
    }
    build
        .flag_if_supported("-Wno-unused-parameter")
        .compile("field_p4est_shim");

    for dir in p4est.lib_dirs.iter().chain(mpi_libs.iter()) {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for lib in &p4est.link_libs {
        println!("cargo:rustc-link-lib={}", lib);
    }
    println!("cargo:rustc-link-lib=mpi");
    println!("cargo:rustc-link-lib=z");
    println!("cargo:rustc-link-lib=m");

    println!("cargo:rerun-if-changed=csrc/shim.c");
    println!("cargo:rerun-if-changed=csrc/shim.h");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=P4EST_PREFIX");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=HOME");
}

/// Run the probe order documented at the top of this file; panic with the full
/// ordered list of misses if nothing is found.
fn discover_p4est() -> P4est {
    let mut tried: Vec<String> = Vec::new();

    // 1. Explicit prefix. Set-but-wrong is fatal, never a fall-through.
    match std::env::var("P4EST_PREFIX") {
        Ok(raw) if !raw.trim().is_empty() => {
            let prefix = PathBuf::from(raw.trim());
            match from_prefix(&format!("P4EST_PREFIX={}", prefix.display()), &prefix) {
                Ok(found) => return found,
                Err(why) => panic!(
                    "P4EST_PREFIX is set to {} but that is not a usable p4est install: {why}.\n\
                     Point P4EST_PREFIX at a prefix holding include/{PROBE_HEADER} and \
                     lib/libp4est.*, or unset it to let this build script search pkg-config, \
                     the standard prefixes and Homebrew.",
                    prefix.display()
                ),
            }
        }
        _ => tried.push("P4EST_PREFIX: unset (or empty)".to_string()),
    }

    // 2. pkg-config, which also picks up user installs via PKG_CONFIG_PATH.
    match pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("p4est")
    {
        Ok(lib) => return from_pkg_config(lib),
        Err(e) => {
            // pkg_config's own Display runs to a dozen lines (the full command
            // line plus pkg-config's stdout). Keep its first real line, so the
            // ordered list of locations tried stays readable.
            let reason = e
                .to_string()
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or("not found")
                .to_string();
            tried.push(format!(
                "pkg-config `p4est`: {reason} (set PKG_CONFIG_PATH=<prefix>/lib/pkgconfig for \
                 an install outside the default pkg-config path; note Debian/Ubuntu ship \
                 p4est-<version>.pc, which this probe does not match)"
            ));
        }
    }

    // 3. Standard prefixes.
    for prefix in standard_prefixes() {
        match from_prefix(&format!("standard prefix {}", prefix.display()), &prefix) {
            Ok(found) => return found,
            Err(why) => tried.push(format!("{}: {why}", prefix.display())),
        }
    }

    // 4. Homebrew at a non-default prefix. `brew --prefix p4est` answers with
    //    the keg itself when the formula is installed; `brew --prefix` is the
    //    fallback for an install linked into the main tree.
    for args in [&["--prefix", "p4est"][..], &["--prefix"][..]] {
        match brew_prefix(args) {
            Some(prefix) => match from_prefix(&format!("brew {}", args.join(" ")), &prefix) {
                Ok(found) => return found,
                Err(why) => tried.push(format!(
                    "brew {} -> {}: {why}",
                    args.join(" "),
                    prefix.display()
                )),
            },
            None => tried.push(format!(
                "brew {}: no answer (Homebrew absent, or the formula is not installed)",
                args.join(" ")
            )),
        }
    }

    // 5. The toy-cfd sibling checkout, last.
    let toy_cfd = toy_cfd_prefix();
    match from_prefix(&format!("toy-cfd sibling {}", toy_cfd.display()), &toy_cfd) {
        Ok(found) => return found,
        Err(why) => tried.push(format!("{}: {why}", toy_cfd.display())),
    }

    panic!(
        "no p4est install found. Tried, in order:\n  {}\n\n\
         Fix it with any one of:\n\
         \x20 - Debian/Ubuntu: `sudo apt-get install -y libp4est-dev` (found at /usr, no env var needed)\n\
         \x20 - macOS: `brew install p4est`\n\
         \x20 - a source build: `./configure --prefix=$HOME/.local/p4est --enable-mpi && make install`,\n\
         \x20   then either `P4EST_PREFIX=$HOME/.local/p4est` or\n\
         \x20   `PKG_CONFIG_PATH=$HOME/.local/p4est/lib/pkgconfig`\n\n\
         field_p4est and examples/p4est_crossrank_halo are outside the workspace's \
         default-members for exactly this reason, so a plain `cargo build` in a fresh \
         clone does not need p4est at all.",
        tried.join("\n  ")
    );
}

/// Prefixes searched when nothing explicit is given, system scope first.
fn standard_prefixes() -> Vec<PathBuf> {
    let mut prefixes = vec![PathBuf::from("/usr/local"), PathBuf::from("/usr")];
    if let Some(home) = std::env::var_os("HOME") {
        prefixes.push(PathBuf::from(home).join(".local"));
    }
    // The default Apple-silicon Homebrew prefix, then MacPorts.
    prefixes.push(PathBuf::from("/opt/homebrew"));
    prefixes.push(PathBuf::from("/opt/local"));
    prefixes
}

/// `<GitHub>/toy-cfd/third_party/p4est-install`, derived from this crate's
/// location: `.../field/crates/field_p4est` -> `.../field` -> `.../<GitHub>`.
fn toy_cfd_prefix() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let github = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.clone());
    github
        .join("toy-cfd")
        .join("third_party")
        .join("p4est-install")
}

/// Ask Homebrew for a prefix. Returns `None` when `brew` is missing or the
/// query fails (e.g. the formula is not installed).
fn brew_prefix(args: &[&str]) -> Option<PathBuf> {
    let out = Command::new("brew").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let path = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

/// Validate one install prefix. `Err` carries the reason, which ends up either
/// in the `P4EST_PREFIX` panic or in the list of locations tried.
fn from_prefix(source: &str, prefix: &Path) -> Result<P4est, String> {
    let include = prefix.join("include");
    if !include.join(PROBE_HEADER).exists() {
        return Err(format!("no {}", include.join(PROBE_HEADER).display()));
    }
    let lib_dir = find_lib_dir(prefix).ok_or_else(|| {
        format!(
            "headers at {} but no libp4est.{{a,so,dylib}} under {}",
            include.display(),
            prefix.join("lib").display()
        )
    })?;
    let lib_dirs = vec![lib_dir];
    Ok(P4est {
        source: source.to_string(),
        include_dirs: vec![include],
        link_libs: P4EST_LIBS.iter().map(|n| link_spec(n, &lib_dirs)).collect(),
        lib_dirs,
    })
}

/// Build a `P4est` from a successful pkg-config probe. Empty `-I`/`-L` lists
/// are normal for a system install (the compiler and linker already search
/// those directories), so they are not treated as a failure.
fn from_pkg_config(lib: pkg_config::Library) -> P4est {
    let lib_dirs = lib.link_paths.clone();
    let mut names: Vec<String> = lib.libs.clone();
    if names.is_empty() {
        names = P4EST_LIBS.iter().map(|n| n.to_string()).collect();
    }
    P4est {
        source: "pkg-config `p4est`".to_string(),
        include_dirs: lib.include_paths.clone(),
        link_libs: names.iter().map(|n| link_spec(n, &lib_dirs)).collect(),
        lib_dirs,
    }
}

/// The directory holding the p4est libraries: `lib/`, `lib64/`, or a multiarch
/// subdirectory of `lib/` (Debian's `lib/x86_64-linux-gnu`). Subdirectories are
/// visited in sorted order so the choice is deterministic.
fn find_lib_dir(prefix: &Path) -> Option<PathBuf> {
    let lib = prefix.join("lib");
    let mut candidates = vec![lib.clone(), prefix.join("lib64")];
    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(&lib)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort();
    candidates.extend(subdirs);
    candidates.into_iter().find(|dir| has_lib(dir, "p4est"))
}

/// Whether `dir` holds any flavour of `lib<name>`.
fn has_lib(dir: &Path, name: &str) -> bool {
    ["a", "so", "dylib"]
        .iter()
        .any(|ext| dir.join(format!("lib{name}.{ext}")).exists())
}

/// Prefer the static archive when the install ships one — that is how this
/// crate has always linked p4est, and it keeps the resulting binary free of a
/// runtime loader dependency. Fall back to the plain name (shared, or let the
/// linker's own search decide) when no archive is visible.
fn link_spec(name: &str, lib_dirs: &[PathBuf]) -> String {
    if lib_dirs
        .iter()
        .any(|dir| dir.join(format!("lib{name}.a")).exists())
    {
        format!("static={name}")
    } else {
        name.to_string()
    }
}
