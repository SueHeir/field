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
//!
//! # How the MPI install is found
//!
//! `csrc/shim.c` includes `<mpi.h>`, so this script needs MPI's include and
//! library directories too. It used to probe only `pkg-config ompi` and then
//! fall back to a hard-coded `/opt/homebrew/Cellar/open-mpi/5.0.9`. Neither
//! Mac mini has `pkg-config` at all and their Open MPI lives under
//! `~/compute/opt/openmpi`, so both probes missed and the shim failed at
//! `csrc/shim.c:7` with `'mpi.h' file not found`. The order is now:
//!
//! 1. **An explicit override: `$MPICC`, then `$MPI_HOME`, then `$OMPI_HOME`.**
//!    Each is read every way it can be read, best first: the wrapper's own
//!    answer (`mpicc --showme:incdirs` / `--showme:libdirs`), then
//!    `mpicc -show`, then the prefix itself (`<prefix>/include` +
//!    `<prefix>/lib`, or the grandparent of `$MPICC`). The prefix form is what
//!    covers a wrapper with no `--showme:` support at all — MPICH's has none.
//!
//!    `MPI_HOME` is the portable spelling of "prefix"; `OMPI_HOME` is the one
//!    Open MPI's own docs and several site modulefiles (Lmod/Spack `openmpi`)
//!    export, and is accepted for the same reason `MPI_HOME` is — a host that
//!    sets only that one would otherwise look to this script exactly like a
//!    host with no MPI.
//!
//!    If any of the three is set and **nothing** usable can be derived from
//!    them, the script panics instead of falling through, exactly as
//!    `P4EST_PREFIX` does. Falling through would compile the shim against a
//!    *different* MPI than the operator named; an `mpi.h` that disagrees with
//!    the `libmpi` the rest of the process links shows up as a corrupt run or a
//!    confusing runtime abort, not as a build failure, so a named-but-wrong
//!    override has to be fatal.
//! 2. **`mpicc` on `PATH`** — the same two questions, `--showme:` first and
//!    `-show` second. This is the no-configuration case and the one that holds
//!    on all three hosts the fleet builds on.
//! 3. **`pkg-config ompi`** — the old first probe, kept because it is right
//!    when it works, but demoted: a machine can have a perfectly good Open MPI
//!    and no `pkg-config` binary, which is exactly the Mac minis.
//! 4. **`/opt/homebrew/Cellar/open-mpi/5.0.9`** — the historical hard-coded
//!    path, kept last so a box that used to build still builds.
//!
//! A candidate is accepted only if `mpi.h` is actually visible in one of the
//! include directories it reports (or, when it reports none, in `/usr/include`,
//! where a system install puts it). That is the precise check the old code
//! lacked: `pkg-config`'s absence was reported as success-by-fallback onto a
//! Cellar path that does not exist off one developer's Mac. As with p4est, a
//! total miss panics with every location tried — naming `MPI_HOME`,
//! `OMPI_HOME` and `MPICC` as the way to fix it — and a hit is echoed as a
//! `cargo:warning`.
//!
//! MPI is probed **before** p4est on purpose. p4est is the dependency more
//! often missing, and probing MPI first means a host without it still prints a
//! verified MPI line before the p4est panic — so one failed build tells you
//! about both halves instead of one. (Both Mac minis now carry a source-built
//! p4est 2.8.7 under `~/compute/opt/p4est`, named through `P4EST_PREFIX` by
//! `~/compute/env.sh`; the ordering argument stands for any host that does
//! not.)
//!
//! # Finding Homebrew
//!
//! Both the p4est and MPI probes may want Homebrew, and `brew` is frequently
//! *installed but not on `PATH`*: that is true of both Mac minis, where
//! `/opt/homebrew/bin/brew` is executable but the non-login shell `mac-run`
//! uses has never run `brew shellenv`. Invoking plain `brew` there fails with
//! `No such file or directory`, which the old code reported as "no answer
//! (Homebrew absent, or the formula is not installed)" — a message that cannot
//! tell those two cases apart. The executable is therefore looked for by
//! absolute path: `$HOMEBREW_PREFIX/bin/brew`, `/opt/homebrew/bin/brew`,
//! `/usr/local/bin/brew`, and only then `brew` on `PATH`. The reason recorded
//! distinguishes "no Homebrew executable anywhere" from "found at <path> but
//! the query failed", and names the path used.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The header `csrc/shim.c` actually includes. Probing for *this file* rather
/// than for an `include/` directory is what makes a candidate like `/usr`
/// meaningful: `/usr/include` exists on every machine, p4est or no p4est.
const PROBE_HEADER: &str = "p8est_bits.h";

/// p4est libraries, in link order (`p4est` depends on `sc`).
const P4EST_LIBS: [&str; 2] = ["p4est", "sc"];

/// The MPI header `csrc/shim.c` includes. An MPI candidate is accepted only
/// when this file is reachable through the include directories it reported;
/// that is the check whose absence let the old Cellar fallback "succeed" on
/// machines where the path does not exist.
const MPI_PROBE_HEADER: &str = "mpi.h";

/// The historical hard-coded Open MPI location, now the last resort.
const HOMEBREW_CELLAR_MPI: &str = "/opt/homebrew/Cellar/open-mpi/5.0.9";

/// Environment variables that name an MPI **install prefix**, in probe order.
/// `MPI_HOME` is the portable spelling; `OMPI_HOME` is the one Open MPI's own
/// documentation and several site modulefiles (Lmod/Spack `openmpi`) export,
/// and a host that has only that one is otherwise indistinguishable from a
/// host with no MPI at all. Both are read the same two ways — see
/// `mpi_env_candidates`.
const MPI_PREFIX_ENV_VARS: [&str; 2] = ["MPI_HOME", "OMPI_HOME"];

/// Every environment variable the MPI override step reads, prefix variables
/// plus the wrapper variable, in probe order. Used for the `rerun-if-env-changed`
/// list and for the panic message that has to name what the operator can set.
const MPI_OVERRIDE_ENV_VARS: [&str; 3] = ["MPICC", "MPI_HOME", "OMPI_HOME"];

/// Homebrew's `brew`, looked for by absolute path because it is routinely
/// installed without being on `PATH` (both Mac minis). `$HOMEBREW_PREFIX/bin`
/// is prepended at runtime; see `brew_exe`.
const BREW_ABSOLUTE_PATHS: [&str; 2] = ["/opt/homebrew/bin/brew", "/usr/local/bin/brew"];

/// A resolved p4est install — everything the rest of the script needs.
struct P4est {
    /// Which probe produced this, for the `cargo:warning` breadcrumb.
    source: String,
    include_dirs: Vec<PathBuf>,
    lib_dirs: Vec<PathBuf>,
    /// `cargo:rustc-link-lib` specs in link order, e.g. `static=p4est`.
    link_libs: Vec<String>,
}

/// A resolved MPI install: just the directories the shim compile and the link
/// need, plus which probe produced them.
struct Mpi {
    /// Which probe produced this, for the `cargo:warning` breadcrumb.
    source: String,
    include_dirs: Vec<PathBuf>,
    lib_dirs: Vec<PathBuf>,
}

fn main() {
    // MPI first, so a host with MPI but no p4est still gets a verified MPI
    // line printed before the p4est panic. See the module docs.
    let mpi = discover_mpi();
    println!(
        "cargo:warning=field_p4est: MPI from {} (include: {}, lib: {})",
        mpi.source,
        display_dirs(&mpi.include_dirs),
        display_dirs(&mpi.lib_dirs)
    );

    let p4est = discover_p4est();
    println!(
        "cargo:warning=field_p4est: p4est from {} (libs: {})",
        p4est.source,
        p4est.link_libs.join(", ")
    );

    let mpi_includes = mpi.include_dirs;
    let mpi_libs = mpi.lib_dirs;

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
    for key in MPI_OVERRIDE_ENV_VARS {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-env-changed=HOMEBREW_PREFIX");
}

/// Render a directory list for the `cargo:warning` breadcrumb. An empty list is
/// legitimate (a system install needs no `-I`/`-L`) and says so, rather than
/// printing nothing and looking like a bug.
fn display_dirs(dirs: &[PathBuf]) -> String {
    if dirs.is_empty() {
        "<compiler defaults>".to_string()
    } else {
        dirs.iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(":")
    }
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
            let reason = first_line(&e.to_string());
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
    //
    //    The executable is resolved once, by absolute path, because `brew` is
    //    routinely installed without being on `PATH` — see the module docs.
    //    Resolving it once also means "no Homebrew anywhere" is reported once
    //    rather than twice, and the two queries report only their own failures.
    match brew_exe() {
        Ok(brew) => {
            for args in [&["--prefix", "p4est"][..], &["--prefix"][..]] {
                let label = format!("{} {}", brew.display(), args.join(" "));
                match brew_prefix(&brew, args) {
                    Ok(prefix) => match from_prefix(&format!("brew {}", args.join(" ")), &prefix) {
                        Ok(found) => return found,
                        Err(why) => tried.push(format!("{label} -> {}: {why}", prefix.display())),
                    },
                    Err(why) => tried.push(format!("{label}: {why}")),
                }
            }
        }
        Err(why) => tried.push(why),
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

/// Run the MPI probe order documented at the top of this file; panic with the
/// full ordered list of misses if nothing is found.
fn discover_mpi() -> Mpi {
    let mut tried: Vec<String> = Vec::new();

    // 1. An explicit override: `$MPICC`, `$MPI_HOME` or `$OMPI_HOME`.
    //    Set-but-unusable is fatal, never a fall-through onto some other MPI:
    //    see the module docs.
    let overrides = mpi_env_candidates();
    if !overrides.is_empty() {
        let mut why: Vec<String> = Vec::new();
        for candidate in &overrides {
            match resolve_mpi(candidate) {
                Ok(found) => return found,
                Err(reasons) => why.extend(reasons),
            }
        }
        panic!(
            "{} set, but no usable MPI install can be derived. Tried:\n  {}\n\n\
             Set MPI_HOME=<prefix> (or OMPI_HOME=<prefix>, holding \
             include/{MPI_PROBE_HEADER} and lib/), or MPICC=<prefix>/bin/mpicc, or unset \
             all of them — with none set this build script asks `mpicc` on PATH and then \
             pkg-config `ompi`.",
            set_override_names(),
            why.join("\n  ")
        );
    }
    tried.push(format!(
        "{}: unset (or empty)",
        MPI_OVERRIDE_ENV_VARS
            .iter()
            .map(|k| format!("${k}"))
            .collect::<Vec<_>>()
            .join(", ")
    ));

    // 2. `mpicc` on PATH, asked the same two ways. The authoritative source
    //    when it exists: the wrapper that will be used to *run* the code
    //    reports where its own headers and libraries are.
    match resolve_mpi(&MpiCandidate::Wrapper {
        label: "mpicc (PATH)".to_string(),
        exe: PathBuf::from("mpicc"),
    }) {
        Ok(found) => return found,
        Err(reasons) => tried.extend(reasons),
    }

    // 3. pkg-config `ompi` — the old first probe, demoted. Right when it
    //    works, but absent entirely on both Mac minis.
    match pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("ompi")
    {
        Ok(lib) => match accept_mpi(
            "pkg-config `ompi`",
            lib.include_paths.clone(),
            lib.link_paths.clone(),
        ) {
            Ok(found) => return found,
            Err(why) => tried.push(format!("pkg-config `ompi`: {why}")),
        },
        Err(e) => tried.push(format!("pkg-config `ompi`: {}", first_line(&e.to_string()))),
    }

    // 4. The historical hard-coded Homebrew Cellar path, last.
    let cellar = PathBuf::from(HOMEBREW_CELLAR_MPI);
    match from_mpi_prefix(&format!("Homebrew Cellar {HOMEBREW_CELLAR_MPI}"), &cellar) {
        Ok(found) => return found,
        Err(why) => tried.push(format!("{HOMEBREW_CELLAR_MPI}: {why}")),
    }

    panic!(
        "no MPI install found, but csrc/shim.c includes <{MPI_PROBE_HEADER}>. Tried, in order:\n  {}\n\n\
         Fix it with any one of:\n\
         \x20 - Debian/Ubuntu: `sudo apt-get install -y libopenmpi-dev openmpi-bin`\n\
         \x20 - macOS: `brew install open-mpi`\n\
         \x20 - an install in a private directory: put its `bin` on PATH so `mpicc` is\n\
         \x20   found, or set `MPI_HOME=<prefix>` or `OMPI_HOME=<prefix>` (holding\n\
         \x20   include/{MPI_PROBE_HEADER} and lib/), or `MPICC=<prefix>/bin/mpicc`\n\n\
         field_p4est and examples/p4est_crossrank_halo are outside the workspace's \
         default-members for exactly this reason, so a plain `cargo build` in a fresh \
         clone needs neither p4est nor MPI headers.",
        tried.join("\n  ")
    );
}

/// Where a candidate MPI came from, and therefore how to interrogate it.
enum MpiCandidate {
    /// An MPI compiler wrapper: ask it where its own MPI lives.
    Wrapper { label: String, exe: PathBuf },
    /// An install prefix: read `<prefix>/include` and `<prefix>/lib` directly.
    Prefix { label: String, prefix: PathBuf },
}

/// How a wrapper can be asked, best answer first. `--showme:` is unambiguous
/// where it exists (Open MPI); `-show` has to be parsed out of a compiler
/// command line but is understood by MPICH too.
type DirProbe = fn(&Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String>;
const WRAPPER_PROBES: [(&str, DirProbe); 2] = [
    ("--showme:incdirs/--showme:libdirs", showme_dirs),
    ("-show", show_dirs),
];

/// The candidates named by the environment, in probe order: `$MPICC` as a
/// wrapper then as a prefix, then each of `MPI_PREFIX_ENV_VARS` (`$MPI_HOME`,
/// then `$OMPI_HOME`) the same way. Empty when none of them is set — which is
/// what tells `discover_mpi` that falling through to `PATH` is allowed rather
/// than a silent substitution.
///
/// `$MPICC`'s grandparent is its prefix: `<prefix>/bin/mpicc` -> `<prefix>`.
fn mpi_env_candidates() -> Vec<MpiCandidate> {
    let mut out = Vec::new();
    if let Some(mpicc) = non_empty_env("MPICC") {
        out.push(MpiCandidate::Wrapper {
            label: format!("$MPICC={mpicc}"),
            exe: PathBuf::from(&mpicc),
        });
        if let Some(prefix) = PathBuf::from(&mpicc)
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
        {
            out.push(MpiCandidate::Prefix {
                label: format!("$MPICC={mpicc} -> prefix {}", prefix.display()),
                prefix,
            });
        }
    }
    for key in MPI_PREFIX_ENV_VARS {
        let Some(home) = non_empty_env(key) else {
            continue;
        };
        let exe = PathBuf::from(&home).join("bin").join("mpicc");
        out.push(MpiCandidate::Wrapper {
            label: format!("${key}/bin/mpicc ({})", exe.display()),
            exe,
        });
        out.push(MpiCandidate::Prefix {
            label: format!("${key}={home}"),
            prefix: PathBuf::from(home),
        });
    }
    out
}

/// Which override variables are actually set, for the panic message — so the
/// error names the variable the operator has to correct, not just a path.
fn set_override_names() -> String {
    let set: Vec<&str> = MPI_OVERRIDE_ENV_VARS
        .into_iter()
        .filter(|key| non_empty_env(key).is_some())
        .collect();
    match set.as_slice() {
        [one] => format!("${one} is"),
        many => format!(
            "{} are",
            many.iter()
                .map(|k| format!("${k}"))
                .collect::<Vec<_>>()
                .join(" and ")
        ),
    }
}

/// Try one candidate every way it can be read, in order. Returns the first
/// answer through which `mpi.h` is genuinely reachable, or one reason per
/// attempt so the caller can report what it would have taken to match.
fn resolve_mpi(candidate: &MpiCandidate) -> Result<Mpi, Vec<String>> {
    match candidate {
        MpiCandidate::Wrapper { label, exe } => {
            let mut why = Vec::new();
            for (how, probe) in WRAPPER_PROBES {
                let source = format!("{label} {how}");
                match probe(exe) {
                    Ok((includes, libs)) => match accept_mpi(&source, includes, libs) {
                        Ok(found) => return Ok(found),
                        Err(reason) => why.push(format!("{source}: {reason}")),
                    },
                    Err(reason) => why.push(format!("{source}: {reason}")),
                }
            }
            Err(why)
        }
        MpiCandidate::Prefix { label, prefix } => {
            from_mpi_prefix(label, prefix).map_err(|why| vec![format!("{label}: {why}")])
        }
    }
}

/// `mpicc --showme:incdirs` / `--showme:libdirs`. Open MPI prints one
/// whitespace-separated line each; a wrapper without `--showme:` exits
/// non-zero, which is reported rather than silently ignored.
///
/// Whitespace is the only separator Open MPI offers here, so a prefix
/// containing a space is not representable — the same limitation `mpicc -show`
/// has. Such a path must be given through `MPI_HOME` instead (probe 2).
fn showme_dirs(exe: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String> {
    let includes = capture(exe, &["--showme:incdirs"])?;
    let libs = capture(exe, &["--showme:libdirs"])?;
    Ok((split_dirs(&includes), split_dirs(&libs)))
}

/// `mpicc -show`: the full compiler command line. Pull `-I` and `-L` out of
/// it, joined or separated (`-I/p` and `-I /p` both occur).
fn show_dirs(exe: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String> {
    let line = capture(exe, &["-show"])?;
    let mut includes = Vec::new();
    let mut libs = Vec::new();
    let mut pending: Option<char> = None;
    for token in line.split_whitespace() {
        if let Some(flag) = pending.take() {
            let sink = if flag == 'I' {
                &mut includes
            } else {
                &mut libs
            };
            sink.push(PathBuf::from(token));
            continue;
        }
        for (flag, sink) in [('I', &mut includes), ('L', &mut libs)] {
            let prefix = format!("-{flag}");
            if token == prefix {
                pending = Some(flag);
            } else if let Some(rest) = token.strip_prefix(&prefix) {
                sink.push(PathBuf::from(rest));
            }
        }
    }
    if includes.is_empty() && libs.is_empty() {
        return Err(format!("no -I or -L in `{} -show` output", exe.display()));
    }
    Ok((includes, libs))
}

/// Build an `Mpi` from a prefix: `<prefix>/include` plus whichever of `lib`,
/// `lib64` exists. Rejected unless `include/mpi.h` is there, so a bare
/// `MPI_HOME` pointing somewhere wrong fails loudly instead of producing an
/// include path the shim compile then chokes on.
fn from_mpi_prefix(source: &str, prefix: &Path) -> Result<Mpi, String> {
    let include = prefix.join("include");
    if !include.join(MPI_PROBE_HEADER).exists() {
        return Err(format!("no {}", include.join(MPI_PROBE_HEADER).display()));
    }
    let lib_dirs = ["lib", "lib64"]
        .iter()
        .map(|d| prefix.join(d))
        .filter(|d| d.is_dir())
        .collect();
    Ok(Mpi {
        source: source.to_string(),
        include_dirs: vec![include],
        lib_dirs,
    })
}

/// Accept a probe's answer only if `mpi.h` is genuinely reachable through it.
///
/// An empty include list is legitimate — a system install (`/usr/include/mpi.h`
/// on Debian) needs no `-I` at all — so that case is checked against
/// `/usr/include` rather than rejected. Everything else must name a directory
/// that actually holds the header; otherwise the probe "succeeded" while
/// leaving the shim compile to fail at `csrc/shim.c:7`, which is the bug this
/// ordering exists to fix.
fn accept_mpi(
    source: &str,
    include_dirs: Vec<PathBuf>,
    lib_dirs: Vec<PathBuf>,
) -> Result<Mpi, String> {
    if include_dirs.is_empty() {
        let system = Path::new("/usr/include").join(MPI_PROBE_HEADER);
        if !system.exists() {
            return Err(format!(
                "reported no include directory and there is no {}",
                system.display()
            ));
        }
    } else if !include_dirs
        .iter()
        .any(|dir| dir.join(MPI_PROBE_HEADER).exists())
    {
        return Err(format!(
            "no {MPI_PROBE_HEADER} under any of {}",
            display_dirs(&include_dirs)
        ));
    }
    Ok(Mpi {
        source: source.to_string(),
        include_dirs,
        lib_dirs,
    })
}

/// Run a command and return its trimmed stdout, or a reason it was no use.
/// A missing executable, a non-zero exit and empty output are three different
/// outcomes and are reported as three different strings.
fn capture(exe: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(exe)
        .args(args)
        .output()
        .map_err(|e| format!("cannot run {}: {e}", exe.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "`{} {}` exited {} ({})",
            exe.display(),
            args.join(" "),
            out.status
                .code()
                .map_or("by signal".to_string(), |c| c.to_string()),
            first_line(&stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        return Err(format!(
            "`{} {}` printed nothing",
            exe.display(),
            args.join(" ")
        ));
    }
    Ok(text)
}

/// Split a whitespace-separated directory list, as `--showme:incdirs` prints.
fn split_dirs(text: &str) -> Vec<PathBuf> {
    text.split_whitespace().map(PathBuf::from).collect()
}

/// The first non-blank line of a multi-line error. `pkg_config`'s own `Display`
/// runs to a dozen lines (the full command line plus pkg-config's stdout);
/// keeping one line each is what makes the ordered list of misses readable.
fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("not found")
        .to_string()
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

/// Locate the `brew` executable by absolute path.
///
/// `PATH` is checked only last, because the failure this exists to fix is a
/// Homebrew that *is* installed and *is not* on `PATH`: on both Mac minis
/// `/opt/homebrew/bin/brew` is executable, but the non-interactive shell
/// `mac-run` uses has never run `brew shellenv`, so plain `brew` is simply not
/// found. The `Err` distinguishes that from a machine with no Homebrew at all
/// by naming every path examined and why each was rejected.
fn brew_exe() -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(prefix) = non_empty_env("HOMEBREW_PREFIX") {
        candidates.push(PathBuf::from(prefix).join("bin").join("brew"));
    }
    candidates.extend(BREW_ABSOLUTE_PATHS.iter().map(PathBuf::from));

    let mut rejected: Vec<String> = Vec::new();
    for candidate in &candidates {
        match executable_file(candidate) {
            Ok(()) => return Ok(candidate.clone()),
            Err(why) => rejected.push(format!("{}: {why}", candidate.display())),
        }
    }

    // Last resort: a Homebrew at a prefix nobody named, reachable only through
    // PATH. `brew --prefix` with no further argument is harmless and tells us
    // whether the name resolves at all.
    match Command::new("brew").arg("--prefix").output() {
        Ok(_) => return Ok(PathBuf::from("brew")),
        Err(e) => rejected.push(format!("brew (PATH): {e}")),
    }

    Err(format!(
        "no Homebrew executable found, so neither `brew --prefix p4est` nor \
         `brew --prefix` could be run. Examined: {}. If Homebrew is installed \
         somewhere else, set HOMEBREW_PREFIX, or run `eval \"$(<prefix>/bin/brew \
         shellenv)\"` so brew is on PATH",
        rejected.join("; ")
    ))
}

/// Whether `path` is a file this process could execute. The exec bit matters:
/// the diagnostic has to separate "the file is not there" from "the file is
/// there but unusable", because those need different fixes.
fn executable_file(path: &Path) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("not a regular file".to_string());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err("not executable".to_string());
        }
    }
    Ok(())
}

/// Ask a located Homebrew for a prefix. `Err` carries why the query was no
/// use — most often that the formula is not installed — which is a different
/// finding from Homebrew being absent and is reported as such.
fn brew_prefix(brew: &Path, args: &[&str]) -> Result<PathBuf, String> {
    let path = capture(brew, args)?;
    Ok(PathBuf::from(path))
}

/// An environment variable that is set to something other than whitespace.
/// An empty `FOO=` is treated as unset throughout this script: a variable
/// cleared to the empty string means "no opinion", not "use the empty path".
fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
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
