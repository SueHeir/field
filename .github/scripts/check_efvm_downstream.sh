#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  # Backward-compatible EFVM mode (defaults to --features mpi_backend):
  check_efvm_downstream.sh <field_path> <efvm_path> <grass_path>
  check_efvm_downstream.sh --field <path> --efvm <path> --grass <path>

  # General public downstream consumer mode (e.g., DEM-CFD, SPH-CFD):
  check_efvm_downstream.sh --field <path> --grass <path> --consumer <path> \
      [--dep <path> ...] [--workspace | -p <pkg> ...] [--features <list> ...]

Options:
  --field <path>             Path to FIELD checkout (env: FIELD_DIR)
  --grass <path>             Path to GRASS checkout (env: GRASS_DIR)
  --efvm <path>              Path to EFVM checkout; legacy mode, defaults to
                             --features mpi_backend (env: EFVM_DIR)
  --consumer <path>          Path to downstream consumer checkout, e.g.
                             DEM-CFD or SPH-CFD (env: CONSUMER_DIR)
  --consumer-name <label>    Optional display label for the consumer
  --dep, --sibling <path>    Additional sibling dependency checkout to stage,
                             unify, and verify (repeatable)
  --scratch-root <path>      Base directory for isolated staging scratch dir
                             (default: ${TMPDIR:-/tmp}; env: STAGE_ROOT_BASE)
  --features <list>          Cargo features for cargo metadata and cargo build
                             (repeatable)
  --all-features             Pass --all-features to cargo metadata and build
  --no-default-features      Pass --no-default-features to cargo metadata/build
  --no-features              Disable default --features mpi_backend in EFVM mode
  --workspace                Pass --workspace to cargo build
  -p, --package <spec>       Pass --package <spec> to cargo build (repeatable)
  --cargo-arg <arg>          Extra argument for cargo build (repeatable)
  -h, --help                 Show this help message

Stages isolated scratch copies of FIELD, GRASS, the consumer, and any
explicitly supplied sibling dependencies (excluding .git and target), rejects
unsafe symlink layouts or scratch roots nested inside input trees before any
edits, unifies dependencies to the staged copies, asserts resolved crates point
to the staged candidates, and builds the consumer. Source checkouts are never
modified.
EOF
}

FIELD_INPUT="${FIELD_DIR:-}"
EFVM_INPUT="${EFVM_DIR:-}"
GRASS_INPUT="${GRASS_DIR:-}"
CONSUMER_INPUT="${CONSUMER_DIR:-}"
CONSUMER_LABEL=""
SCRATCH_ROOT_INPUT="${STAGE_ROOT_BASE:-}"

EXPLICIT_EFVM=0
EXPLICIT_CONSUMER=0
CUSTOM_FEATURES=0
CUSTOM_TARGET_SCOPE=0

DEP_INPUTS=()
METADATA_CARGO_ARGS=()
BUILD_CARGO_ARGS=()
POSITIONAL=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --field)
            [[ $# -ge 2 ]] || { echo "error: --field requires a path" >&2; usage >&2; exit 2; }
            FIELD_INPUT="$2"
            shift 2
            ;;
        --field=*)
            FIELD_INPUT="${1#*=}"
            shift
            ;;
        --efvm)
            [[ $# -ge 2 ]] || { echo "error: --efvm requires a path" >&2; usage >&2; exit 2; }
            EFVM_INPUT="$2"
            EXPLICIT_EFVM=1
            shift 2
            ;;
        --efvm=*)
            EFVM_INPUT="${1#*=}"
            EXPLICIT_EFVM=1
            shift
            ;;
        --consumer)
            [[ $# -ge 2 ]] || { echo "error: --consumer requires a path" >&2; usage >&2; exit 2; }
            CONSUMER_INPUT="$2"
            EXPLICIT_CONSUMER=1
            shift 2
            ;;
        --consumer=*)
            CONSUMER_INPUT="${1#*=}"
            EXPLICIT_CONSUMER=1
            shift
            ;;
        --consumer-name)
            [[ $# -ge 2 ]] || { echo "error: --consumer-name requires a label" >&2; usage >&2; exit 2; }
            CONSUMER_LABEL="$2"
            shift 2
            ;;
        --consumer-name=*)
            CONSUMER_LABEL="${1#*=}"
            shift
            ;;
        --grass)
            [[ $# -ge 2 ]] || { echo "error: --grass requires a path" >&2; usage >&2; exit 2; }
            GRASS_INPUT="$2"
            shift 2
            ;;
        --grass=*)
            GRASS_INPUT="${1#*=}"
            shift
            ;;
        --dep|--sibling)
            [[ $# -ge 2 ]] || { echo "error: $1 requires a path" >&2; usage >&2; exit 2; }
            DEP_INPUTS+=("$2")
            shift 2
            ;;
        --dep=*|--sibling=*)
            DEP_INPUTS+=("${1#*=}")
            shift
            ;;
        --scratch-root)
            [[ $# -ge 2 ]] || { echo "error: --scratch-root requires a path" >&2; usage >&2; exit 2; }
            SCRATCH_ROOT_INPUT="$2"
            shift 2
            ;;
        --scratch-root=*)
            SCRATCH_ROOT_INPUT="${1#*=}"
            shift
            ;;
        --features)
            [[ $# -ge 2 ]] || { echo "error: --features requires a value" >&2; usage >&2; exit 2; }
            METADATA_CARGO_ARGS+=(--features "$2")
            BUILD_CARGO_ARGS+=(--features "$2")
            CUSTOM_FEATURES=1
            shift 2
            ;;
        --features=*)
            METADATA_CARGO_ARGS+=(--features "${1#*=}")
            BUILD_CARGO_ARGS+=(--features "${1#*=}")
            CUSTOM_FEATURES=1
            shift
            ;;
        --all-features)
            METADATA_CARGO_ARGS+=(--all-features)
            BUILD_CARGO_ARGS+=(--all-features)
            CUSTOM_FEATURES=1
            shift
            ;;
        --no-default-features)
            METADATA_CARGO_ARGS+=(--no-default-features)
            BUILD_CARGO_ARGS+=(--no-default-features)
            CUSTOM_FEATURES=1
            shift
            ;;
        --no-features)
            CUSTOM_FEATURES=1
            shift
            ;;
        --workspace)
            BUILD_CARGO_ARGS+=(--workspace)
            CUSTOM_TARGET_SCOPE=1
            shift
            ;;
        -p|--package)
            [[ $# -ge 2 ]] || { echo "error: $1 requires a package spec" >&2; usage >&2; exit 2; }
            BUILD_CARGO_ARGS+=(--package "$2")
            CUSTOM_TARGET_SCOPE=1
            shift 2
            ;;
        --package=*)
            BUILD_CARGO_ARGS+=(--package "${1#*=}")
            CUSTOM_TARGET_SCOPE=1
            shift
            ;;
        --cargo-arg)
            [[ $# -ge 2 ]] || { echo "error: --cargo-arg requires an argument" >&2; usage >&2; exit 2; }
            BUILD_CARGO_ARGS+=("$2")
            shift 2
            ;;
        --cargo-arg=*)
            BUILD_CARGO_ARGS+=("${1#*=}")
            shift
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                POSITIONAL+=("$1")
                shift
            done
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ ${#POSITIONAL[@]} -gt 3 ]]; then
    echo "error: expected at most 3 positional arguments (<field_path> <efvm_path> <grass_path>)" >&2
    usage >&2
    exit 2
fi

if [[ ${#POSITIONAL[@]} -ge 1 ]]; then
    FIELD_INPUT="${POSITIONAL[0]}"
fi
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then
    EFVM_INPUT="${POSITIONAL[1]}"
    EXPLICIT_EFVM=1
fi
if [[ ${#POSITIONAL[@]} -ge 3 ]]; then
    GRASS_INPUT="${POSITIONAL[2]}"
fi

if [[ "${EXPLICIT_EFVM}" -eq 1 && "${EXPLICIT_CONSUMER}" -eq 1 ]]; then
    echo "error: --efvm (or positional <efvm_path>) and --consumer are mutually exclusive." >&2
    usage >&2
    exit 2
fi

DEFAULT_EFVM_MODE=0
if [[ "${EXPLICIT_CONSUMER}" -eq 1 ]]; then
    DEFAULT_EFVM_MODE=0
elif [[ "${EXPLICIT_EFVM}" -eq 1 ]]; then
    CONSUMER_INPUT="${EFVM_INPUT}"
    DEFAULT_EFVM_MODE=1
elif [[ -n "${CONSUMER_INPUT}" && -z "${EFVM_INPUT}" ]]; then
    DEFAULT_EFVM_MODE=0
elif [[ -n "${EFVM_INPUT}" && -z "${CONSUMER_INPUT}" ]]; then
    CONSUMER_INPUT="${EFVM_INPUT}"
    DEFAULT_EFVM_MODE=1
elif [[ -n "${EFVM_INPUT}" && -n "${CONSUMER_INPUT}" ]]; then
    echo "error: both EFVM_DIR and CONSUMER_DIR are set; pass --consumer or --efvm explicitly." >&2
    usage >&2
    exit 2
fi

if [[ -z "${FIELD_INPUT}" || -z "${CONSUMER_INPUT}" || -z "${GRASS_INPUT}" ]]; then
    echo "error: FIELD, GRASS, and consumer (--consumer or --efvm) paths are all required." >&2
    usage >&2
    exit 2
fi

if [[ "${DEFAULT_EFVM_MODE}" -eq 1 && "${CUSTOM_FEATURES}" -eq 0 ]]; then
    METADATA_CARGO_ARGS+=(--features mpi_backend)
    BUILD_CARGO_ARGS+=(--features mpi_backend)
fi
if [[ "${DEFAULT_EFVM_MODE}" -eq 1 && "${CUSTOM_TARGET_SCOPE}" -eq 0 ]]; then
    BUILD_CARGO_ARGS+=(--workspace)
fi

for tool in cargo python3; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "error: required tool not found in PATH: ${tool}" >&2
        exit 1
    fi
done

resolve_repo_dir() {
    local label="$1"
    local path="$2"
    if [[ ! -d "${path}" ]]; then
        echo "error: ${label} directory does not exist: ${path}" >&2
        exit 2
    fi
    if [[ -L "${path}/Cargo.toml" ]]; then
        echo "error: unsafe layout in ${label}: Cargo.toml must not be a symlink: ${path}/Cargo.toml" >&2
        exit 2
    fi
    if [[ ! -f "${path}/Cargo.toml" ]]; then
        echo "error: ${label} directory does not contain Cargo.toml: ${path}" >&2
        exit 2
    fi
    (cd "${path}" && pwd -P)
}

FIELD_SRC="$(resolve_repo_dir "FIELD" "${FIELD_INPUT}")"
GRASS_SRC="$(resolve_repo_dir "GRASS" "${GRASS_INPUT}")"
CONSUMER_SRC="$(resolve_repo_dir "consumer" "${CONSUMER_INPUT}")"

if [[ -z "${CONSUMER_LABEL}" ]]; then
    if [[ "${DEFAULT_EFVM_MODE}" -eq 1 ]]; then
        CONSUMER_LABEL="EFVM"
    else
        CONSUMER_LABEL="$(basename "${CONSUMER_SRC}")"
    fi
fi

DEP_LABELS=()
DEP_SRCS=()
if [[ ${#DEP_INPUTS[@]} -gt 0 ]]; then
    for dep_input in "${DEP_INPUTS[@]}"; do
        dep_src="$(resolve_repo_dir "dependency" "${dep_input}")"
        DEP_LABELS+=("$(basename "${dep_src}")")
        DEP_SRCS+=("${dep_src}")
    done
fi

SCRATCH_BASE="${SCRATCH_ROOT_INPUT:-${TMPDIR:-/tmp}}"

PRECHECK_ARGS=(
    --scratch-base "${SCRATCH_BASE}"
    --repo "FIELD" "${FIELD_INPUT}" "${FIELD_SRC}"
    --repo "${CONSUMER_LABEL}" "${CONSUMER_INPUT}" "${CONSUMER_SRC}"
    --repo "GRASS" "${GRASS_INPUT}" "${GRASS_SRC}"
)
if [[ ${#DEP_SRCS[@]} -gt 0 ]]; then
    for i in "${!DEP_SRCS[@]}"; do
        PRECHECK_ARGS+=(--repo "${DEP_LABELS[$i]}" "${DEP_INPUTS[$i]}" "${DEP_SRCS[$i]}")
    done
fi

echo "==> Validating scratch root and input repository layouts"
python3 - "${PRECHECK_ARGS[@]}" <<'PY'
import os
import sys
from pathlib import Path

args = sys.argv[1:]
scratch_base_raw = None
repos = []  # (label, raw_path, resolved_path)

i = 0
while i < len(args):
    if args[i] == "--scratch-base":
        scratch_base_raw = args[i + 1]
        i += 2
    elif args[i] == "--repo":
        repos.append((args[i + 1], args[i + 2], args[i + 3]))
        i += 4
    else:
        sys.exit(f"error: internal precheck argument error: {args[i]}")

if not scratch_base_raw:
    sys.exit("error: scratch root base path is empty")


def is_within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath([str(path), str(root)]) == str(root)
    except ValueError:
        return False


def dir_contains_cargo_or_dot_cargo(dir_path: Path) -> bool:
    visited = set()
    stack = [dir_path]
    while stack:
        current = stack.pop()
        try:
            st = os.stat(current)
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key in visited:
            continue
        visited.add(key)
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            if entry.name in (".git", "target"):
                continue
            if entry.name in (".cargo", "Cargo.toml", "Cargo.lock"):
                return True
            try:
                if entry.is_dir(follow_symlinks=True):
                    stack.append(Path(entry.path))
            except OSError:
                continue
    return False


scratch_resolved = Path(scratch_base_raw).resolve(strict=False)
scratch_logical = Path(os.path.abspath(scratch_base_raw))

seen_repos = {}
errors = []

for label, raw_path, resolved_str in repos:
    repo_resolved = Path(resolved_str).resolve()
    repo_logical = Path(os.path.abspath(raw_path))

    if repo_resolved in seen_repos:
        errors.append(
            f"duplicate input directory for '{label}' and '{seen_repos[repo_resolved]}': {repo_resolved}"
        )
    else:
        seen_repos[repo_resolved] = label

    if is_within(scratch_resolved, repo_resolved) or is_within(scratch_logical, repo_logical):
        errors.append(
            f"scratch root '{scratch_base_raw}' (resolved: '{scratch_resolved}') "
            f"must not be equal to or nested inside input tree '{label}' ('{repo_resolved}')"
        )

if not scratch_resolved.exists():
    errors.append(f"scratch root base directory does not exist: {scratch_base_raw}")
elif not scratch_resolved.is_dir():
    errors.append(f"scratch root base path is not a directory: {scratch_base_raw}")
elif not os.access(scratch_resolved, os.W_OK | os.X_OK):
    errors.append(f"scratch root base directory is not writable: {scratch_base_raw}")

for label, _raw_path, resolved_str in repos:
    repo_root = Path(resolved_str).resolve()
    for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(repo_root)
        in_cargo_dir = ".cargo" in rel_dir.parts

        next_dirnames = []
        for dname in sorted(dirnames):
            if dname in (".git", "target"):
                continue
            dpath = current_dir / dname
            is_link = os.path.islink(dpath)

            if dname == ".cargo" and is_link:
                errors.append(f"unsafe layout in {label}: symlinked .cargo directory: {dpath}")
                continue
            if dname in ("Cargo.toml", "Cargo.lock") and is_link:
                errors.append(f"unsafe layout in {label}: symlinked {dname}: {dpath}")
                continue
            if in_cargo_dir and is_link:
                errors.append(f"unsafe layout in {label}: symlink inside .cargo directory: {dpath}")
                continue

            if is_link:
                target_raw = os.readlink(dpath)
                if os.path.isabs(target_raw):
                    errors.append(
                        f"unsafe layout in {label}: absolute symlink directory: {dpath} -> {target_raw}"
                    )
                    continue
                target_resolved = (current_dir / target_raw).resolve(strict=False)
                if not is_within(target_resolved, repo_root):
                    errors.append(
                        f"unsafe layout in {label}: symlinked directory escapes repository root: "
                        f"{dpath} -> {target_raw}"
                    )
                    continue
                if dir_contains_cargo_or_dot_cargo(target_resolved):
                    errors.append(
                        f"unsafe layout in {label}: symlinked directory contains Cargo files or .cargo: "
                        f"{dpath} -> {target_raw}"
                    )
                    continue
                # Do not descend into symlinked directories.
                continue

            next_dirnames.append(dname)

        dirnames[:] = next_dirnames

        for fname in sorted(filenames):
            fpath = current_dir / fname
            is_link = os.path.islink(fpath)

            if fname == ".cargo":
                errors.append(f"unsafe layout in {label}: .cargo is not a directory: {fpath}")
                continue
            if in_cargo_dir and is_link:
                errors.append(f"unsafe layout in {label}: symlink inside .cargo directory: {fpath}")
                continue
            if fname in ("Cargo.toml", "Cargo.lock") and is_link:
                errors.append(f"unsafe layout in {label}: symlinked {fname}: {fpath}")
                continue
            if is_link:
                target_raw = os.readlink(fpath)
                if os.path.isabs(target_raw):
                    errors.append(
                        f"unsafe layout in {label}: absolute symlink: {fpath} -> {target_raw}"
                    )
                    continue
                target_resolved = (current_dir / target_raw).resolve(strict=False)
                if not is_within(target_resolved, repo_root):
                    errors.append(
                        f"unsafe layout in {label}: symlink escapes repository root: "
                        f"{fpath} -> {target_raw}"
                    )

if errors:
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    sys.exit(2)
PY

SCRATCH_BASE_RESOLVED="$(cd "${SCRATCH_BASE}" && pwd -P)"

STAGE_ROOT=""
cleanup() {
    local status=$?
    if [[ -n "${STAGE_ROOT}" && -d "${STAGE_ROOT}" ]]; then
        rm -rf "${STAGE_ROOT}"
    fi
    exit "${status}"
}
trap cleanup EXIT

STAGE_ROOT="$(mktemp -d "${SCRATCH_BASE_RESOLVED}/check_efvm_downstream.XXXXXX")"
STAGE_ROOT="$(cd "${STAGE_ROOT}" && pwd -P)"

STAGE_FIELD="${STAGE_ROOT}/field"
STAGE_CONSUMER="${STAGE_ROOT}/consumer"
STAGE_GRASS="${STAGE_ROOT}/grass"
mkdir -p "${STAGE_FIELD}" "${STAGE_CONSUMER}" "${STAGE_GRASS}"

STAGE_DEPS=()
if [[ ${#DEP_SRCS[@]} -gt 0 ]]; then
    mkdir -p "${STAGE_ROOT}/deps"
    for i in "${!DEP_SRCS[@]}"; do
        safe_label="$(printf '%s' "${DEP_LABELS[$i]}" | tr -c 'A-Za-z0-9._-' '_')"
        stage_dep="${STAGE_ROOT}/deps/${i}_${safe_label}"
        mkdir -p "${stage_dep}"
        STAGE_DEPS+=("${stage_dep}")
    done
fi

stage_copy() {
    local src="$1"
    local dst="$2"
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --exclude='.git' --exclude='target' "${src}/" "${dst}/"
    else
        tar -C "${src}" --exclude='.git' --exclude='target' -cf - . | tar -C "${dst}" -xf -
    fi
}

echo "==> Staging isolated scratch copies in ${STAGE_ROOT}"
stage_copy "${FIELD_SRC}" "${STAGE_FIELD}"
stage_copy "${CONSUMER_SRC}" "${STAGE_CONSUMER}"
stage_copy "${GRASS_SRC}" "${STAGE_GRASS}"
if [[ ${#DEP_SRCS[@]} -gt 0 ]]; then
    for i in "${!DEP_SRCS[@]}"; do
        stage_copy "${DEP_SRCS[$i]}" "${STAGE_DEPS[$i]}"
    done
fi

UNIFY_ARGS=(
    --stage-root "${STAGE_ROOT}"
    --consumer "${CONSUMER_LABEL}" "${CONSUMER_SRC}" "${STAGE_CONSUMER}"
    --dep "FIELD" "${FIELD_SRC}" "${STAGE_FIELD}"
    --dep "GRASS" "${GRASS_SRC}" "${STAGE_GRASS}"
)
if [[ ${#DEP_SRCS[@]} -gt 0 ]]; then
    for i in "${!DEP_SRCS[@]}"; do
        UNIFY_ARGS+=(--dep "${DEP_LABELS[$i]}" "${DEP_SRCS[$i]}" "${STAGE_DEPS[$i]}")
    done
fi

echo "==> Verifying staged trees and unifying dependencies to staged candidates"
python3 - "${UNIFY_ARGS[@]}" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

args = sys.argv[1:]
stage_root = None
consumer_info = None  # (label, orig_path, staged_path)
dep_infos = []        # list of (label, orig_path, staged_path)

i = 0
while i < len(args):
    if args[i] == "--stage-root":
        stage_root = Path(args[i + 1]).resolve()
        i += 2
    elif args[i] == "--consumer":
        consumer_info = (args[i + 1], Path(args[i + 2]).resolve(), Path(args[i + 3]).resolve())
        i += 4
    elif args[i] == "--dep":
        dep_infos.append((args[i + 1], Path(args[i + 2]).resolve(), Path(args[i + 3]).resolve()))
        i += 4
    else:
        sys.exit(f"error: internal unify argument error: {args[i]}")

if stage_root is None or consumer_info is None:
    sys.exit("error: internal unify arguments incomplete")

all_repos = [consumer_info] + dep_infos
original_roots = [(label, orig) for label, orig, _staged in all_repos]


def is_within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath([str(path), str(root)]) == str(root)
    except ValueError:
        return False


# Defense-in-depth: confirm STAGE_ROOT is disjoint from all original trees.
for label, orig in original_roots:
    if is_within(stage_root, orig):
        sys.exit(
            f"error: staged scratch root '{stage_root}' is nested inside original tree '{label}' ('{orig}')"
        )
    if is_within(orig, stage_root):
        sys.exit(
            f"error: original tree '{label}' ('{orig}') is nested inside scratch root '{stage_root}'"
        )


def assert_no_symlink_components(path: Path, boundary: Path):
    cur = path
    while True:
        if cur.is_symlink():
            sys.exit(f"error: refusing to touch symlinked path in staging: {cur}")
        if cur == boundary:
            break
        parent = cur.parent
        if parent == cur:
            sys.exit(f"error: staged path '{path}' is outside staging boundary '{boundary}'")
        cur = parent


def assert_safe_staged_target(path: Path, repo_stage_root: Path):
    assert_no_symlink_components(path, stage_root)
    resolved = path.resolve(strict=False)
    if not is_within(resolved, repo_stage_root):
        sys.exit(f"error: refusing to write outside staged repo '{repo_stage_root}': {path} -> {resolved}")
    for label, orig in original_roots:
        if is_within(resolved, orig):
            sys.exit(
                f"error: refusing to write into original tree '{label}' ('{orig}'): {path} -> {resolved}"
            )


def safe_unlink(path: Path, repo_stage_root: Path):
    if not path.exists() and not path.is_symlink():
        return
    assert_safe_staged_target(path, repo_stage_root)
    path.unlink()


def safe_mkdir(path: Path, repo_stage_root: Path):
    if path.is_symlink():
        sys.exit(f"error: refusing to use symlinked directory in staging: {path}")
    if path.exists():
        if not path.is_dir():
            sys.exit(f"error: expected directory in staging, found non-directory: {path}")
        assert_safe_staged_target(path, repo_stage_root)
        return
    assert_no_symlink_components(path.parent, stage_root)
    path.mkdir(parents=True, exist_ok=True)
    assert_safe_staged_target(path, repo_stage_root)


def safe_write_text(path: Path, content: str, repo_stage_root: Path):
    assert_safe_staged_target(path, repo_stage_root)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o644)
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with fh:
        fh.write(content)


def verify_staged_repo_tree(label: str, repo_stage_root: Path):
    assert_no_symlink_components(repo_stage_root, stage_root)
    for dirpath, dirnames, filenames in os.walk(repo_stage_root, topdown=True, followlinks=False):
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(repo_stage_root)
        in_cargo_dir = ".cargo" in rel_dir.parts

        next_dirs = []
        for dname in sorted(dirnames):
            if dname in (".git", "target"):
                continue
            dpath = current_dir / dname
            if os.path.islink(dpath):
                target_raw = os.readlink(dpath)
                target_resolved = (current_dir / target_raw).resolve(strict=False)
                if dname == ".cargo" or in_cargo_dir or os.path.isabs(target_raw) or not is_within(target_resolved, repo_stage_root):
                    sys.exit(
                        f"error: unsafe symlinked directory in staged {label}: {dpath} -> {target_raw}"
                    )
                for orig_label, orig in original_roots:
                    if is_within(target_resolved, orig):
                        sys.exit(
                            f"error: staged {label} symlink points into original tree '{orig_label}': "
                            f"{dpath} -> {target_resolved}"
                        )
                continue
            next_dirs.append(dname)
        dirnames[:] = next_dirs

        for fname in sorted(filenames):
            fpath = current_dir / fname
            if fname == ".cargo":
                sys.exit(f"error: unsafe layout in staged {label}: .cargo is not a directory: {fpath}")
            if os.path.islink(fpath):
                target_raw = os.readlink(fpath)
                target_resolved = (current_dir / target_raw).resolve(strict=False)
                if (
                    in_cargo_dir
                    or fname in ("Cargo.toml", "Cargo.lock")
                    or os.path.isabs(target_raw)
                    or not is_within(target_resolved, repo_stage_root)
                ):
                    sys.exit(
                        f"error: unsafe symlink in staged {label}: {fpath} -> {target_raw}"
                    )
                for orig_label, orig in original_roots:
                    if is_within(target_resolved, orig):
                        sys.exit(
                            f"error: staged {label} symlink points into original tree '{orig_label}': "
                            f"{fpath} -> {target_resolved}"
                        )


# Verify every staged repo before removing or editing any file.
for label, _orig, staged in all_repos:
    verify_staged_repo_tree(label, staged)

# Remove host-local .cargo/config* from all staged repos safely.
for _label, _orig, staged in all_repos:
    cargo_dir = staged / ".cargo"
    if cargo_dir.is_symlink():
        sys.exit(f"error: refusing to touch symlinked .cargo directory: {cargo_dir}")
    if cargo_dir.is_dir():
        safe_unlink(cargo_dir / "config.toml", staged)
        safe_unlink(cargo_dir / "config", staged)


def iter_cargo_tomls(root: Path):
    skip = {".git", "target", ".cargo"}
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip and not os.path.islink(Path(dirpath) / d)
        )
        if "Cargo.toml" in filenames:
            p = Path(dirpath) / "Cargo.toml"
            if not p.is_symlink():
                yield p


def read_package_name(cargo_toml: Path):
    text = cargo_toml.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        pkg = data.get("package")
        if isinstance(pkg, dict) and isinstance(pkg.get("name"), str):
            return pkg["name"]
        return None
    in_package = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_package = (line == "[package]")
            continue
        if in_package:
            m = re.match(r'^name\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    return None


def read_repository_url(cargo_toml: Path):
    text = cargo_toml.read_text(encoding="utf-8")
    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            return None
        for section in (data.get("workspace", {}).get("package"), data.get("package")):
            if isinstance(section, dict) and isinstance(section.get("repository"), str):
                return section["repository"]
        return None
    m = re.search(r'^\s*repository\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    return m.group(1) if m else None


def discover_crates(repo_root: Path):
    crates = {}
    skip = {".git", "target", ".cargo", "examples", "tests", "benches"}
    for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip and not os.path.islink(Path(dirpath) / d)
        )
        if "Cargo.toml" in filenames:
            toml = Path(dirpath) / "Cargo.toml"
            if toml.is_symlink():
                continue
            name = read_package_name(toml)
            if name:
                crates[name] = toml.parent.resolve()
    return crates


consumer_label, _consumer_orig, stage_consumer = consumer_info
consumer_crates = discover_crates(stage_consumer)

dep_crates_by_idx = []  # list of dicts: crate_name -> Path
crate_to_dep_idx = {}   # crate_name -> dep_idx
all_staged = {}         # crate_name -> Path
repo_tails_to_dep_idx = {}

for idx, (label, orig, staged) in enumerate(dep_infos):
    crates = discover_crates(staged)
    if not crates:
        sys.exit(f"error: no crates discovered in staged {label} checkout: {staged}")
    for cname, cpath in crates.items():
        if cname in crate_to_dep_idx:
            prev_label = dep_infos[crate_to_dep_idx[cname]][0]
            sys.exit(
                f"error: duplicate crate '{cname}' found in both '{prev_label}' and '{label}'"
            )
        if cname in consumer_crates:
            sys.exit(
                f"error: crate '{cname}' from dependency '{label}' conflicts with consumer '{consumer_label}'"
            )
        crate_to_dep_idx[cname] = idx
        all_staged[cname] = cpath
    dep_crates_by_idx.append(crates)

    tails = {orig.name.lower(), label.lower()}
    root_toml = staged / "Cargo.toml"
    if root_toml.is_file():
        repo_url = read_repository_url(root_toml)
        if repo_url:
            tail = repo_url.rstrip("/").rsplit("/", 1)[-1].lower()
            if tail.endswith(".git"):
                tail = tail[:-4]
            if tail:
                tails.add(tail)
    for t in tails:
        if t.endswith(".git"):
            t = t[:-4]
        if t:
            repo_tails_to_dep_idx.setdefault(t, set()).add(idx)

dep_git_urls = [set() for _ in dep_infos]


def match_url_by_tail(url: str):
    tail = url.rstrip("/").rsplit("/", 1)[-1].lower()
    if tail.endswith(".git"):
        tail = tail[:-4]
    matches = repo_tails_to_dep_idx.get(tail)
    if matches and len(matches) == 1:
        return next(iter(matches))
    return None


def scan_dep_table_for_git_urls(table):
    if not isinstance(table, dict):
        return
    for dep_key, spec in table.items():
        if not isinstance(spec, dict):
            continue
        git_url = spec.get("git")
        if not isinstance(git_url, str):
            continue
        crate_name = spec.get("package") if isinstance(spec.get("package"), str) else dep_key
        dep_idx = crate_to_dep_idx.get(crate_name)
        if dep_idx is None:
            dep_idx = match_url_by_tail(git_url)
        if dep_idx is not None:
            dep_git_urls[dep_idx].add(git_url)


def scan_cargo_toml_git_urls(toml_path: Path):
    text = toml_path.read_text(encoding="utf-8")
    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            data = None
        if isinstance(data, dict):
            for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                scan_dep_table_for_git_urls(data.get(key))
            ws = data.get("workspace")
            if isinstance(ws, dict):
                scan_dep_table_for_git_urls(ws.get("dependencies"))
            targets = data.get("target")
            if isinstance(targets, dict):
                for tspec in targets.values():
                    if isinstance(tspec, dict):
                        for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                            scan_dep_table_for_git_urls(tspec.get(key))
            patches = data.get("patch")
            if isinstance(patches, dict):
                for url, ptable in patches.items():
                    if not isinstance(url, str):
                        continue
                    matched_idx = None
                    if isinstance(ptable, dict):
                        for pkey, pspec in ptable.items():
                            cname = pkey
                            if isinstance(pspec, dict) and isinstance(pspec.get("package"), str):
                                cname = pspec["package"]
                            if cname in crate_to_dep_idx:
                                dep_git_urls[crate_to_dep_idx[cname]].add(url)
                                matched_idx = crate_to_dep_idx[cname]
                    if matched_idx is None:
                        dep_idx = match_url_by_tail(url)
                        if dep_idx is not None:
                            dep_git_urls[dep_idx].add(url)
            return

    # Regex fallback when tomllib is unavailable.
    for line in text.splitlines():
        m = re.match(
            r'^\s*([A-Za-z0-9_-]+)\s*=\s*\{[^#\n]*?\bgit\s*=\s*"([^"]+)"',
            line,
        )
        if m:
            dep_key, url = m.groups()
            pkg_m = re.search(r'\bpackage\s*=\s*"([^"]+)"', line)
            crate_name = pkg_m.group(1) if pkg_m else dep_key
            dep_idx = crate_to_dep_idx.get(crate_name)
            if dep_idx is None:
                dep_idx = match_url_by_tail(url)
            if dep_idx is not None:
                dep_git_urls[dep_idx].add(url)
    for m in re.finditer(r'^\s*\[patch\."([^"]+)"\]', text, flags=re.MULTILINE):
        url = m.group(1)
        dep_idx = match_url_by_tail(url)
        if dep_idx is not None:
            dep_git_urls[dep_idx].add(url)


def scan_cargo_lock_git_urls(lock_path: Path):
    if not lock_path.is_file() or lock_path.is_symlink():
        return
    text = lock_path.read_text(encoding="utf-8")
    current_name = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "[[package]]":
            current_name = None
            continue
        m_name = re.match(r'^name\s*=\s*"([^"]+)"$', line)
        if m_name:
            current_name = m_name.group(1)
            continue
        m_src = re.match(r'^source\s*=\s*"git\+([^"#?]+)', line)
        if m_src and current_name:
            url = m_src.group(1)
            dep_idx = crate_to_dep_idx.get(current_name)
            if dep_idx is None:
                dep_idx = match_url_by_tail(url)
            if dep_idx is not None:
                dep_git_urls[dep_idx].add(url)


for _label, _orig, staged in all_repos:
    for toml_path in iter_cargo_tomls(staged):
        scan_cargo_toml_git_urls(toml_path)
    scan_cargo_lock_git_urls(staged / "Cargo.lock")

# Preserve default canonical git URLs for FIELD (idx 0) and GRASS (idx 1) if none found.
if not dep_git_urls[0]:
    dep_git_urls[0].add("https://github.com/SueHeir/field.git")
if not dep_git_urls[1]:
    dep_git_urls[1].add("https://github.com/SueHeir/grass.git")


def rewrite_external_path_deps(repo_stage_root: Path):
    table_dep_re = re.compile(
        r'^\s*\[(?:(?:workspace|target\.[^]]+)\.)?'
        r'(?:dependencies|dev-dependencies|build-dependencies)\.([A-Za-z0-9_-]+)\]\s*(?:#.*)?$'
    )
    patch_dep_re = re.compile(
        r'^\s*\[patch\."[^"]+"\.([A-Za-z0-9_-]+)\]\s*(?:#.*)?$'
    )
    any_header_re = re.compile(r'^\s*\[.*\]\s*(?:#.*)?$')
    inline_path_re = re.compile(
        r'^(\s*([A-Za-z0-9_-]+)\s*=\s*\{[^#\n]*?\bpath\s*=\s*")([^"]+)(".*\n?)$'
    )
    table_path_re = re.compile(r'^(\s*path\s*=\s*")([^"]+)(".*\n?)$')
    table_pkg_re = re.compile(r'^\s*package\s*=\s*"([^"]+)"')

    for toml_path in iter_cargo_tomls(repo_stage_root):
        original = toml_path.read_text(encoding="utf-8")
        lines = original.splitlines(keepends=True)
        changed = False
        new_lines = []

        # Pre-scan table sections for explicit `package = "..."` overrides.
        section_pkg_override = {}
        cur_sec_idx = None
        for idx_line, line in enumerate(lines):
            if any_header_re.match(line):
                m_dep = table_dep_re.match(line) or patch_dep_re.match(line)
                cur_sec_idx = idx_line if m_dep else None
                continue
            if cur_sec_idx is not None:
                m_pkg = table_pkg_re.match(line)
                if m_pkg:
                    section_pkg_override[cur_sec_idx] = m_pkg.group(1)

        active_table_crate = None
        for idx_line, line in enumerate(lines):
            if any_header_re.match(line):
                m_dep = table_dep_re.match(line) or patch_dep_re.match(line)
                if m_dep:
                    active_table_crate = section_pkg_override.get(idx_line, m_dep.group(1))
                else:
                    active_table_crate = None
                new_lines.append(line)
                continue

            m_inline = inline_path_re.match(line)
            if m_inline:
                prefix, dep_key, old_path, suffix = m_inline.groups()
                pkg_m = re.search(r'\bpackage\s*=\s*"([^"]+)"', line)
                crate_name = pkg_m.group(1) if pkg_m else dep_key
                if crate_name in all_staged:
                    target_dir = all_staged[crate_name]
                    resolved_old = (toml_path.parent / old_path).resolve(strict=False)
                    if resolved_old != target_dir:
                        line = f"{prefix}{target_dir}{suffix}"
                        changed = True
                new_lines.append(line)
                continue

            if active_table_crate and active_table_crate in all_staged:
                m_tpath = table_path_re.match(line)
                if m_tpath:
                    prefix, old_path, suffix = m_tpath.groups()
                    target_dir = all_staged[active_table_crate]
                    resolved_old = (toml_path.parent / old_path).resolve(strict=False)
                    if resolved_old != target_dir:
                        line = f"{prefix}{target_dir}{suffix}"
                        changed = True

            new_lines.append(line)

        if changed:
            safe_write_text(toml_path, "".join(new_lines), repo_stage_root)


for _label, _orig, staged in all_repos:
    rewrite_external_path_deps(staged)

cargo_dir = stage_consumer / ".cargo"
safe_mkdir(cargo_dir, stage_consumer)

# Merge patches per git URL so multiple dependencies sharing a URL never emit duplicate headers.
patches_by_url = {}
for idx, urls in enumerate(dep_git_urls):
    for url in sorted(urls):
        entry = patches_by_url.setdefault(url, {})
        entry.update(dep_crates_by_idx[idx])

config_lines = [
    "# Auto-generated by .github/scripts/check_efvm_downstream.sh for isolated staging.",
    "",
]
for url in sorted(patches_by_url):
    config_lines.append(f"[patch.{json.dumps(url)}]")
    for name, path in sorted(patches_by_url[url].items()):
        config_lines.append(f"{name} = {{ path = {json.dumps(str(path))} }}")
    config_lines.append("")

safe_write_text(cargo_dir / "config.toml", "\n".join(config_lines), stage_consumer)
PY

export CARGO_TARGET_DIR="${STAGE_ROOT}/target"
METADATA_JSON="${STAGE_ROOT}/metadata.json"

if [[ ${#METADATA_CARGO_ARGS[@]} -gt 0 ]]; then
    echo "==> Resolving ${CONSUMER_LABEL} dependency graph (${METADATA_CARGO_ARGS[*]})"
    (
        cd "${STAGE_CONSUMER}"
        cargo metadata --format-version 1 "${METADATA_CARGO_ARGS[@]}" > "${METADATA_JSON}"
    )
else
    echo "==> Resolving ${CONSUMER_LABEL} dependency graph"
    (
        cd "${STAGE_CONSUMER}"
        cargo metadata --format-version 1 > "${METADATA_JSON}"
    )
fi

VERIFY_ARGS=(
    --metadata "${METADATA_JSON}"
    --consumer "${CONSUMER_LABEL}"
    --dep "FIELD" "${STAGE_FIELD}" "required" "field_"
    --dep "GRASS" "${STAGE_GRASS}" "optional" "grass_"
)
if [[ ${#STAGE_DEPS[@]} -gt 0 ]]; then
    for i in "${!STAGE_DEPS[@]}"; do
        VERIFY_ARGS+=(--dep "${DEP_LABELS[$i]}" "${STAGE_DEPS[$i]}" "required" "")
    done
fi

echo "==> Asserting resolved dependencies point to staged candidates"
python3 - "${VERIFY_ARGS[@]}" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None

args = sys.argv[1:]
metadata_path = None
consumer_label = "consumer"
dep_specs = []  # (label, stage_path, required_mode, prefix)

i = 0
while i < len(args):
    if args[i] == "--metadata":
        metadata_path = Path(args[i + 1])
        i += 2
    elif args[i] == "--consumer":
        consumer_label = args[i + 1]
        i += 2
    elif args[i] == "--dep":
        dep_specs.append((args[i + 1], Path(args[i + 2]).resolve(), args[i + 3], args[i + 4]))
        i += 5
    else:
        sys.exit(f"error: internal verify argument error: {args[i]}")

meta = json.loads(metadata_path.read_text(encoding="utf-8"))
packages_by_id = {pkg["id"]: pkg for pkg in meta.get("packages", [])}
resolve = meta.get("resolve") or {}
nodes = resolve.get("nodes", [])

if not nodes:
    sys.exit("error: cargo metadata returned an empty resolve graph")


def is_within(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath([str(path), str(root)]) == str(root)
    except ValueError:
        return False


def read_package_name(cargo_toml: Path):
    text = cargo_toml.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        pkg = data.get("package")
        if isinstance(pkg, dict) and isinstance(pkg.get("name"), str):
            return pkg["name"]
        return None
    in_pkg = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_pkg = (line == "[package]")
            continue
        if in_pkg:
            m = re.match(r'^name\s*=\s*"([^"]+)"', line)
            if m:
                return m.group(1)
    return None


def discover_crate_names(repo_root: Path):
    names = set()
    skip = {".git", "target", ".cargo", "examples", "tests", "benches"}
    for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip and not os.path.islink(Path(dirpath) / d)
        )
        if "Cargo.toml" in filenames:
            toml = Path(dirpath) / "Cargo.toml"
            if toml.is_symlink():
                continue
            name = read_package_name(toml)
            if name:
                names.add(name)
    return names


dep_names_list = [discover_crate_names(stage_dir) for _lbl, stage_dir, _req, _pfx in dep_specs]
resolved_by_dep = [{} for _ in dep_specs]
errors = []

for node in nodes:
    pkg = packages_by_id.get(node["id"])
    if pkg is None:
        continue
    name = pkg["name"]
    manifest_path = Path(pkg["manifest_path"]).resolve()
    source = pkg.get("source")

    for idx, (_lbl, _stage_dir, _req, prefix) in enumerate(dep_specs):
        if name in dep_names_list[idx]:
            resolved_by_dep[idx].setdefault(name, []).append((manifest_path, source))

for idx, (label, stage_dir, required_mode, _prefix) in enumerate(dep_specs):
    resolved = resolved_by_dep[idx]
    if required_mode == "required" and not resolved:
        errors.append(
            f"no {label} crate was resolved in {consumer_label}'s dependency graph"
        )
    for name, entries in sorted(resolved.items()):
        if len(entries) != 1:
            errors.append(
                f"{label} crate '{name}' is not unified (resolved {len(entries)} times): "
                + ", ".join(f"{p} (source={s})" for p, s in entries)
            )
        for manifest_path, source in entries:
            if source is not None:
                errors.append(
                    f"{label} crate '{name}' resolved from non-path source {source!r} ({manifest_path})"
                )
            elif not is_within(manifest_path, stage_dir):
                errors.append(
                    f"{label} crate '{name}' resolved outside staged {label} {stage_dir}: {manifest_path}"
                )
            else:
                print(f"  [ok] {label} {name} -> {manifest_path}")

if errors:
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    sys.exit(1)
PY

if [[ ${#BUILD_CARGO_ARGS[@]} -gt 0 ]]; then
    echo "==> Building ${CONSUMER_LABEL} (${BUILD_CARGO_ARGS[*]}) against staged candidates"
    (
        cd "${STAGE_CONSUMER}"
        cargo build "${BUILD_CARGO_ARGS[@]}"
    )
else
    echo "==> Building ${CONSUMER_LABEL} against staged candidates"
    (
        cd "${STAGE_CONSUMER}"
        cargo build
    )
fi

echo "==> Downstream ${CONSUMER_LABEL} check passed."
