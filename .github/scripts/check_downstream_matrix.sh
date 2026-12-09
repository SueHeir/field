#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
SINGLE_GATE="${SCRIPT_DIR}/check_efvm_downstream.sh"
ORIG_ARGS=("$@")

usage() {
    cat <<'EOF'
Usage:
  .github/scripts/check_downstream_matrix.sh [options]

Runs the FIELD downstream consumer build gate across per-consumer arms in
isolated scratch trees (delegating staging, GRASS/FIELD unification, metadata
verification, and `cargo build` to .github/scripts/check_efvm_downstream.sh).

Original source checkouts are never modified. Any dependency repo not supplied
as a local path is shallow-cloned from public GitHub (`main`) into the scratch
tree. Clone failures for public repos record FAIL (exiting non-zero); WITHHELD
is reserved strictly for `dev_field_mr` (private repo) and for `dev_field_fem`
when `dev_field_fem` itself cannot be cloned.

Arms (--arm, repeatable; default: all):
  efvm      dev_field_efvm (--workspace --features mpi_backend)
  fem       dev_field_fem (--workspace --features mpi_backend)
  dem_cfd   dev_couple_dem_cfd (--workspace; deps: soil, dev_field_efvm)
  sph_cfd   dev_couple_sph_cfd (--workspace; deps: soil, dev_soil_sph,
            dev_field_efvm, dev_couple_peri_cfd)
  mr        dev_field_mr (WITHHELD: private repo)
  all       efvm, fem, dem_cfd, sph_cfd, mr

Options:
  --field <path>         Candidate FIELD checkout (default: repo root; env: FIELD_DIR)
  --branch, --field-ref <ref>
                         Optional git branch/commit/tag in --field to export into
                         scratch via `git archive` (default: current working tree)
  --field-rev <sha>      Optional commit SHA label for logging when .git is absent
                         (e.g. under mac-run; env: FIELD_REV)
  --arm <name>           Arm to run (repeatable; default: all)
  --grass <path>         Local GRASS checkout (env: GRASS_DIR)
  --soil <path>          Local SOIL checkout (env: SOIL_DIR)
  --efvm <path>          Local dev_field_efvm checkout (env: EFVM_DIR)
  --fem <path>           Local dev_field_fem checkout (env: FEM_DIR)
  --dem-cfd <path>       Local dev_couple_dem_cfd checkout (env: DEM_CFD_DIR)
  --sph-cfd <path>       Local dev_couple_sph_cfd checkout (env: SPH_CFD_DIR)
  --sph <path>           Local dev_soil_sph checkout (env: SPH_DIR)
  --peri-cfd <path>      Local dev_couple_peri_cfd checkout (env: PERI_CFD_DIR)
  --scratch-root <path>  Base directory for scratch clones and staging
                         (default: ${STAGE_ROOT_BASE:-${TMPDIR:-/tmp}})
  --log <path>           Write a full copy of stdout/stderr to <path>
  --fail-fast            Stop after the first failing arm (default: run all arms)
  -h, --help             Show this help message
EOF
}

FIELD_INPUT="${FIELD_DIR:-${REPO_ROOT}}"
FIELD_REF=""
FIELD_REV_LABEL="${FIELD_REV:-}"
GRASS_INPUT="${GRASS_DIR:-}"
SOIL_INPUT="${SOIL_DIR:-}"
EFVM_INPUT="${EFVM_DIR:-}"
FEM_INPUT="${FEM_DIR:-}"
DEM_CFD_INPUT="${DEM_CFD_DIR:-}"
SPH_CFD_INPUT="${SPH_CFD_DIR:-}"
SPH_INPUT="${SPH_DIR:-}"
PERI_CFD_INPUT="${PERI_CFD_DIR:-}"
SCRATCH_ROOT_INPUT="${STAGE_ROOT_BASE:-}"
LOG_PATH=""
FAIL_FAST=0
REQUESTED_ARMS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --field)
            [[ $# -ge 2 ]] || { echo "error: --field requires a path" >&2; exit 2; }
            FIELD_INPUT="$2"
            shift 2
            ;;
        --field=*)
            FIELD_INPUT="${1#*=}"
            shift
            ;;
        --branch|--field-ref)
            [[ $# -ge 2 ]] || { echo "error: $1 requires a git ref" >&2; exit 2; }
            FIELD_REF="$2"
            shift 2
            ;;
        --branch=*|--field-ref=*)
            FIELD_REF="${1#*=}"
            shift
            ;;
        --field-rev)
            [[ $# -ge 2 ]] || { echo "error: --field-rev requires a value" >&2; exit 2; }
            FIELD_REV_LABEL="$2"
            shift 2
            ;;
        --field-rev=*)
            FIELD_REV_LABEL="${1#*=}"
            shift
            ;;
        --arm)
            [[ $# -ge 2 ]] || { echo "error: --arm requires a name" >&2; exit 2; }
            REQUESTED_ARMS+=("$2")
            shift 2
            ;;
        --arm=*)
            REQUESTED_ARMS+=("${1#*=}")
            shift
            ;;
        --grass)
            [[ $# -ge 2 ]] || { echo "error: --grass requires a path" >&2; exit 2; }
            GRASS_INPUT="$2"
            shift 2
            ;;
        --grass=*)
            GRASS_INPUT="${1#*=}"
            shift
            ;;
        --soil)
            [[ $# -ge 2 ]] || { echo "error: --soil requires a path" >&2; exit 2; }
            SOIL_INPUT="$2"
            shift 2
            ;;
        --soil=*)
            SOIL_INPUT="${1#*=}"
            shift
            ;;
        --efvm)
            [[ $# -ge 2 ]] || { echo "error: --efvm requires a path" >&2; exit 2; }
            EFVM_INPUT="$2"
            shift 2
            ;;
        --efvm=*)
            EFVM_INPUT="${1#*=}"
            shift
            ;;
        --fem)
            [[ $# -ge 2 ]] || { echo "error: --fem requires a path" >&2; exit 2; }
            FEM_INPUT="$2"
            shift 2
            ;;
        --fem=*)
            FEM_INPUT="${1#*=}"
            shift
            ;;
        --dem-cfd)
            [[ $# -ge 2 ]] || { echo "error: --dem-cfd requires a path" >&2; exit 2; }
            DEM_CFD_INPUT="$2"
            shift 2
            ;;
        --dem-cfd=*)
            DEM_CFD_INPUT="${1#*=}"
            shift
            ;;
        --sph-cfd)
            [[ $# -ge 2 ]] || { echo "error: --sph-cfd requires a path" >&2; exit 2; }
            SPH_CFD_INPUT="$2"
            shift 2
            ;;
        --sph-cfd=*)
            SPH_CFD_INPUT="${1#*=}"
            shift
            ;;
        --sph)
            [[ $# -ge 2 ]] || { echo "error: --sph requires a path" >&2; exit 2; }
            SPH_INPUT="$2"
            shift 2
            ;;
        --sph=*)
            SPH_INPUT="${1#*=}"
            shift
            ;;
        --peri-cfd)
            [[ $# -ge 2 ]] || { echo "error: --peri-cfd requires a path" >&2; exit 2; }
            PERI_CFD_INPUT="$2"
            shift 2
            ;;
        --peri-cfd=*)
            PERI_CFD_INPUT="${1#*=}"
            shift
            ;;
        --scratch-root)
            [[ $# -ge 2 ]] || { echo "error: --scratch-root requires a path" >&2; exit 2; }
            SCRATCH_ROOT_INPUT="$2"
            shift 2
            ;;
        --scratch-root=*)
            SCRATCH_ROOT_INPUT="${1#*=}"
            shift
            ;;
        --log)
            [[ $# -ge 2 ]] || { echo "error: --log requires a path" >&2; exit 2; }
            LOG_PATH="$2"
            shift 2
            ;;
        --log=*)
            LOG_PATH="${1#*=}"
            shift
            ;;
        --fail-fast)
            FAIL_FAST=1
            shift
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! -x "${SINGLE_GATE}" ]]; then
    echo "error: missing executable single-consumer gate script: ${SINGLE_GATE}" >&2
    exit 1
fi

if [[ ${#REQUESTED_ARMS[@]} -eq 0 ]]; then
    REQUESTED_ARMS=(all)
fi

ARMS=()
add_arm_unique() {
    local candidate="$1"
    local existing
    if [[ ${#ARMS[@]} -gt 0 ]]; then
        for existing in "${ARMS[@]}"; do
            if [[ "${existing}" == "${candidate}" ]]; then
                return
            fi
        done
    fi
    ARMS+=("${candidate}")
}

for raw_arm in "${REQUESTED_ARMS[@]}"; do
    case "${raw_arm}" in
        all)
            add_arm_unique efvm
            add_arm_unique fem
            add_arm_unique dem_cfd
            add_arm_unique sph_cfd
            add_arm_unique mr
            ;;
        efvm|fem|dem_cfd|sph_cfd|mr)
            add_arm_unique "${raw_arm}"
            ;;
        *)
            echo "error: unknown arm '${raw_arm}' (expected: efvm, fem, dem_cfd, sph_cfd, mr, all)" >&2
            exit 2
            ;;
    esac
done

if [[ -n "${LOG_PATH}" && "${_FIELD_MATRIX_TEE_ACTIVE:-0}" -ne 1 ]]; then
    mkdir -p "$(dirname "${LOG_PATH}")"
    set +e
    CARGO_TERM_COLOR=never _FIELD_MATRIX_TEE_ACTIVE=1 "$0" "${ORIG_ARGS[@]}" 2>&1 | tee "${LOG_PATH}"
    rc=${PIPESTATUS[0]}
    set -e
    exit "${rc}"
fi

SCRATCH_BASE="${SCRATCH_ROOT_INPUT:-${TMPDIR:-/tmp}}"
mkdir -p "${SCRATCH_BASE}"
SCRATCH_BASE_RESOLVED="$(cd "${SCRATCH_BASE}" && pwd -P)"

MATRIX_SCRATCH=""
cleanup() {
    local status=$?
    if [[ -n "${MATRIX_SCRATCH}" && -d "${MATRIX_SCRATCH}" ]]; then
        rm -rf "${MATRIX_SCRATCH}"
    fi
    exit "${status}"
}
trap cleanup EXIT

MATRIX_SCRATCH="$(mktemp -d "${SCRATCH_BASE_RESOLVED}/field_downstream_matrix.XXXXXX")"
CLONE_DIR="${MATRIX_SCRATCH}/clones"
STAGE_BASE="${MATRIX_SCRATCH}/stage"
mkdir -p "${CLONE_DIR}" "${STAGE_BASE}"

FIELD_SRC="$(cd "${FIELD_INPUT}" && pwd -P)"
if [[ -n "${FIELD_REF}" ]]; then
    if ! git -C "${FIELD_SRC}" rev-parse --verify "${FIELD_REF}^{commit}" >/dev/null 2>&1; then
        echo "error: --field-ref '${FIELD_REF}' could not be resolved in ${FIELD_SRC} (does it have .git?)" >&2
        exit 2
    fi
    FIELD_REV_RESOLVED="$(git -C "${FIELD_SRC}" rev-parse "${FIELD_REF}^{commit}")"
    FIELD_EXPORT="${MATRIX_SCRATCH}/field_ref_export"
    mkdir -p "${FIELD_EXPORT}"
    git -C "${FIELD_SRC}" archive "${FIELD_REV_RESOLVED}" | tar -C "${FIELD_EXPORT}" -xf -
    FIELD_TARGET="${FIELD_EXPORT}"
    FIELD_SOURCE_DESC="ref:${FIELD_REF}"
else
    FIELD_TARGET="${FIELD_SRC}"
    if git -C "${FIELD_SRC}" rev-parse HEAD >/dev/null 2>&1; then
        FIELD_REV_RESOLVED="$(git -C "${FIELD_SRC}" rev-parse HEAD)"
        FIELD_SOURCE_DESC="worktree"
    elif [[ -n "${FIELD_REV_LABEL}" ]]; then
        FIELD_REV_RESOLVED="${FIELD_REV_LABEL}"
        FIELD_SOURCE_DESC="worktree (rev from --field-rev/FIELD_REV)"
    else
        FIELD_REV_RESOLVED="unknown (no .git)"
        FIELD_SOURCE_DESC="worktree"
    fi
fi

need_arm() {
    local target="$1"
    local a
    for a in "${ARMS[@]}"; do
        if [[ "${a}" == "${target}" ]]; then
            return 0
        fi
    done
    return 1
}

RESOLVED_REPO_PATH=""
RESOLVED_REPO_REV=""
RESOLVED_REPO_ORIGIN=""
RESOLVED_REPO_ERROR=""

ensure_repo() {
    local name="$1"
    local local_path="$2"
    local https_url="https://github.com/SueHeir/${name}.git"
    local ssh_url="git@github.com:SueHeir/${name}.git"

    RESOLVED_REPO_PATH=""
    RESOLVED_REPO_REV=""
    RESOLVED_REPO_ORIGIN=""
    RESOLVED_REPO_ERROR=""

    if [[ -n "${local_path}" ]]; then
        RESOLVED_REPO_PATH="$(cd "${local_path}" && pwd -P)"
        if git -C "${RESOLVED_REPO_PATH}" rev-parse HEAD >/dev/null 2>&1; then
            RESOLVED_REPO_REV="$(git -C "${RESOLVED_REPO_PATH}" rev-parse HEAD)"
        else
            RESOLVED_REPO_REV="unknown (no .git)"
        fi
        RESOLVED_REPO_ORIGIN="local:${RESOLVED_REPO_PATH}"
        return 0
    fi

    local dest="${CLONE_DIR}/${name}"
    if [[ ! -d "${dest}" ]]; then
        echo "==> Cloning ${name} (main) from ${https_url}"
        if GIT_TERMINAL_PROMPT=0 git clone --depth 1 --branch main --quiet "${https_url}" "${dest}" 2>/dev/null; then
            RESOLVED_REPO_ORIGIN="${https_url}#main"
        else
            rm -rf "${dest}"
            echo "    HTTPS clone failed for ${name}; trying SSH (${ssh_url})"
            if GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=10" \
                git clone --depth 1 --branch main --quiet "${ssh_url}" "${dest}" 2>/dev/null; then
                RESOLVED_REPO_ORIGIN="${ssh_url}#main"
            else
                rm -rf "${dest}"
                RESOLVED_REPO_ERROR="unable to clone ${name} via HTTPS or SSH"
                echo "    error: ${RESOLVED_REPO_ERROR}"
                return 1
            fi
        fi
    fi
    RESOLVED_REPO_PATH="${dest}"
    RESOLVED_REPO_REV="$(git -C "${dest}" rev-parse HEAD)"
    return 0
}

echo "================================================================================"
echo "FIELD Downstream Consumer Build Gate Matrix"
echo "================================================================================"
echo "Date (UTC):   $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "Host:         ${MAC_RUN_HOST:-$(hostname)}"
echo "Arch:         $(uname -s) $(uname -m)"
echo "rustc:        $(rustc -V)"
echo "cargo:        $(cargo -V)"
echo "Arms:         ${ARMS[*]}"
echo "FIELD source: ${FIELD_SOURCE_DESC}"
echo "FIELD rev:    ${FIELD_REV_RESOLVED}"
echo ""

# Determine which public repos are required for the selected arms.
NEED_GRASS=0
NEED_SOIL=0
NEED_EFVM=0
NEED_FEM=0
NEED_DEM_CFD=0
NEED_SPH_CFD=0
NEED_SPH=0
NEED_PERI_CFD=0

if need_arm efvm; then
    NEED_GRASS=1
    NEED_EFVM=1
fi
if need_arm fem; then
    NEED_GRASS=1
    NEED_FEM=1
fi
if need_arm dem_cfd; then
    NEED_GRASS=1
    NEED_SOIL=1
    NEED_EFVM=1
    NEED_DEM_CFD=1
fi
if need_arm sph_cfd; then
    NEED_GRASS=1
    NEED_SOIL=1
    NEED_EFVM=1
    NEED_SPH=1
    NEED_PERI_CFD=1
    NEED_SPH_CFD=1
fi

GRASS_PATH=""; GRASS_REV=""; GRASS_ERR=""
SOIL_PATH=""; SOIL_REV=""; SOIL_ERR=""
EFVM_PATH=""; EFVM_REV=""; EFVM_ERR=""
FEM_PATH=""; FEM_REV=""; FEM_ERR=""
DEM_CFD_PATH=""; DEM_CFD_REV=""; DEM_CFD_ERR=""
SPH_CFD_PATH=""; SPH_CFD_REV=""; SPH_CFD_ERR=""
SPH_PATH=""; SPH_REV=""; SPH_ERR=""
PERI_CFD_PATH=""; PERI_CFD_REV=""; PERI_CFD_ERR=""

echo "==> Resolving input repositories"
if [[ "${NEED_GRASS}" -eq 1 ]]; then
    if ensure_repo "grass" "${GRASS_INPUT}"; then
        GRASS_PATH="${RESOLVED_REPO_PATH}"; GRASS_REV="${RESOLVED_REPO_REV}"
    else
        GRASS_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_SOIL}" -eq 1 ]]; then
    if ensure_repo "soil" "${SOIL_INPUT}"; then
        SOIL_PATH="${RESOLVED_REPO_PATH}"; SOIL_REV="${RESOLVED_REPO_REV}"
    else
        SOIL_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_EFVM}" -eq 1 ]]; then
    if ensure_repo "dev_field_efvm" "${EFVM_INPUT}"; then
        EFVM_PATH="${RESOLVED_REPO_PATH}"; EFVM_REV="${RESOLVED_REPO_REV}"
    else
        EFVM_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_FEM}" -eq 1 ]]; then
    if ensure_repo "dev_field_fem" "${FEM_INPUT}"; then
        FEM_PATH="${RESOLVED_REPO_PATH}"; FEM_REV="${RESOLVED_REPO_REV}"
    else
        FEM_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_SPH}" -eq 1 ]]; then
    if ensure_repo "dev_soil_sph" "${SPH_INPUT}"; then
        SPH_PATH="${RESOLVED_REPO_PATH}"; SPH_REV="${RESOLVED_REPO_REV}"
    else
        SPH_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_PERI_CFD}" -eq 1 ]]; then
    if ensure_repo "dev_couple_peri_cfd" "${PERI_CFD_INPUT}"; then
        PERI_CFD_PATH="${RESOLVED_REPO_PATH}"; PERI_CFD_REV="${RESOLVED_REPO_REV}"
    else
        PERI_CFD_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_DEM_CFD}" -eq 1 ]]; then
    if ensure_repo "dev_couple_dem_cfd" "${DEM_CFD_INPUT}"; then
        DEM_CFD_PATH="${RESOLVED_REPO_PATH}"; DEM_CFD_REV="${RESOLVED_REPO_REV}"
    else
        DEM_CFD_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi
if [[ "${NEED_SPH_CFD}" -eq 1 ]]; then
    if ensure_repo "dev_couple_sph_cfd" "${SPH_CFD_INPUT}"; then
        SPH_CFD_PATH="${RESOLVED_REPO_PATH}"; SPH_CFD_REV="${RESOLVED_REPO_REV}"
    else
        SPH_CFD_ERR="${RESOLVED_REPO_ERROR}"
    fi
fi

echo ""
echo "Input revisions:"
printf "  %-22s %s\n" "field:" "${FIELD_REV_RESOLVED}"
[[ -n "${GRASS_REV}" ]]    && printf "  %-22s %s\n" "grass:" "${GRASS_REV}"
[[ -n "${GRASS_ERR}" ]]    && printf "  %-22s %s\n" "grass:" "UNAVAILABLE (${GRASS_ERR})"
[[ -n "${SOIL_REV}" ]]     && printf "  %-22s %s\n" "soil:" "${SOIL_REV}"
[[ -n "${SOIL_ERR}" ]]     && printf "  %-22s %s\n" "soil:" "UNAVAILABLE (${SOIL_ERR})"
[[ -n "${EFVM_REV}" ]]     && printf "  %-22s %s\n" "dev_field_efvm:" "${EFVM_REV}"
[[ -n "${EFVM_ERR}" ]]     && printf "  %-22s %s\n" "dev_field_efvm:" "UNAVAILABLE (${EFVM_ERR})"
[[ -n "${FEM_REV}" ]]      && printf "  %-22s %s\n" "dev_field_fem:" "${FEM_REV}"
[[ -n "${FEM_ERR}" ]]      && printf "  %-22s %s\n" "dev_field_fem:" "UNAVAILABLE (${FEM_ERR})"
[[ -n "${SPH_REV}" ]]      && printf "  %-22s %s\n" "dev_soil_sph:" "${SPH_REV}"
[[ -n "${SPH_ERR}" ]]      && printf "  %-22s %s\n" "dev_soil_sph:" "UNAVAILABLE (${SPH_ERR})"
[[ -n "${PERI_CFD_REV}" ]] && printf "  %-22s %s\n" "dev_couple_peri_cfd:" "${PERI_CFD_REV}"
[[ -n "${PERI_CFD_ERR}" ]] && printf "  %-22s %s\n" "dev_couple_peri_cfd:" "UNAVAILABLE (${PERI_CFD_ERR})"
[[ -n "${DEM_CFD_REV}" ]]  && printf "  %-22s %s\n" "dev_couple_dem_cfd:" "${DEM_CFD_REV}"
[[ -n "${DEM_CFD_ERR}" ]]  && printf "  %-22s %s\n" "dev_couple_dem_cfd:" "UNAVAILABLE (${DEM_CFD_ERR})"
[[ -n "${SPH_CFD_REV}" ]]  && printf "  %-22s %s\n" "dev_couple_sph_cfd:" "${SPH_CFD_REV}"
[[ -n "${SPH_CFD_ERR}" ]]  && printf "  %-22s %s\n" "dev_couple_sph_cfd:" "UNAVAILABLE (${SPH_CFD_ERR})"
if need_arm mr; then
    printf "  %-22s %s\n" "dev_field_mr:" "WITHHELD (private repo)"
fi
echo ""

SUMMARY_ARM=()
SUMMARY_REPO=()
SUMMARY_STATUS=()
SUMMARY_RC=()
SUMMARY_SECS=()
SUMMARY_NOTE=()
ANY_FAILED=0

run_arm() {
    local arm_id="$1"
    local repo_name="$2"
    local note="$3"
    shift 3

    echo "--------------------------------------------------------------------------------"
    echo "==> ARM: ${arm_id} (${repo_name}) — ${note}"
    echo "--------------------------------------------------------------------------------"

    local t0 t1 elapsed rc
    t0="$(date +%s)"
    set +e
    "${SINGLE_GATE}" --scratch-root "${STAGE_BASE}" "$@"
    rc=$?
    set -e
    t1="$(date +%s)"
    elapsed=$((t1 - t0))

    SUMMARY_ARM+=("${arm_id}")
    SUMMARY_REPO+=("${repo_name}")
    SUMMARY_RC+=("${rc}")
    SUMMARY_SECS+=("${elapsed}")
    SUMMARY_NOTE+=("${note}")

    if [[ "${rc}" -eq 0 ]]; then
        SUMMARY_STATUS+=("PASS")
        echo "==> ARM ${arm_id}: PASS (exit 0, ${elapsed}s)"
    else
        SUMMARY_STATUS+=("FAIL")
        ANY_FAILED=1
        echo "==> ARM ${arm_id}: FAIL (exit ${rc}, ${elapsed}s)"
        if [[ "${FAIL_FAST}" -eq 1 ]]; then
            return 1
        fi
    fi
    echo ""
    return 0
}

record_failed_arm() {
    local arm_id="$1"
    local repo_name="$2"
    local reason="$3"

    echo "--------------------------------------------------------------------------------"
    echo "==> ARM: ${arm_id} (${repo_name}) — FAIL (dependency clone failed)"
    echo "--------------------------------------------------------------------------------"
    echo "FAIL: ${reason}"
    echo ""
    SUMMARY_ARM+=("${arm_id}")
    SUMMARY_REPO+=("${repo_name}")
    SUMMARY_STATUS+=("FAIL")
    SUMMARY_RC+=("1")
    SUMMARY_SECS+=("0")
    SUMMARY_NOTE+=("${reason}")
    ANY_FAILED=1
    if [[ "${FAIL_FAST}" -eq 1 ]]; then
        return 1
    fi
    return 0
}

record_unavailable_arm() {
    local arm_id="$1"
    local repo_name="$2"
    local reason="$3"

    echo "--------------------------------------------------------------------------------"
    echo "==> ARM: ${arm_id} (${repo_name}) — WITHHELD (unavailable on host)"
    echo "--------------------------------------------------------------------------------"
    echo "WITHHELD: ${reason}"
    echo "Supply a local checkout via --${arm_id//_/-} <path> on a host with access."
    echo ""
    SUMMARY_ARM+=("${arm_id}")
    SUMMARY_REPO+=("${repo_name}")
    SUMMARY_STATUS+=("WITHHELD")
    SUMMARY_RC+=("-")
    SUMMARY_SECS+=("0")
    SUMMARY_NOTE+=("${reason}")
}

for arm in "${ARMS[@]}"; do
    case "${arm}" in
        efvm)
            if [[ -z "${GRASS_PATH}" || -z "${EFVM_PATH}" ]]; then
                record_failed_arm "efvm" "dev_field_efvm" "${GRASS_ERR:-${EFVM_ERR}}" || break
            else
                run_arm "efvm" "dev_field_efvm" "--workspace --features mpi_backend" \
                    --field "${FIELD_TARGET}" \
                    --grass "${GRASS_PATH}" \
                    --efvm "${EFVM_PATH}" \
                    --consumer-name "dev_field_efvm" \
                    --workspace || break
            fi
            ;;
        fem)
            if [[ -z "${GRASS_PATH}" ]]; then
                record_failed_arm "fem" "dev_field_fem" "${GRASS_ERR}" || break
            elif [[ -z "${FEM_PATH}" ]]; then
                record_unavailable_arm "fem" "dev_field_fem" "${FEM_ERR}"
            else
                run_arm "fem" "dev_field_fem" "--workspace --features mpi_backend" \
                    --field "${FIELD_TARGET}" \
                    --grass "${GRASS_PATH}" \
                    --consumer "${FEM_PATH}" \
                    --consumer-name "dev_field_fem" \
                    --workspace \
                    --features mpi_backend || break
            fi
            ;;
        dem_cfd)
            if [[ -z "${GRASS_PATH}" || -z "${SOIL_PATH}" || -z "${EFVM_PATH}" || -z "${DEM_CFD_PATH}" ]]; then
                record_failed_arm "dem_cfd" "dev_couple_dem_cfd" "${GRASS_ERR:-${SOIL_ERR:-${EFVM_ERR:-${DEM_CFD_ERR}}}}" || break
            else
                run_arm "dem_cfd" "dev_couple_dem_cfd" "--workspace" \
                    --field "${FIELD_TARGET}" \
                    --grass "${GRASS_PATH}" \
                    --consumer "${DEM_CFD_PATH}" \
                    --consumer-name "dev_couple_dem_cfd" \
                    --dep "${SOIL_PATH}" \
                    --dep "${EFVM_PATH}" \
                    --workspace || break
            fi
            ;;
        sph_cfd)
            if [[ -z "${GRASS_PATH}" || -z "${SOIL_PATH}" || -z "${SPH_PATH}" || -z "${EFVM_PATH}" || -z "${PERI_CFD_PATH}" || -z "${SPH_CFD_PATH}" ]]; then
                record_failed_arm "sph_cfd" "dev_couple_sph_cfd" "${GRASS_ERR:-${SOIL_ERR:-${SPH_ERR:-${EFVM_ERR:-${PERI_CFD_ERR:-${SPH_CFD_ERR}}}}}}" || break
            else
                run_arm "sph_cfd" "dev_couple_sph_cfd" "--workspace" \
                    --field "${FIELD_TARGET}" \
                    --grass "${GRASS_PATH}" \
                    --consumer "${SPH_CFD_PATH}" \
                    --consumer-name "dev_couple_sph_cfd" \
                    --dep "${SOIL_PATH}" \
                    --dep "${SPH_PATH}" \
                    --dep "${EFVM_PATH}" \
                    --dep "${PERI_CFD_PATH}" \
                    --workspace || break
            fi
            ;;
        mr)
            echo "--------------------------------------------------------------------------------"
            echo "==> ARM: mr (dev_field_mr) — WITHHELD"
            echo "--------------------------------------------------------------------------------"
            echo "WITHHELD: dev_field_mr is a private repository; public FIELD downstream gate"
            echo "does not fetch, build, or publish private material-response code or logs."
            echo ""
            SUMMARY_ARM+=("mr")
            SUMMARY_REPO+=("dev_field_mr")
            SUMMARY_STATUS+=("WITHHELD")
            SUMMARY_RC+=("-")
            SUMMARY_SECS+=("0")
            SUMMARY_NOTE+=("private repo")
            ;;
    esac
done

echo "================================================================================"
echo "Summary"
echo "================================================================================"
printf "%-10s %-22s %-10s %-6s %-8s %s\n" "ARM" "CONSUMER" "STATUS" "EXIT" "WALL_S" "NOTES"
printf "%-10s %-22s %-10s %-6s %-8s %s\n" "---" "--------" "------" "----" "------" "-----"
for i in "${!SUMMARY_ARM[@]}"; do
    printf "%-10s %-22s %-10s %-6s %-8s %s\n" \
        "${SUMMARY_ARM[$i]}" \
        "${SUMMARY_REPO[$i]}" \
        "${SUMMARY_STATUS[$i]}" \
        "${SUMMARY_RC[$i]}" \
        "${SUMMARY_SECS[$i]}" \
        "${SUMMARY_NOTE[$i]}"
done
echo "================================================================================"

if [[ "${ANY_FAILED}" -ne 0 ]]; then
    exit 1
fi
exit 0
