#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CASES_FILE="${SCRIPT_DIR}/cases.tsv"

die() {
    echo "ERROR: $*" >&2
    exit 2
}

CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}"
test -n "${CANN_HOME}" || die "ASCEND_HOME_PATH/ASCEND_TOOLKIT_HOME is not set"

load_vendor() {
    test -n "${GEIR_VENDOR_DIR:-}" || die "GEIR_VENDOR_DIR is required"
    case "${GEIR_VENDOR_DIR}" in
        /*) ;;
        *) die "GEIR_VENDOR_DIR must be absolute: ${GEIR_VENDOR_DIR}" ;;
    esac
    test -d "${GEIR_VENDOR_DIR}" ||
        die "GEIR_VENDOR_DIR does not exist: ${GEIR_VENDOR_DIR}"
    GEIR_VENDOR_DIR="$(realpath "${GEIR_VENDOR_DIR}")"
    export GEIR_VENDOR_DIR
}

configure() {
    cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCANN_HOME="${CANN_HOME}" \
        -DGEIR_VENDOR_DIR="${GEIR_VENDOR_DIR}"
}

build_target() {
    configure || return $?
    cmake --build "${BUILD_DIR}" --target "$@" -j
}

runtime_env() {
    export ASCEND_CUSTOM_OPP_PATH="${GEIR_VENDOR_DIR}"
    export LD_LIBRARY_PATH="${CANN_HOME}/x86_64-linux/lib64:${LD_LIBRARY_PATH:-}"
    # CANN TBE/CannKB requires a Python with scipy/sympy/numpy; use the
    # TTK conda env (Python 3.10) which has all dependencies installed.
    local ttk_env="/root/miniconda3/envs/ttk"
    if [ -d "${ttk_env}" ]; then
        export PATH="${ttk_env}/bin:${PATH}"
        export LD_LIBRARY_PATH="${ttk_env}/lib:${LD_LIBRARY_PATH}"
        export PYTHONPATH="${ttk_env}/lib/python3.10/site-packages:${PYTHONPATH:-}"
    fi
}

resolve_opmaster() {
    local matches=()
    mapfile -t matches < <(
        find "${GEIR_VENDOR_DIR}" -type f -name 'libcust_opmaster_rt2.0.so' | sort
    )
    test "${#matches[@]}" -eq 1 ||
        die "expected one staging libcust_opmaster_rt2.0.so, found ${#matches[@]}"
    GEIR_OPMASTER_SO="${matches[0]}"
    export GEIR_OPMASTER_SO
}

has_capability() {
    local capability="$1"
    awk -F '\t' -v wanted="${capability}" '
        NR == 1 {
            for (i = 1; i <= NF; ++i) {
                if ($i == "capabilities") {
                    column = i
                }
            }
            next
        }
        column {
            count = split($column, values, ",")
            for (i = 1; i <= count; ++i) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", values[i])
                if (values[i] == wanted) {
                    found = 1
                }
            }
        }
        END { exit !found }
    ' "${CASES_FILE}"
}

cmd_build() {
    load_vendor
    rm -rf "${BUILD_DIR}"
    build_target geir_route geir_suite
}

cmd_stage() {
    local package_dir package_build staging
    local run_packages=()
    local vendor_dirs=()

    package_dir="$(realpath "${SCRIPT_DIR}/../..")"
    package_build="${package_dir}/build"
    cmake -E remove_directory "${package_build}"
    cmake -S "${package_dir}" -B "${package_build}" >&2 || return $?
    cmake --build "${package_build}" --target binary package -j >&2 ||
        return $?

    mapfile -t run_packages < <(
        find "${package_build}" -maxdepth 1 -type f -name '*.run' | sort
    )
    test "${#run_packages[@]}" -eq 1 ||
        die "expected one package .run, found ${#run_packages[@]}"
    staging="$(mktemp -d /tmp/geir_opp.XXXXXX)"
    "${run_packages[0]}" --install-path="${staging}" --quiet >&2 ||
        return $?
    mapfile -t vendor_dirs < <(
        find "${staging}/vendors" -mindepth 1 -maxdepth 1 -type d | sort
    )
    test "${#vendor_dirs[@]}" -eq 1 ||
        die "expected one staging vendor, found ${#vendor_dirs[@]}"
    realpath "${vendor_dirs[0]}"
}

cmd_route() {
    load_vendor
    build_target geir_route || return $?
    runtime_env

    local raw probe paths path status op_type
    op_type="$("${BUILD_DIR}/geir_route" --op-type)" ||
        die "cannot read OpType from geir_route"
    test -n "${op_type}" || die "empty OpType from geir_route"
    raw="$(mktemp /tmp/geir-route.XXXXXX.log)"
    (
        cd "${SCRIPT_DIR}"
        export ASCEND_SLOG_PRINT_TO_STDOUT=1
        export ASCEND_GLOBAL_LOG_LEVEL=0
        "${BUILD_DIR}/geir_route"
    ) >"${raw}" 2>&1
    probe=$?
    cat "${raw}"

    paths="$(
        grep -oE "CallInferFunc:Op [^[]*\\[${op_type}\\] Call InferShapeFuncV[12]" \
            "${raw}" |
            sed -E 's/.*InferShapeFunc(V[12]).*/\1/' |
            sort -u
    )"
    if grep -qE 'Cannot find the (input|output) desc named' "${raw}"; then
        status="DESCRIPTOR_ERROR"
    elif test "${probe}" -eq 0 &&
         test "$(printf '%s\n' "${paths}" | grep -c .)" -eq 1; then
        status="UNIQUE"
    else
        status="NOT_UNIQUE"
    fi
    path="$(printf '%s' "${paths}" | paste -sd, -)"
    test -n "${path}" || path="UNKNOWN"
    printf 'ROUTE op=%s path=%s status=%s probe_exit=%s\n' \
        "${op_type}" "${path}" "${status}" "${probe}"
    rm -f "${raw}"

    test "${status}" = "UNIQUE" && test "${probe}" -eq 0
}

cmd_suite() {
    local mode="$1"
    load_vendor
    test -s "${CASES_FILE}" || die "missing case manifest: ${CASES_FILE}"
    build_target geir_suite || return $?
    runtime_env
    if test "${mode}" = "reject"; then
        export ASCEND_SLOG_PRINT_TO_STDOUT=1
        export ASCEND_GLOBAL_LOG_LEVEL=0
    fi
    if has_capability direct-dtype-callback; then
        resolve_opmaster
    fi
    (
        cd "${SCRIPT_DIR}"
        if test "${mode}" = "reject"; then
            "${BUILD_DIR}/geir_suite" "${mode}" "${CASES_FILE}"
        else
            "${BUILD_DIR}/geir_suite" "${mode}" "${CASES_FILE}" 2>/dev/null
        fi
    )
}

case "${1:-}" in
    stage)  cmd_stage ;;
    build)  cmd_build ;;
    route)  cmd_route ;;
    test)   cmd_suite test ;;
    reject) cmd_suite reject ;;
    *)
        echo "usage: $0 stage|build|route|test|reject" >&2
        exit 2
        ;;
esac
