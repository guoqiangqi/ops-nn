#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)

CANN_ROOT=${CANN_ROOT:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}
PYTHON_BIN=${PYTHON_BIN:-}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}
ATC_TIMEOUT=${ATC_TIMEOUT:-1800}
VENDOR_NAME=${VENDOR_NAME:-afc_v47}
WORK_ROOT=${WORK_ROOT:-$REPO_ROOT/output/afc_v47_5102_deploy_out}
USE_CANN_OVERLAY=${USE_CANN_OVERLAY:-1}
DEPLOY_TO_B=${DEPLOY_TO_B:-1}

AFC_K=${AFC_K:-4096}
AFC_M=${AFC_M:-256}
AFC_P=${AFC_P:-2}
AFC_SEED=${AFC_SEED:-0}

SERVER_B_HOST=${SERVER_B_HOST:-7.207.180.95}
SERVER_B_USER=${SERVER_B_USER:-root}
SERVER_B_PORT=${SERVER_B_PORT:-22}
SERVER_B_DIR=${SERVER_B_DIR:-/root/afc_v47_5102}
SERVER_B_CANN_ENV=${SERVER_B_CANN_ENV:-}
SERVER_B_DEVICE=${SERVER_B_DEVICE:-0}
SERVER_B_REPEAT=${SERVER_B_REPEAT:-1}
SERVER_B_WARMUP=${SERVER_B_WARMUP:-0}
SSH_IDENTITY=${SSH_IDENTITY:-}
# Passwords are deliberately not stored in this repository.  If the target
# does not accept a key, export AFC_REMOTE_PASSWORD; sshpass -e will consume it.
AFC_REMOTE_PASSWORD=${AFC_REMOTE_PASSWORD:-}

CANN_OVERLAY=$WORK_ROOT/cann_overlay
CASE_DIR=$WORK_ROOT/case
OM_DIR=$WORK_ROOT/model
OPP_INSTALL=$WORK_ROOT/opp_install
BUNDLE=$WORK_ROOT/bundle
ARCHIVE=$WORK_ROOT/afc_v47_5102_mc62_bundle.tar.gz

step() { printf '\n========== [server A] %s ==========\n' "$1"; }
die() { echo "ERROR: $*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || die "missing file: $1"; }
require_cmd() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

resolve_python() {
    local candidate resolved
    local -a candidates=()
    if [[ -n "$PYTHON_BIN" ]]; then
        candidates+=("$PYTHON_BIN")
    else
        [[ -n "${CONDA_PREFIX:-}" ]] && candidates+=("$CONDA_PREFIX/bin/python")
        candidates+=(
            "$HOME/miniconda3/envs/torch210npu/bin/python"
            "$HOME/miniconda3/envs/py39/bin/python"
            python3
            python
        )
        while IFS= read -r candidate; do
            candidates+=("$candidate")
        done < <(find "$HOME/miniconda3/envs" "$HOME/anaconda3/envs" \
            -mindepth 3 -maxdepth 3 -type f -path '*/bin/python' -print 2>/dev/null || true)
    fi
    for candidate in "${candidates[@]}"; do
        resolved=$(command -v "$candidate" 2>/dev/null || true)
        [[ -n "$resolved" && -x "$resolved" ]] || continue
        if "$resolved" -c 'import numpy' >/dev/null 2>&1; then
            PYTHON_BIN=$resolved
            return
        fi
    done
    if [[ -n "$PYTHON_BIN" ]]; then
        die "PYTHON_BIN does not exist or cannot import numpy: $PYTHON_BIN"
    fi
    die "no Python interpreter with numpy found; export PYTHON_BIN=/absolute/path/to/python"
}

run_logged() {
    local log=$1
    shift
    printf 'COMMAND='
    printf ' %q' "$@"
    printf '\nLOG=%s\n' "$log"
    set +e
    "$@" 2>&1 | tee "$log"
    local status=${PIPESTATUS[0]}
    set -e
    if (( status != 0 )); then
        echo "ERROR: command exited with $status; last 160 lines:" >&2
        tail -n 160 "$log" >&2 || true
        return "$status"
    fi
}

source_cann() {
    set +u
    if [[ -f "$CANN_ROOT/set_env.sh" ]]; then
        # shellcheck source=/dev/null
        source "$CANN_ROOT/set_env.sh"
    elif [[ -f "$CANN_ROOT/bin/setenv.bash" ]]; then
        # shellcheck source=/dev/null
        source "$CANN_ROOT/bin/setenv.bash"
    else
        set -u
        die "cannot find set_env.sh or bin/setenv.bash under CANN_ROOT=$CANN_ROOT"
    fi
    set -u
}

step "1/9 preflight"
require_file "$REPO_ROOT/build.sh"
require_file "$SCRIPT_DIR/generate_case.py"
require_file "$SCRIPT_DIR/prepare_mc62_overlay.py"
require_file "$SCRIPT_DIR/run_afc_v47_5102.py"
require_file "$SCRIPT_DIR/run_on_server_b.sh"
require_cmd git
require_cmd cmake
require_cmd sha256sum
require_cmd tar
resolve_python
[[ $(uname -m) == x86_64 ]] || echo "WARNING: server A is $(uname -m); the intended host is x86_64"
[[ "$WORK_ROOT" != / && "$WORK_ROOT" != "$REPO_ROOT" && ${#WORK_ROOT} -gt 12 ]] || die "unsafe WORK_ROOT: $WORK_ROOT"
echo "repo=$REPO_ROOT"
echo "commit=$(git -C "$REPO_ROOT" rev-parse HEAD)"
echo "cann=$CANN_ROOT"
echo "python=$PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
echo "work=$WORK_ROOT"

step "2/9 initialize clean work directory and CANN environment"
rm -rf -- "$WORK_ROOT"
mkdir -p "$WORK_ROOT" "$OM_DIR"
source_cann
ATC_BIN=${ATC_BIN:-$(command -v atc || true)}
[[ -x "$ATC_BIN" ]] || die "ATC not found after sourcing CANN; set ATC_BIN explicitly"

step "3/9 prepare MC62 CANN view"
if [[ "$USE_CANN_OVERLAY" == 1 ]]; then
    "$PYTHON_BIN" "$SCRIPT_DIR/prepare_mc62_overlay.py" "$CANN_ROOT" "$CANN_OVERLAY"
    export ASCEND_HOME_PATH=$CANN_OVERLAY
else
    export ASCEND_HOME_PATH=$CANN_ROOT
fi
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
platform_file=$(find "$ASCEND_HOME_PATH" -path '*/data/platform_config/MC62CM12AA.ini' -print -quit)
[[ -n "$platform_file" ]] || die "MC62CM12AA.ini is not visible under ASCEND_HOME_PATH"
echo "platform=$platform_file"

step "4/9 generate deterministic inputs, golden and singleop.json"
"$PYTHON_BIN" "$SCRIPT_DIR/generate_case.py" \
    --output "$CASE_DIR" --k "$AFC_K" --m "$AFC_M" --planes "$AFC_P" --seed "$AFC_SEED" \
    >"$WORK_ROOT/generate_case.log"
"$PYTHON_BIN" -m json.tool "$CASE_DIR/singleop.json" >/dev/null
echo "singleop=$CASE_DIR/singleop.json"

step "5/9 build AfcV475102 in the ops-nn package"
package_marker=$WORK_ROOT/package_build.started
: >"$package_marker"
(
    cd "$REPO_ROOT"
    run_logged "$WORK_ROOT/package_build.log" \
        bash build.sh --pkg --soc=mc62 --vendor_name="$VENDOR_NAME" --ops=afc_v47_5102 -j"$JOBS"
)
kernel_dir=$REPO_ROOT/build/binary/mc62/bin/mc62/afc_v47_5102
mapfile -t kernel_objects < <(find "$kernel_dir" -maxdepth 1 -type f -name '*.o' -print 2>/dev/null)
(( ${#kernel_objects[@]} > 0 )) || die "package build returned success but no MC62 kernel object exists under $kernel_dir"
kernel_config=$REPO_ROOT/build/binary/mc62/bin/config/mc62/afc_v47_5102.json
require_file "$kernel_config"
if grep -E '\[ERROR\]|do not registe tiling struct|Custom tiling so not existed' "$WORK_ROOT/package_build.log"; then
    die "package build log contains a fatal-looking diagnostic; inspect $WORK_ROOT/package_build.log"
fi
echo "kernel_object=${kernel_objects[0]}"
echo "kernel_config=$kernel_config"
shopt -s nullglob
packages=()
while IFS= read -r candidate; do
    packages+=("$candidate")
done < <(find "$REPO_ROOT/build_out" -maxdepth 1 -type f -name '*.run' -newer "$package_marker" -print 2>/dev/null)
(( ${#packages[@]} > 0 )) || die "no new .run package generated under $REPO_ROOT/build_out"
opp_run=${packages[0]}
for candidate in "${packages[@]}"; do
    [[ "$candidate" -nt "$opp_run" ]] && opp_run=$candidate
done
echo "package=$opp_run"
sha256sum "$opp_run" | tee "$WORK_ROOT/package.sha256"

step "6/9 install x86 host OPP locally for ATC"
mkdir -p "$OPP_INSTALL"
run_logged "$WORK_ROOT/package_install.log" bash "$opp_run" --install-path="$OPP_INSTALL"
opp_env=$(find "$OPP_INSTALL" -type f -name set_env.bash -print -quit)
[[ -n "$opp_env" ]] || die "installed set_env.bash not found under $OPP_INSTALL"
set +u
# shellcheck source=/dev/null
source "$opp_env"
set -u
echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-}"

step "7/9 compile singleop.json to MC62 OM"
atc_command=(
    "$ATC_BIN"
    --singleop="$CASE_DIR/singleop.json"
    --output="$OM_DIR"
    --soc_version=MC62CM12AA
    --log=info
)
printf 'ATC_COMMAND='
printf ' %q' "${atc_command[@]}"
printf '\nATC_TIMEOUT=%ss\n' "$ATC_TIMEOUT"
set +e
if command -v timeout >/dev/null 2>&1; then
    timeout "${ATC_TIMEOUT}s" "${atc_command[@]}" 2>&1 | tee "$WORK_ROOT/atc.log"
else
    "${atc_command[@]}" 2>&1 | tee "$WORK_ROOT/atc.log"
fi
atc_status=${PIPESTATUS[0]}
set -e
if (( atc_status != 0 )); then
    echo "ERROR: ATC exited with $atc_status; last 200 lines:" >&2
    tail -n 200 "$WORK_ROOT/atc.log" >&2 || true
    exit "$atc_status"
fi
mapfile -t om_files < <(find "$OM_DIR" -maxdepth 1 -type f -name '*.om' -print)
[[ ${#om_files[@]} -eq 1 ]] || die "ATC must generate exactly one OM, found ${#om_files[@]} under $OM_DIR"
echo "om=${om_files[0]}"

step "8/9 assemble an OM-only server B bundle"
mkdir -p "$BUNDLE/model" "$BUNDLE/case"
cp "${om_files[0]}" "$BUNDLE/model/"
cp "$CASE_DIR"/* "$BUNDLE/case/"
cp "$SCRIPT_DIR/run_afc_v47_5102.py" "$BUNDLE/"
cp "$SCRIPT_DIR/run_on_server_b.sh" "$BUNDLE/run.sh"
chmod +x "$BUNDLE/run.sh" "$BUNDLE/run_afc_v47_5102.py"
{
    echo "source_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)"
    echo "soc_version=MC62CM12AA"
    echo "op_type=AfcV475102"
    echo "package=$(basename "$opp_run")"
    echo "package_sha256=$(sha256sum "$opp_run" | awk '{print $1}')"
    echo "atc=$ATC_BIN"
    echo "cann_root=$CANN_ROOT"
    echo "build_time_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >"$BUNDLE/BUILD_INFO.txt"
(
    cd "$BUNDLE"
    sha256sum model/*.om case/* run.sh run_afc_v47_5102.py BUILD_INFO.txt >SHA256SUMS
)
tar -C "$WORK_ROOT" -czf "$ARCHIVE" bundle
echo "archive=$ARCHIVE"

step "9/9 copy to server B and execute"
if [[ "$DEPLOY_TO_B" != 1 ]]; then
    echo "DEPLOY_TO_B=$DEPLOY_TO_B; bundle is ready but no remote action was performed"
    exit 0
fi
require_cmd ssh
require_cmd scp
ssh_prefix=()
if [[ -n "$AFC_REMOTE_PASSWORD" ]]; then
    require_cmd sshpass
    export SSHPASS=$AFC_REMOTE_PASSWORD
    ssh_prefix=(sshpass -e)
fi
ssh_options=(-p "$SERVER_B_PORT" -o StrictHostKeyChecking=accept-new)
scp_options=(-P "$SERVER_B_PORT" -o StrictHostKeyChecking=accept-new)
if [[ -n "$SSH_IDENTITY" ]]; then
    ssh_options+=(-i "$SSH_IDENTITY")
    scp_options+=(-i "$SSH_IDENTITY")
fi
remote=$SERVER_B_USER@$SERVER_B_HOST
release=$SERVER_B_DIR/release_$(date -u +%Y%m%d_%H%M%S)
archive_name=$(basename "$ARCHIVE")
printf -v server_dir_q '%q' "$SERVER_B_DIR"
printf -v release_q '%q' "$release"
printf -v archive_q '%q' "$SERVER_B_DIR/$archive_name"
printf -v cann_env_q '%q' "$SERVER_B_CANN_ENV"
"${ssh_prefix[@]}" ssh "${ssh_options[@]}" "$remote" "mkdir -p $server_dir_q $release_q"
"${ssh_prefix[@]}" scp "${scp_options[@]}" "$ARCHIVE" "$remote:$SERVER_B_DIR/$archive_name"
"${ssh_prefix[@]}" ssh "${ssh_options[@]}" "$remote" \
    "set -e; tar -xzf $archive_q -C $release_q; CANN_ENV=$cann_env_q DEVICE_ID=$SERVER_B_DEVICE REPEAT=$SERVER_B_REPEAT WARMUP=$SERVER_B_WARMUP bash $release_q/bundle/run.sh"
echo "remote_release=$remote:$release"
