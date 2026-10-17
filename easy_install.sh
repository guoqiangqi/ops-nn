#!/usr/bin/env bash

set -Eeuo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly OPHOST_SOURCE="${SCRIPT_DIR}/build/libophost_nn.so"
readonly CMCT_SOURCE="${SCRIPT_DIR}/matmul/common/cmct"

usage() {
  cat <<'EOF'
Usage:
  bash easy_install.sh <operator_name> <cann_path>

Example:
  sudo bash easy_install.sh quant_batch_matmul_v3 /usr/local/Ascend/cann-9.2.0
EOF
}

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

if [[ $# -ne 2 ]]; then
  usage
  exit 1
fi

readonly OP_NAME="$1"
[[ "${OP_NAME}" =~ ^[A-Za-z0-9_]+$ ]] || die "Invalid operator name: ${OP_NAME}"

command -v realpath >/dev/null 2>&1 || die "realpath is required"
command -v find >/dev/null 2>&1 || die "find is required"

[[ -f "${OPHOST_SOURCE}" ]] || die "Host library not found: ${OPHOST_SOURCE}. Build ops-nn first."

mapfile -t op_dirs < <(
  find "${SCRIPT_DIR}" -mindepth 2 -maxdepth 2 -type d -name "${OP_NAME}" -print
)
if [[ ${#op_dirs[@]} -eq 0 ]]; then
  die "Operator directory not found under ${SCRIPT_DIR}: ${OP_NAME}"
elif [[ ${#op_dirs[@]} -gt 1 ]]; then
  printf '[ERROR] Multiple operator directories found for %s:\n' "${OP_NAME}" >&2
  printf '  %s\n' "${op_dirs[@]}" >&2
  exit 1
fi

readonly KERNEL_SOURCE="${op_dirs[0]}/op_kernel"
[[ -d "${KERNEL_SOURCE}" ]] || die "Kernel source directory not found: ${KERNEL_SOURCE}"

[[ -d "$2" ]] || die "CANN path does not exist: $2"
readonly CANN_PATH="$(realpath -- "$2")"
[[ "$(basename -- "${CANN_PATH}")" == "cann-9.2.0" ]] || \
  die "Expected the cann-9.2.0 root directory, got: ${CANN_PATH}"

readonly OPHOST_DEST_DIR="${CANN_PATH}/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/x86_64"
readonly OPHOST_DEST="${OPHOST_DEST_DIR}/libophost_nn.so"
readonly KERNEL_DEST_PARENT="${CANN_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc"
readonly KERNEL_DEST="${KERNEL_DEST_PARENT}/${OP_NAME}"
readonly COMMON_DEST="${KERNEL_DEST_PARENT}/common"
readonly CMCT_DEST="${COMMON_DEST}/cmct"

[[ -d "${CMCT_SOURCE}" ]] || die "CMCT source directory not found: ${CMCT_SOURCE}"
[[ -d "${OPHOST_DEST_DIR}" ]] || die "CANN op_host directory not found: ${OPHOST_DEST_DIR}"
[[ -d "${KERNEL_DEST_PARENT}" ]] || die "CANN AscendC directory not found: ${KERNEL_DEST_PARENT}"
[[ -d "${CMCT_DEST}" ]] || die "CANN CMCT directory not found: ${CMCT_DEST}"
[[ -w "${OPHOST_DEST_DIR}" && -w "${KERNEL_DEST_PARENT}" && -w "${CMCT_DEST}" ]] || \
  die "CANN installation is not writable. Re-run this script with sudo."

readonly OPHOST_TEMP="${OPHOST_DEST}.tmp.$$"
readonly KERNEL_TEMP="${KERNEL_DEST_PARENT}/.${OP_NAME}.tmp.$$"
readonly CMCT_TEMP="${COMMON_DEST}/.cmct.tmp.$$"

cleanup() {
  rm -f -- "${OPHOST_TEMP}"
  rm -rf -- "${KERNEL_TEMP}"
  rm -rf -- "${CMCT_TEMP}"
}
trap cleanup EXIT

echo "[INFO] Operator       : ${OP_NAME}"
echo "[INFO] CANN path      : ${CANN_PATH}"
echo "[INFO] Host library  : ${OPHOST_SOURCE} -> ${OPHOST_DEST}"
echo "[INFO] Kernel sources: ${KERNEL_SOURCE} -> ${KERNEL_DEST}"
echo "[INFO] CMCT common   : ${CMCT_SOURCE} -> ${CMCT_DEST}"

# Stage all artifacts before replacing or updating the installed copies.
cp -a -- "${OPHOST_SOURCE}" "${OPHOST_TEMP}"
mkdir -- "${KERNEL_TEMP}"
cp -a -- "${KERNEL_SOURCE}/." "${KERNEL_TEMP}/"
mkdir -- "${CMCT_TEMP}"
cp -a -- "${CMCT_SOURCE}/." "${CMCT_TEMP}/"

mv -f -- "${OPHOST_TEMP}" "${OPHOST_DEST}"
rm -rf -- "${KERNEL_DEST}"
mv -- "${KERNEL_TEMP}" "${KERNEL_DEST}"
rm -rf -- "${CMCT_DEST}"
mv -- "${CMCT_TEMP}" "${CMCT_DEST}"

trap - EXIT
echo "[SUCCESS] Installed ${OP_NAME} into ${CANN_PATH}"
