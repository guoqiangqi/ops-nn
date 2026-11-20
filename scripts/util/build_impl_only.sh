#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SHADOW="${SRC_ROOT}/build/impl_only_shadow"
MANIFEST="${SHADOW}/build/impl_only_manifest.json"

if [[ "${OPS_NN_IMPL_ONLY_ACTIVE:-}" == "1" ]]; then
  echo "[ERROR] recursive impl-only build detected" >&2
  exit 1
fi

ROOT_OPS="${OPS_NN_ROOT_OPS:-}"
if [[ -z "${ROOT_OPS}" ]]; then
  echo "[ERROR] OPS_NN_ROOT_OPS is not set" >&2
  exit 1
fi

echo "================================================================"
echo "[impl-only] source root : ${SRC_ROOT}"
echo "[impl-only] roots       : ${ROOT_OPS}"
echo "[impl-only] shadow      : ${SHADOW}"
echo "================================================================"

rm -rf "${SHADOW}" 2>/dev/null || true
if [[ -e "${SHADOW}" ]]; then
  chmod -R u+w "${SHADOW}" 2>/dev/null || true
  find "${SHADOW}" -mindepth 1 -delete 2>/dev/null || true
  rmdir "${SHADOW}" 2>/dev/null || true
fi
if [[ -e "${SHADOW}" ]]; then
  echo "[ERROR] failed to clean impl-only shadow tree: ${SHADOW}" >&2
  exit 1
fi
mkdir -p "${SHADOW}"

tar -C "${SRC_ROOT}" \
  --exclude='./build' \
  --exclude='./build_out' \
  --exclude='./.git' \
  --exclude='./.opencode' \
  --exclude='./.claude' \
  --exclude='./third_party' \
  -cf - . | tar -C "${SHADOW}" -xf -

ln -s "${SRC_ROOT}/third_party" "${SHADOW}/third_party"

# Normalize source text files; CRLF breaks kernel/config generation on Linux.
# NOTE: `sed -i` rewrites every input file (temp file + rename) even when nothing
# matches, so only pass the files that really contain CRLF (typically a few hundred
# out of ~100k) — otherwise this step costs ~1 minute per build.
CRLF_LIST="${SHADOW}/.crlf_files.txt"
find "${SHADOW}" -type f \
  \( -name '*.sh' -o -name '*.bash' -o -name '*.cmake' -o -name 'CMakeLists.txt' \
     -o -name '*.py' -o -name '*.h' -o -name '*.cpp' -o -name '*.json' \
     -o -name '*.ini' -o -name '*.txt' -o -name '*.csv' -o -name '*.yaml' \
     -o -name '*.yml' -o -name '*.md' \) -print0 2>/dev/null \
  | xargs -0 grep -lI $'\r' 2>/dev/null > "${CRLF_LIST}" || true
if [[ -s "${CRLF_LIST}" ]]; then
  echo "[impl-only] normalizing CRLF in $(wc -l < "${CRLF_LIST}") file(s)"
  xargs -r -a "${CRLF_LIST}" sed -i 's/\r$//'
fi
rm -f "${CRLF_LIST}"

# build.sh calls git submodule; provide a minimal repo.
( cd "${SHADOW}" && git init -q )

# Generate ops_config.txt for dependency closure (preprocess only).
EXPERIMENTAL=FALSE
CANN3RD_ARG=""
for arg in "$@"; do
  case "${arg}" in
    --experimental) EXPERIMENTAL=TRUE ;;
    --cann_3rd_lib_path=*) CANN3RD_ARG="${arg#*=}" ;;
    --no_dependency|--no_dependcy) ;;
  esac
done

# 调用方显式指定的 third_party 路径优先；未指定时回退仓库自带 third_party。
# 注意：preprocess 的 cmake 同样会触发 cann-cmake 获取，因此这里必须尽早确定。
REPO_TP="${SRC_ROOT}/third_party"
CANN3RD="${CANN3RD_ARG:-${REPO_TP}}"
# 调用方路径与仓库 third_party 可能"各有一半"依赖（例如 CI 路径只有
# cann-cmake，仓库里只有 opbase/ops-tensor/lib_cache）。出现缺失时构建会
# 回退到联网 clone（cann-cmake/opbase/ops-tensor 都有该行为）。
# 因此这里把两者合并成"联合视图"：调用方优先，仓库补齐，构建只用一个目录。
if [[ -n "${CANN3RD_ARG}" && "${CANN3RD_ARG}" != "${REPO_TP}" && -d "${CANN3RD_ARG}" && -d "${REPO_TP}" ]]; then
  UNION="${SHADOW}/.cann3rd_union"
  rm -rf "${UNION}"
  mkdir -p "${UNION}"
  for e in "${CANN3RD_ARG}"/*; do
    [ -e "${e}" ] || continue
    ln -sfn "${e}" "${UNION}/$(basename "${e}")"
  done
  for e in "${REPO_TP}"/*; do
    [ -e "${e}" ] || continue
    [ -e "${UNION}/$(basename "${e}")" ] || ln -s "${e}" "${UNION}/$(basename "${e}")"
  done
  CANN3RD="${UNION}"
fi

missing=""
[[ -d "${CANN3RD}/cann-cmake" || -f "${CANN3RD}/cmake-master-058.tar.gz" ]] || missing="${missing} cann-cmake"
[[ -d "${CANN3RD}/opbase" ]] || missing="${missing} opbase"
[[ -d "${CANN3RD}/ops-tensor" ]] || missing="${missing} ops-tensor"
if [[ -z "${missing}" ]]; then
  echo "[impl-only] cann_3rd_lib_path=${CANN3RD} (deps: local)"
else
  echo "[impl-only][WARN] cann_3rd_lib_path=${CANN3RD} (MISSING:${missing}; will fetch from gitcode)"
  if [[ "${OPS_NN_OFFLINE:-0}" == "1" ]]; then
    echo "[impl-only][ERROR] offline build requires:${missing} under \${cann_3rd_lib_path}" >&2
    exit 1
  fi
fi

# ops_config.txt 只与仓库内容有关，与 --ops 无关：缓存后可直接复用，
# 省掉每次 10-16s 的 cmake 预处理。仓库变更时设 OPS_NN_REUSE_OPS_CONFIG=0。
mkdir -p "${SHADOW}/build"
OPS_CFG_CACHE="${OPS_NN_OPS_CONFIG_CACHE:-${SRC_ROOT}/build/impl_only_cache/ops_config.txt}"
if [[ "${OPS_NN_REUSE_OPS_CONFIG:-1}" == "1" && -s "${OPS_CFG_CACHE}" ]]; then
  mkdir -p "${SHADOW}/build/tmp"
  cp -f "${OPS_CFG_CACHE}" "${SHADOW}/build/tmp/ops_config.txt"
  echo "[impl-only] reuse cached ops_config.txt"
else
  (
    cd "${SHADOW}/build"
    cmake \
      -DENABLE_ASAN=FALSE \
      -DCANN_3RD_LIB_PATH="${CANN3RD}" \
      -DENABLE_EXPERIMENTAL="${EXPERIMENTAL}" \
      -DENABLE_CCACHE=TRUE \
      -DENABLE_OP_KERNEL=FALSE \
      -DPREPROCESS_ONLY=ON \
      ..
  ) >/dev/null
  mkdir -p "$(dirname "${OPS_CFG_CACHE}")"
  cp -f "${SHADOW}/build/tmp/ops_config.txt" "${OPS_CFG_CACHE}" 2>/dev/null || true
fi

python3 "${SHADOW}/scripts/util/analyze_l0_deps.py" \
  --root "${SHADOW}" \
  --ops-config "${SHADOW}/build/tmp/ops_config.txt" \
  --ops "${ROOT_OPS}" \
  --out "${MANIFEST}"

# 先用 grep 预筛"可能含注册宏"的文件，避免 Python 遍历整棵树（约 10 万文件）
STRIP_LIST="${SHADOW}/.strip_candidates.txt"
( cd "${SHADOW}" && \
  grep -rlIE 'IMPL_OP|OP_ADD|REGISTER_TILING|REGISTER_OPS_|REGISTER_POOL_|REGISTER_TUNING_|REGISTER_CUSTOM_OP' \
    --include='*.cpp' --include='*.h' \
    --exclude-dir=build --exclude-dir=build_out --exclude-dir=tests \
    --exclude-dir=examples --exclude-dir=third_party --exclude-dir=.git \
    . 2>/dev/null | sed "s#^\./#${SHADOW}/#" > "${STRIP_LIST}" ) || true
export OPS_NN_STRIP_CANDIDATES="${STRIP_LIST}"
echo "[impl-only] strip candidates: $(wc -l < "${STRIP_LIST}") file(s)"

python3 "${SHADOW}/scripts/util/apply_impl_only_deps.py" \
  --root "${SHADOW}" \
  --manifest "${MANIFEST}"

# Exclude dependency prototype headers from the merged package proto library.
# The headers stay in the tree because root sources may include the generated
# operator classes, but they must not be merged (that would register the
# dependency OpDefs).
python3 - "${SHADOW}" "${MANIFEST}" <<'PYEOF'
import json, sys
from pathlib import Path

shadow = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
roots = set(manifest.get("roots", []))
deps = [d for d in manifest.get("deps", []) if d not in roots]
build_dir = shadow / "build"

lines = []
for name in deps:
    for cand in shadow.rglob(name):
        try:
            if not cand.is_dir() or cand.is_relative_to(build_dir):
                continue
        except AttributeError:
            continue
        added = False
        for sub in ("op_graph", "graph"):
            if (cand / sub).is_dir():
                lines.append(str((cand / sub).relative_to(shadow)))
                added = True
        if added:
            break

# 共享 proto 头（如 common/inc/op_graph/op_nn_proto_extend.h）也会注册 OpDef，
# 同样不参与 merged-proto 合并。
if (shadow / "common" / "inc" / "op_graph").is_dir():
    lines.append("common/inc/op_graph")

(shadow / ".impl_only_dep_dirs.txt").write_text(
    "\n".join(sorted(set(lines))) + "\n", encoding="utf-8")

f = shadow / "cmake" / "func.cmake"
s = f.read_text(encoding="utf-8")
old = """  file(GLOB GRAPH_PLUGIN_PROTO_HEADERS ${SOURCE_DIR}/*_proto*.h)
  if(GRAPH_PLUGIN_PROTO_HEADERS)
    target_sources(${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE ${GRAPH_PLUGIN_PROTO_HEADERS})
  endif()"""
new = """  file(RELATIVE_PATH _impl_only_rel "${CMAKE_SOURCE_DIR}" "${SOURCE_DIR}")
  set(_impl_only_skip FALSE)
  if(EXISTS "${CMAKE_SOURCE_DIR}/.impl_only_dep_dirs.txt")
    file(STRINGS "${CMAKE_SOURCE_DIR}/.impl_only_dep_dirs.txt" _impl_only_deps)
    foreach(_impl_only_dep IN LISTS _impl_only_deps)
      if(_impl_only_rel STREQUAL "${_impl_only_dep}")
        set(_impl_only_skip TRUE)
      endif()
    endforeach()
  endif()
  if(NOT _impl_only_skip)
    file(GLOB GRAPH_PLUGIN_PROTO_HEADERS ${SOURCE_DIR}/*_proto*.h)
    if(GRAPH_PLUGIN_PROTO_HEADERS)
      target_sources(${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE ${GRAPH_PLUGIN_PROTO_HEADERS})
    endif()
  endif()"""
assert old in s, "proto merge block not found"
if "_impl_only_rel" not in s:
    s = s.replace(old, new, 1)
    f.write_text(s, encoding="utf-8")
print("[impl-only] proto merge filter applied; dep dirs:", len(set(lines)))
PYEOF

# Rebuild args without an existing --cann_3rd_lib_path.
ARGS=()
HAS_NO_FORCE=FALSE
VENDOR_NAME_ARG=""
CANN3RD_ARG=""
for arg in "$@"; do
  case "${arg}" in
    --no_force) HAS_NO_FORCE=TRUE; ARGS+=("${arg}") ;;
    --cann_3rd_lib_path=*) CANN3RD_ARG="${arg#*=}" ;;
    --vendor_name=*) VENDOR_NAME_ARG="${arg#*=}"; ARGS+=("${arg}") ;;
    --no_dependency|--no_dependcy) ;;
    *) ARGS+=("${arg}") ;;
  esac
done
if [[ "${HAS_NO_FORCE}" != "TRUE" ]]; then
  ARGS+=("--no_force")
fi

# Single-pass packaging: let CPack prune the staging tree right before packing.
# OPS_NN_SELFONLY=repack falls back to the legacy extract/repack flow.
SELFONLY_MODE="${OPS_NN_SELFONLY:-cpack}"
if [[ "${SELFONLY_MODE}" == "1" ]]; then
  SELFONLY_MODE="cpack"
fi
if [[ "${SELFONLY_MODE}" == "cpack" ]]; then
  mkdir -p "${SHADOW}/build" "${SRC_ROOT}/build/impl_only_selfonly"
  export OPS_NN_SELFONLY_MODE=cpack
  export OPS_NN_SHADOW="${SHADOW}"
  export OPS_NN_VENDOR="${VENDOR_NAME_ARG}"
  export OPS_NN_WORK="${SRC_ROOT}/build/impl_only_selfonly"
  export OPS_NN_ALLOWED_TYPES_FILE="${SHADOW}/selfonly_allowed_types.txt"
  export OPS_NN_CPACK_PACKAGE_SCRIPT="${SCRIPT_DIR}/selfonly_cpack.cmake"
else
  unset OPS_NN_CPACK_PACKAGE_SCRIPT || true
fi

set +e
(
  cd "${SHADOW}"
  OPS_NN_IMPL_ONLY_ACTIVE=1 \
    bash ./build.sh "${ARGS[@]}" --cann_3rd_lib_path="${CANN3RD}"
)
RC=$?
set -e

if [[ ${RC} -ne 0 ]]; then
  echo "[ERROR] impl-only build failed with rc=${RC}" >&2
  exit ${RC}
fi

if ! python3 "${SHADOW}/scripts/util/verify_l0_deps.py" \
  --build-dir "${SHADOW}/build" \
  --manifest "${MANIFEST}"; then
  echo "[ERROR] unresolved L0 symbols detected; keep the L0 provider implementation" >&2
  exit 1
fi

rm -rf "${SRC_ROOT}/build_out"
mkdir -p "${SRC_ROOT}/build_out"
cp -a "${SHADOW}/build_out/." "${SRC_ROOT}/build_out/"
mkdir -p "${SRC_ROOT}/build/impl_only"
cp -f "${MANIFEST}" "${SRC_ROOT}/build/impl_only/manifest.json" 2>/dev/null || true

# Legacy two-stage flow (prune after packing, then repack). Only used when
# explicitly requested with OPS_NN_SELFONLY=repack.
if [[ "${SELFONLY_MODE}" == "repack" ]]; then
  bash "${SCRIPT_DIR}/selfonly_post.sh" "${SHADOW}" "${SRC_ROOT}" "${ROOT_OPS}" "${VENDOR_NAME_ARG}" || {
    echo "[ERROR] self-only post-processing failed" >&2
    exit 1
  }
fi

echo "[impl-only] package ready in ${SRC_ROOT}/build_out (selfonly mode: ${SELFONLY_MODE})"
exit 0
