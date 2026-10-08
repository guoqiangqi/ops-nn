#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# Reject blobs that .gitattributes marks as Git LFS (filter=lfs) but that are
# stored as raw binaries instead of LFS pointer files.
#
# Usage:
#   check_lfs_pointer.sh [FILE...]
#       Check the staged blob of each path (pre-commit). Non-LFS paths are skipped.
#   check_lfs_pointer.sh
#       Audit every tracked filter=lfs file at HEAD.
#   check_lfs_pointer.sh --diff <rev>
#       Check added/modified filter=lfs files between <rev> and HEAD.

set -eu

repo_root=$(git rev-parse --show-toplevel)
cd "$repo_root"

source=""
diff_rev=""
files=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cached)
      source="index"
      shift
      ;;
    --diff)
      if [[ $# -lt 2 ]]; then
        echo "check_lfs_pointer.sh: --diff requires a revision" >&2
        exit 2
      fi
      diff_rev="$2"
      source="head"
      shift 2
      ;;
    --)
      shift
      files+=("$@")
      break
      ;;
    -*)
      echo "check_lfs_pointer.sh: unknown option: $1" >&2
      exit 2
      ;;
    *)
      files+=("$1")
      shift
      ;;
  esac
done

if [[ -n "$diff_rev" ]]; then
  mapfile -t files < <(git diff --name-only --diff-filter=AM "${diff_rev}" HEAD)
elif [[ ${#files[@]} -eq 0 ]]; then
  mapfile -t files < <(git ls-files)
  if [[ -z "$source" ]]; then
    source="head"
  fi
fi

# Explicit paths are the commit being assembled, so read the index.
if [[ -z "$source" ]]; then
  source="index"
fi

if [[ ${#files[@]} -eq 0 ]]; then
  exit 0
fi

relpaths=()
for path in "${files[@]}"; do
  if [[ "$path" = /* ]]; then
    path=$(realpath --relative-to="$repo_root" "$path")
  fi
  relpaths+=("$path")
done

# git check-attr --stdin -z writes: path NUL attr NUL value NUL
lfs_paths=()
while IFS= read -r -d '' path && IFS= read -r -d '' attr && IFS= read -r -d '' value; do
  if [[ "$attr" == "filter" && "$value" == "lfs" ]]; then
    lfs_paths+=("$path")
  fi
done < <(printf '%s\0' "${relpaths[@]}" | git check-attr --stdin -z filter)

if [[ ${#lfs_paths[@]} -eq 0 ]]; then
  exit 0
fi

failures=()
for path in "${lfs_paths[@]}"; do
  if [[ "$source" == "index" ]]; then
    spec=":${path}"
  else
    spec="HEAD:${path}"
  fi
  if ! git cat-file -e "$spec" 2>/dev/null; then
    continue
  fi
  # Do not capture the header in a shell variable: raw blobs contain NUL bytes.
  if ! git cat-file blob "$spec" | head -c 30 | grep -q 'version https://git-lfs'; then
    failures+=("$path")
  fi
done

if [[ ${#failures[@]} -gt 0 ]]; then
  echo "Git LFS pointer check failed: ${#failures[@]} file(s) match filter=lfs but the blob is not an LFS pointer." >&2
  echo "Install git-lfs, then re-stage with: git lfs install && git add --renormalize -- <file>" >&2
  for path in "${failures[@]}"; do
    echo "  raw binary: $path" >&2
  done
  exit 1
fi

echo "Git LFS pointer check passed (${#lfs_paths[@]} file(s))."
