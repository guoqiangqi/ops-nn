# =============================================================================
# ascend_requant/tests/blackbox/ttk/env_vars.sh
# =============================================================================
# Environment variables for TTK aclnn black-box runs.
# All paths are resolved relative to this script's location so the file is
# portable across checkouts. Override any variable externally to redirect.
# =============================================================================
_TTK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PKG_DIR="$(cd "${_TTK_DIR}/../../.." && pwd)"   # ascend_requant/ package root

# PKG: vendor operator package root (this repo).
export PKG="${PKG:-${_PKG_DIR}}"

# GLACIER_ROOT: ops-registry-invoke-glacier skill repo root (external dependency).
# Set $GLACIER_ROOT externally to override; otherwise auto-discover by walking
# up from this script to the workspace root, then into the skill repo.
if [ -z "${GLACIER_ROOT:-}" ]; then
    _ws_root="$(cd "${_PKG_DIR}/../../../../.." && pwd)"
    _candidate="${_ws_root}/agent/0807skill/skills-dev/plugins-official/ops-registry-invoke-glacier"
    [ -d "${_candidate}/.opencode/skills" ] && export GLACIER_ROOT="${_candidate}" || export GLACIER_ROOT=""
else
    export GLACIER_ROOT="${GLACIER_ROOT}"
fi

# Skill paths: derived from GLACIER_ROOT; override externally if needed.
export SKILL_DIR="${SKILL_DIR:-${GLACIER_ROOT}/.opencode/skills/blackbox-tester}"
export TTK_SKILL="${TTK_SKILL:-${GLACIER_ROOT}/.opencode/skills/ops-ttk}"

# Golden + plugin: prefer the in-repo copies under tests/assets/.
# External golden.py source: docs/ascend_requant/develop/golden.py (skill repo).
# tests/assets/golden.py is a verbatim copy; tests/assets/golden_plugin.py is
# the merged aclnn+kernel TTK adapter.
export GOLDEN="${GOLDEN:-${_TTK_DIR}/../../assets/golden.py}"
export SPEC="${SPEC:-${GLACIER_ROOT}/docs/ascend_requant/spec.yaml}"

export OPTYPE="AscendRequant"
export ACLNN_API="aclnnAscendRequant"
export GOLDEN_FN="golden"

# Output / case dirs (relative to TTK dir).
export OUTDIR="${_TTK_DIR}"
export MERGED="${_TTK_DIR}/blackbox_all.csv"
export NEG="${_TTK_DIR}/blackbox_l2_neg.csv"

# Merged golden plugin (aclnn + kernel modes).
export PLUGIN="${_TTK_DIR}/../../assets/golden_plugin.py"

export INPUT_DIST_ARG=''
export VENDOR="${VENDOR:-$ASCEND_OPP_PATH/vendors/AscendRequant}"
