#!/usr/bin/env bash
set -euo pipefail

# Run TTK against the latest workspace kernel without modifying the CANN vendor
# installation.  The installed package supplies compiler metadata/common
# headers; the workspace op_kernel directory supplies the source under test.

container="${TTK_CONTAINER:-zx}"

sudo docker exec -i "$container" bash -l -s -- "$@" <<'IN_CONTAINER'
set -euo pipefail

workspace_op=/home/z00982109/reference/ops-nn/optim/inplace_apply_ftrl
ttk_root=/home/z00982109/reference/ops-test-kit-latest
installed_tbe=/usr/local/Ascend/cann-9.0.0/opp/vendors/InplaceApplyFtrl_nn/op_impl/ai_core/tbe
staged_opp=/tmp/inplace_ftrl_ttk_workspace_opp
staged_tbe=${staged_opp}/op_impl/ai_core/tbe
generated_impl=${staged_tbe}/InplaceApplyFtrl_nn_impl
custom_impl=${staged_tbe}/impl

mkdir -p "${staged_tbe}"
cp -a "${installed_tbe}/." "${staged_tbe}/"

# TTK custom OPP imports impl.dynamic.<op>.  Mirror the generated package into
# that conventional layout, then overwrite all operator kernel sources from
# the workspace on every invocation.
mkdir -p "${custom_impl}"
cp -a "${generated_impl}/dynamic" "${custom_impl}/"
cp -a "${generated_impl}/ascendc" "${custom_impl}/"
touch "${custom_impl}/__init__.py" "${custom_impl}/dynamic/__init__.py"
cp -a "${workspace_op}/op_kernel/." \
    "${custom_impl}/ascendc/inplace_apply_ftrl/"

export ASCEND_CUSTOM_OPP_PATH="${staged_opp}"
export TTK_RUNTIME_SHAPE_AGNOSTIC_OPS=inplace_apply_ftrl
export PYTHONPATH="${workspace_op}/tests:${PYTHONPATH:-}"
cd "${ttk_root}"

if [ "$#" -eq 0 ]; then
    set -- \
        -i "${workspace_op}/tests/whitebox_result.csv" \
        -o "${workspace_op}/tests/whitebox_result_workspace.csv" \
        --plugin "${workspace_op}/tests" \
        --device=8 --pc=1 --run=1 --compare=close \
        --task-prof=false --no-memory-check --single-log
fi

python3 -c 'import sitecustomize; sitecustomize._install_ttk_shape_agnostic_cache(); from ttk.cli import main; main()' kernel "$@"
IN_CONTAINER
