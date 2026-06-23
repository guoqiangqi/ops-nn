#include "kernel_operator.h"
#include "arch35/global_lp_pool_tiling_data.h"
#include "arch35/global_lp_pool_tiling_key.h"
#include "arch35/global_lp_pool_kernel.h"

using namespace AscendC;

// ═══════════════════════════════════════════════════════════════════════════
// Templated kernel entry point — framework dispatches based on tiling key
// (ASCENDC_TPL_SEL in global_lp_pool_tiling_key.h).
// DTYPE_X is auto-injected per dtype by the framework (not in tiling key).
// ═══════════════════════════════════════════════════════════════════════════
template <bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void global_lp_pool(
    GM_ADDR input_x, GM_ADDR output_y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GlobalLpPoolTilingData);
    GET_TILING_DATA_WITH_STRUCT(GlobalLpPoolTilingData, tilingData, tiling);

    GlobalLpPoolKernel<DTYPE_X, isEmptyTensor, isTailR> op;
    op.Init(input_x, output_y, workspace, tiling, &tilingData);
    op.Process();
}
