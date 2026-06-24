/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "fused_linear_silu.h"

extern "C" __global__ __aicore__ void fused_linear_silu(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(FusedLinearSiluTilingData);
    GET_TILING_DATA_WITH_STRUCT(FusedLinearSiluTilingData, tilingData, tiling);

    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    AscendC::TPipe pipe;
    FusedLinearSiluKernel::Kernel<bfloat16_t> op;
    op.Init(x, weight, bias, y, userWorkspace, &tilingData, &pipe);
    op.Process();
}
