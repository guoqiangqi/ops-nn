/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file foreach_a_cos_inplace_apt.cpp
 * \brief
 */
#include "./arch35/foreach_a_cos_inplace_regbase.h"

using namespace ForeachACosInplace;

template <typename T>
__aicore__ inline void ForeachACosInplaceImpl(GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling, TPipe* tPipe)
{
    GET_TILING_DATA_WITH_STRUCT(ForeachSoloTilingDataRegbase, tiling_data_in, tiling);
    const ForeachSoloTilingDataRegbase* __restrict tilingData = &tiling_data_in;
    ForeachACosInplaceRegbase<T, ForeachSoloTilingDataRegbase> op;
    op.Init(x, x, workspace, tilingData, tPipe);
    op.Process();
}

extern "C" __global__ __aicore__ void foreach_a_cos_inplace(GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipeOp;
    if (TILING_KEY_IS(FOREACH_TILING_KEY_HALF)) {
        ForeachACosInplaceImpl<half>(x, workspace, tiling, &pipeOp);
    } else if (TILING_KEY_IS(FOREACH_TILING_KEY_FLOAT)) {
        ForeachACosInplaceImpl<float>(x, workspace, tiling, &pipeOp);
    } else if (TILING_KEY_IS(FOREACH_TILING_KEY_BF16)) {
        ForeachACosInplaceImpl<bfloat16_t>(x, workspace, tiling, &pipeOp);
    }
    pipeOp.Destroy();
}
