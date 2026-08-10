/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! \file attention_residuals_phase1.cpp
 *  \brief Pure-AIV kernel entry for AttentionResidualsPhase1.
 */

#include "arch35/attention_residuals_phase1.h"

extern "C" __global__ __aicore__ void attention_residuals_phase1(GM_ADDR block_residual, GM_ADDR effective_query,
                                                                  GM_ADDR valid_blocks, GM_ADDR m, GM_ADDR o,
                                                                  GM_ADDR l, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AttentionResidualsPhase1TilingData);
    GET_TILING_DATA_WITH_STRUCT(AttentionResidualsPhase1TilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    AttentionResidualsPhase1::PureAivKernel op(pipe, tilingData);
    op.Init(block_residual, effective_query, valid_blocks, m, o, l);
    op.Process();
}
