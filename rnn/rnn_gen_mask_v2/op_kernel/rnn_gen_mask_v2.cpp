/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rnn_gen_mask_v2.cpp
 * \brief RnnGenMaskV2 kernel入口：根据TilingKey实例化数据类型与调度策略
 */

#include "arch35/rnn_gen_mask_v2.h"

#ifdef __CCE_KT_TEST__
// CPU UT入口：默认DUP策略
extern "C" __global__ __aicore__ void rnn_gen_mask_v2(GM_ADDR seqLength, GM_ADDR x, GM_ADDR seqMask, GM_ADDR workspace,
                                                      GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(RnnGenMaskV2TilingData, tilingData, tiling);
    NsRnnGenMaskV2::RnnGenMaskV2Kernel<DTYPE_X, 0> op;
    op.Init(seqLength, seqMask, &tilingData);
    op.Process();
}

// CPU UT入口：BRCB策略
extern "C" __global__ __aicore__ void rnn_gen_mask_v2_brcb(GM_ADDR seqLength, GM_ADDR x, GM_ADDR seqMask,
                                                           GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA_WITH_STRUCT(RnnGenMaskV2TilingData, tilingData, tiling);
    NsRnnGenMaskV2::RnnGenMaskV2Kernel<DTYPE_X, 1> op;
    op.Init(seqLength, seqMask, &tilingData);
    op.Process();
}

#else
template <typename D_T_X, uint32_t SCH_MODE>
__global__ __aicore__ void rnn_gen_mask_v2(GM_ADDR seqLength, GM_ADDR x, GM_ADDR seqMask, GM_ADDR workspace,
                                           GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RnnGenMaskV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(RnnGenMaskV2TilingData, tilingData, tiling);
    NsRnnGenMaskV2::RnnGenMaskV2Kernel<D_T_X, SCH_MODE> op;
    op.Init(seqLength, seqMask, &tilingData);
    op.Process();
}
#endif
