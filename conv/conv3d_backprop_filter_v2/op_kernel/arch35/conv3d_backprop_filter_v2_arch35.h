/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_arch35.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_FILTER_V2_ARCH_35_H
#define CONV3D_BACKPROP_FILTER_V2_ARCH_35_H

#include "conv3d_backprop_filter_v2/conv3d_backprop_filter_v2.h"
#include "conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_init_output_arch35.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_arch35.h"
#include "conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_data.h"
#include "conv3d_backprop_filter_v2/conv2d_dw_winograd.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_dload.h"

using namespace AscendC;

#define CONV3D_DW_INPUT_RUN_OP(...)                      \
    do {                                                 \
        __VA_ARGS__ op;                                  \
        op.Init(x, out_backprop, y, user1, &tilingData); \
        op.Process();                                    \
    } while (0)

template <uint32_t conv3DDWTemplateId, bool isSplitKernelHW, bool groupEnlarge, uint32_t winogradTilingFlag,
          bool winogradResidentFlag>
__global__ __aicore__ void conv3d_backprop_filter_v2_arch35(GM_ADDR x, GM_ADDR filter_size, GM_ADDR out_backprop,
                                                            GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData, tilingData, tiling);

    GM_ADDR user1 = nullptr;
    if (workSpace != nullptr) {
        SetSysWorkspace(workSpace);
        user1 = GetUserWorkspace(workSpace);
    }
    bool needUserWorkspace = false;
    if constexpr (winogradTilingFlag != TPL_WINOGRAD_DISABLE) {
        needUserWorkspace = true;
    } else if constexpr (conv3DDWTemplateId == TPL_STREAM_K || conv3DDWTemplateId == TPL_MN_STREAM_K) {
        needUserWorkspace = tilingData.dwTiling.streamkType != NO_STREAMK_CALC;
    }
    if (user1 == nullptr && needUserWorkspace) {
        return;
    }

#if defined(__DAV_C220__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_0);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif
    // 1982的AscendC::SyncAll()在camodel中不生效，因此在单算子运行camodel时需注释清零动作；

    if constexpr (winogradTilingFlag != TPL_WINOGRAD_DISABLE) {
        // 存在无效kd切片时(padF>0或kd>di+padF使部分kdIdx无任何有效dout)，y中对应切片无计算写入，
        // 会残留调用方buffer的脏数据。采用与非winograd路径一致的"开头清零"方案：
        // 流水线启动前由独立清零stage(AIV Fill + 跨核同步)将y整体清0，
        // 无效切片无人写入即保持为0，有效切片随后被首个有效dout的普通覆写重新初始化，写模型不变。
        // 清零stage自带独立TPipe且在流水线前完成全核同步，不存在清零UB源与流水线VECIN区域的竞争。
        // 全切片有效(含纯2D场景)时条件不成立直接跳过，零开销。
        if (WinoHasInvalidKdSlice(tilingData.dwTiling.dk, tilingData.dwTiling.di, tilingData.dwTiling.dout,
                                  tilingData.dwTiling.padFront)) {
            Conv3dDwInitOutput<DTYPE_Y> opInitOutput;
            opInitOutput.Init(y, &tilingData);
            opInitOutput.Process();
            opInitOutput.Destroy();
        }
        TPipe pipe;
        CONV3D_DW_INPUT_RUN_OP(Conv2dDwWinograd<DTYPE_X, DTYPE_Y, winogradTilingFlag, winogradResidentFlag>);
        return;
    }

    if constexpr (conv3DDWTemplateId == TPL_DLOAD) {
        CONV3D_DW_INPUT_RUN_OP(Conv3DDwDLoad<DTYPE_X>);
        return;
    }
    Conv3dDwInitOutput<DTYPE_Y> opInitOutput;
    opInitOutput.Init(y, &tilingData);
    opInitOutput.Process();
    opInitOutput.Destroy();

    if constexpr (conv3DDWTemplateId == TPL_STREAM_K) {
        CONV3D_DW_INPUT_RUN_OP(Conv3dDwBasicBlockStreamK<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP,
                                                         DTYPE_Y, FORMAT_Y, isSplitKernelHW, groupEnlarge>);
    } else if constexpr (conv3DDWTemplateId == TPL_MN_STREAM_K) {
        CONV3D_DW_INPUT_RUN_OP(Conv3dDwBasicBlockMNStreamK<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP,
                                                           DTYPE_Y, FORMAT_Y, isSplitKernelHW, groupEnlarge>);
    }
}
#endif // CONV3D_BACKPROP_FILTER_V2_ARCH35_H
