/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_arch35.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_FILTER_V2_ARCH_35_H
#define CONV3D_BACKPROP_FILTER_V2_ARCH_35_H
#include "./arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2.h"
#include "./arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_init_output.h"
#include "./arch35/conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block.h"
#include "./arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_data.h"

using namespace AscendC;
extern "C" __global__ __aicore__ void conv3d_backprop_filter_v2_arch35(GM_ADDR x, GM_ADDR filter_size, GM_ADDR out_backprop,
                                                                GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling) {
    if (workSpace == nullptr) {
        return;
    }
    SetSysWorkspace(workSpace);
    GM_ADDR user1 = GetUserWorkspace(workSpace);
    if (user1 == nullptr) {
        return;
    }

#if defined(__DAV_C220__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_0);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif

    REGISTER_TILING_DEFAULT(conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData, tilingData, tiling);
    // 1982的AscendC::SyncAll()在camodel中不生效，因此在单算子运行camodel时需注释清零动作；
    Conv3dDwInitOutput<DTYPE_Y> opInitOutput;
    opInitOutput.Init(y, &tilingData);
    opInitOutput.Process();
    opInitOutput.Destroy();

    if (TILING_KEY_IS(0)) {
        Conv3dDw<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
                 ConvolutionBackprop::L0cCondition::NORMAL> op;
        op.Init(x, out_backprop, y, user1, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);  // cube: 1 vector: 2
        Conv3dDwBasicBlockStreamK<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y> op;
        op.Init(x, out_backprop, y, user1, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);  // cube: 1 vector: 2
        Conv3dDwBasicBlockMNStreamK<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y> op;
        op.Init(x, out_backprop, y, user1, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(10)) {
        KERNEL_TASK_TYPE(10, KERNEL_TYPE_MIX_AIC_1_2);  // cube: 1 vector: 2
        Conv3dDw<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
                 ConvolutionBackprop::L0cCondition::ENLARGER> op;
        op.Init(x, out_backprop, y, user1, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(20)) {
        KERNEL_TASK_TYPE(20, KERNEL_TYPE_MIX_AIC_1_2);  // cube: 1 vector: 2
        Conv3dDw<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
                 ConvolutionBackprop::L0cCondition::DETERMINISTIC> op;
        op.Init(x, out_backprop, y, user1, &tilingData);
        op.ProcessWithDeterministic();
    }
}
#endif  // CONV3D_BACKPROP_FILTER_V2_310_H