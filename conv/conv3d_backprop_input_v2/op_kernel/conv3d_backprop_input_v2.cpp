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
 * \file conv3d_backprop_input_v2.cpp
 * \brief
 */
#include "./arch32/conv3d_backprop_input_v2_tiling_data.h"
#if __CCE_AICORE__ == 310
#if defined(__DAV_C310__)
#include "conv3d_backprop_input_v2_310.h"
#endif
#else
#include "./arch32/conv3d_dx_v2_basic_block.h"
#include "./arch32/conv3d_backprop_input_v2_init_output.h"
#include "./arch32/conv3d_backprop_input_v2.h"
#endif

using namespace AscendC;

extern "C" __global__ __aicore__ void conv3d_backprop_input_v2(
    GM_ADDR input_size, GM_ADDR filter, GM_ADDR out_backprop, GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling)
{
#if __CCE_AICORE__ == 310
#if defined(__DAV_C310__)
    conv3d_backprop_input_v2_310(input_size, filter, out_backprop, y, workSpace, tiling);
    return;
#endif
#else
    if (workSpace == nullptr) {
        return;
    }

    GM_ADDR usrWsp = GetUserWorkspace(workSpace);
    if (usrWsp == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(Conv3DBackpropInputV2TilingData);
    GET_TILING_DATA(tilingData, tiling);
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif

    if (tilingData.conv3DDxTiling.initOutputFlag == static_cast<int32_t>(InitOutputFlag::L0_INIT)) {
        // init output with L0C now
        Conv3dDxInitOutput<DTYPE_Y, FORMAT_Y, InitOutputFlag::L0_INIT> opInitOutput;
        opInitOutput.Init(y, &tilingData);
        opInitOutput.Process();
        opInitOutput.Destroy();
    }

    if (TILING_KEY_IS(0)) {
        Conv3dDx<
            DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
            Convolution3DBackprop::B2Condition::BASEK_LT_HKWK>
            op;
        op.Init(filter, out_backprop, y, usrWsp, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        Conv3dDx<
            DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
            Convolution3DBackprop::B2Condition::BASEK_GE_HKWK>
            op;
        op.Init(filter, out_backprop, y, usrWsp, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        Conv3dDx<
            DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
            Convolution3DBackprop::B2Condition::HKWK_EQ_ONE>
            op;
        op.Init(filter, out_backprop, y, usrWsp, &tilingData);
        op.Process();
    }
    if (TILING_KEY_IS(100)) {
        Conv3dDxBasicBlockSplitMN<
            DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
            Convolution3DBackprop::B2Condition::BASEK_LT_HKWK>
            op;
        op.Init(filter, out_backprop, y, usrWsp, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(101)) {
        Conv3dDxBasicBlockSplitMN<
            DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
            Convolution3DBackprop::B2Condition::BASEK_GE_HKWK>
            op;
        op.Init(filter, out_backprop, y, usrWsp, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(102)) {
        Conv3dDxBasicBlockSplitMN<
            DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y,
            Convolution3DBackprop::B2Condition::HKWK_EQ_ONE>
            op;
        op.Init(filter, out_backprop, y, usrWsp, &tilingData);
        op.Process();
    }
#endif
}