/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file conv3d_backprop_input_v2_arch35.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_ARCH_35_H
#define CONV3D_BACKPROP_INPUT_V2_ARCH_35_H
#include "./arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h"
#include "./arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_init_output.h"
#include "./arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h"
#include "./arch35/conv3d_backprop_input_v2/conv3d_dx_kernel_split_block.h"
#include "./arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_vec_transpose.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void conv3d_backprop_input_v2_arch35(GM_ADDR input_size, GM_ADDR filter, GM_ADDR out_backprop,
                                                               GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling)
{
    if (workSpace == nullptr) {
        return;
    }

    GM_ADDR usrWsp = GetUserWorkspace(workSpace);
    if (usrWsp == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData, tilingData, tiling);

#if defined(__DAV_C310__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    TILING_KEY_IS(2);
    TILING_KEY_IS(102);
    TILING_KEY_IS(1001);
    TILING_KEY_IS(1002);
    TILING_KEY_IS(1003);
    TILING_KEY_IS(11000);
    TILING_KEY_IS(1012);
    TILING_KEY_IS(1022);
    TILING_KEY_IS(21001);
    TILING_KEY_IS(21002);
    TILING_KEY_IS(31001);
    TILING_KEY_IS(31002);

    if (tilingData.conv3DDxTiling.initOutputFlag == static_cast<int32_t>(InitOutputFlag::L0_INIT)) {
        Conv3dDxInitOutput<DTYPE_Y> opInitOutput;
        opInitOutput.Init(y, &tilingData);
        opInitOutput.Process();
        opInitOutput.Destroy();
    }

    if ASCEND_IS_AIV {
        if (tilingData.conv3DDxTiling.enableVecTrans) {
            // VecTranspose
            DxVecTranspose::Conv3dDxVecTranspose<DTYPE_FILTER> opVecTranspose;
            opVecTranspose.Init(filter, workSpace, &tilingData);
            opVecTranspose.Process();
            opVecTranspose.Destroy();
        }
    }

#if TILING_KEY_VAR == 2UL
    Conv3dDx<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
                Convolution3DBackprop::B2Condition::REVERSE_ONLY>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 102UL
    Conv3dDx<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
                Convolution3DBackprop::B2Condition::REVERSE_ONLY, Convolution3DBackprop::KernelSplitMode::NO_SPLIT_KERNEL,
                Convolution3DBackprop::GroupMode::GROUP_MODE_ENLARGE>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 1001UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::TRANSPOSE_AND_REVERSE>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 1002UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::REVERSE_ONLY>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 1003UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::TRANSPOSE_ONLY>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 11000UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::NO_TRANSPOSE_NO_REVERSE, Convolution3DBackprop::KernelSplitMode::NO_SPLIT_KERNEL,
            Convolution3DBackprop::GroupMode::GROUP_MODE_ORIGIN, Convolution3DBackprop::B1Condition::LOAD_ORIGIN, true>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 1012UL
    Conv3dDxKsBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::REVERSE_ONLY, Convolution3DBackprop::KernelSplitMode::SPLIT_KERNEL_HW>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 1022UL
    Conv3dDxKsBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::REVERSE_ONLY, Convolution3DBackprop::KernelSplitMode::SPLIT_KERNEL_H>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 21001UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::TRANSPOSE_AND_REVERSE, Convolution3DBackprop::KernelSplitMode::NO_SPLIT_KERNEL,
            Convolution3DBackprop::GroupMode::GROUP_MODE_ORIGIN, Convolution3DBackprop::B1Condition::LOAD_NO_HK>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 21002UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::REVERSE_ONLY, Convolution3DBackprop::KernelSplitMode::NO_SPLIT_KERNEL,
            Convolution3DBackprop::GroupMode::GROUP_MODE_ORIGIN, Convolution3DBackprop::B1Condition::LOAD_NO_HK>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 31001UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::TRANSPOSE_AND_REVERSE, Convolution3DBackprop::KernelSplitMode::NO_SPLIT_KERNEL,
            Convolution3DBackprop::GroupMode::GROUP_MODE_ORIGIN, Convolution3DBackprop::B1Condition::LOAD_NO_HWK>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#elif TILING_KEY_VAR == 31002UL
    Conv3dDxOswBlock<DTYPE_FILTER, FORMAT_FILTER, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP, DTYPE_Y, FORMAT_Y, DTYPE_BIAS, FORMAT_BIAS,
            Convolution3DBackprop::B2Condition::REVERSE_ONLY, Convolution3DBackprop::KernelSplitMode::NO_SPLIT_KERNEL,
            Convolution3DBackprop::GroupMode::GROUP_MODE_ORIGIN, Convolution3DBackprop::B1Condition::LOAD_NO_HWK>
        op;
    op.Init(filter, out_backprop, y, usrWsp, &tilingData);
    op.Process();
#endif
}
#endif  // CONV3D_BACKPROP_INPUT_V2_310_H