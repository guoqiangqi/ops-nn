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
 * \file conv_backprop_input_context_utils.h
 * \brief
 */
#ifndef CONV_BACKPROP_INPUT_CONTEXT_UTILS_H
#define CONV_BACKPROP_INPUT_CONTEXT_UTILS_H

#include "exe_graph/runtime/tiling_context.h"
#include "common/op_host/op_tiling/tbe_tiling_api.h"

using namespace optiling;

namespace Ops {
namespace NN {
namespace Conv {

struct Conv3dBpInputV2RunInfo {
    // Batch and group related
    int32_t batch_n;           // Batch size
    int32_t real_g;            // Number of groups

    // Input dimensions (dedx)
    int32_t dedx_d;            // Input depth
    int32_t dedx_cin;         // Input channels per group
    int32_t dedx_cin1;         // Input channels per group
    int32_t dedx_cin1_g;       // Input channels per group (grouped)
    int32_t dedx_h;            // Input height
    int32_t dedx_w;            // Input width

    // Output dimensions (dedy)
    int32_t dedy_d;            // Output depth
    int32_t dedy_cout;        // Output channels per group
    int32_t dedy_cout1;        // Output channels per group
    int32_t dedy_cout1_g;      // Output channels per group (grouped)
    int32_t dedy_h;            // Output height
    int32_t dedy_w;            // Output width

    // Kernel dimensions
    int32_t kernel_d;          // Kernel depth
    int32_t kernel_h;          // Kernel height
    int32_t kernel_w;          // Kernel width

    // Strides
    int32_t stride_d;          // Stride depth
    int32_t stride_h;          // Stride height
    int32_t stride_w;          // Stride width

    // Padding
    int32_t pad_h;             // Padding height
    int32_t pad_t;             // Padding top
    int32_t pad_u;             // Padding up
    int32_t pad_d;             // Padding down
    int32_t pad_l;             // Padding left
    int32_t pad_r;             // Padding right

    // Dilation
    int32_t dilation_d;        // Dilation depth
    int32_t dilation_h;        // Dilation height
    int32_t dilation_w;        // Dilation width

    // Backprop padding
    int32_t backprop_pad_h;    // Backprop padding height
    int32_t backprop_pad_t;    // Backprop padding top
    int32_t backprop_pad_u;    // Backprop padding up
    int32_t backprop_pad_d;    // Backprop padding down
    int32_t backprop_pad_l;    // Backprop padding left
    int32_t backprop_pad_r;    // Backprop padding right

    // Other flags
    int32_t hf32_flag;         // Flag for FP32 handling
    int32_t a_dtype_bytes = 2;
    int32_t b_dtype_bytes = 2;
    int32_t c_dtype_bytes = 2;
    int32_t initOutputFlag = 0;
};

bool SetRunInfoToV2(gert::TilingContext* context, Conv3dBpInputV2RunInfo& runInfoV2, optiling::OpTypeV2 opTypeTbe);
} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV_BACKPROP_INPUT_CONTEXT_UTILS_H