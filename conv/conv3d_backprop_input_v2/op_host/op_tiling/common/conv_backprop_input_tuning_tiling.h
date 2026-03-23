/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV_BACKPROP_INPUT_TUNING_TILING_H_
#define CONV_BACKPROP_INPUT_TUNING_TILING_H_

#include "register/tuning_bank_key_registry.h"
#include "register/tuning_tiling_registry.h"

namespace tuningtiling {
#pragma pack(push, 1)
struct Conv3DBackpropInputArgs {
    // Batch and group related
    int32_t batch_n;           // Batch size
    int32_t groups;

    // Input dimensions (dedx)
    int32_t dedx_d;            // Input depth
    int32_t dedx_cin;         // Input channels
    int32_t dedx_h;            // Input height
    int32_t dedx_w;            // Input width

    // Output dimensions (dedy)
    int32_t dedy_d;            // Output depth
    int32_t dedy_cout;        // Output channels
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
    int32_t a_dtype_bytes;
    int32_t b_dtype_bytes;
    int32_t c_dtype_bytes;

    ge::Format outBackpropFormat;
    ge::Format filterFormat;
    ge::Format yFormat;
};
#pragma pack(pop)

BEGIN_TUNING_TILING_DEF(Conv3DBackpropInputTunnerTiling)
TUNING_TILING_DATA_FIELD_DEF(uint64_t, al0Pbuffer);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, bl0Pbuffer);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, cl0Pbuffer);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, al1Pbuffer);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, bl1Pbuffer);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, iterateOrder);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, c0);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, c0BitsA);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, c0BitsB);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, enlarge);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, initOutputFlag);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, isBiasFullLoad);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, enableVecTrans);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, enableFullLoad);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, quantMode);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, cinG);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, coutG);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, cout1);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, cin1);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, cout1G);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, cin1G);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, backpropPadTail);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, backpropPadUp);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, backpropPadDown);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, backpropPadLeft);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, backpropPadRight);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleCoreGroup);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleCoreCout);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleCoreCin);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleCoreDin);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, baseM);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, baseK);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, baseN);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, stepM);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, stepN);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, stepKa);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, stepKb);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleIterateDk);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleCoreBatch);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, singleCoreM);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, enRelu);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, coreNum);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, kSCoutFullLoad);
TUNING_TILING_DATA_FIELD_DEF(uint64_t, kSUseWorkSpace);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, loadB2Condition);
TUNING_TILING_DATA_FIELD_DEF(uint8_t, loadB1Condition);
END_TUNING_TILING_DEF

DECLARE_SCHEMA(Conv3DBackpropInputTunnerTiling,
  FIELD(Conv3DBackpropInputTunnerTiling, al0Pbuffer),
  FIELD(Conv3DBackpropInputTunnerTiling, bl0Pbuffer), 
  FIELD(Conv3DBackpropInputTunnerTiling, cl0Pbuffer),
  FIELD(Conv3DBackpropInputTunnerTiling, al1Pbuffer),
  FIELD(Conv3DBackpropInputTunnerTiling, bl1Pbuffer),
  FIELD(Conv3DBackpropInputTunnerTiling, iterateOrder),
  FIELD(Conv3DBackpropInputTunnerTiling, c0),
  FIELD(Conv3DBackpropInputTunnerTiling, c0BitsA),
  FIELD(Conv3DBackpropInputTunnerTiling, c0BitsB),
  FIELD(Conv3DBackpropInputTunnerTiling, enlarge),
  FIELD(Conv3DBackpropInputTunnerTiling, initOutputFlag),
  FIELD(Conv3DBackpropInputTunnerTiling, isBiasFullLoad),
  FIELD(Conv3DBackpropInputTunnerTiling, enableVecTrans),
  FIELD(Conv3DBackpropInputTunnerTiling, enableFullLoad),
  FIELD(Conv3DBackpropInputTunnerTiling, quantMode),
  FIELD(Conv3DBackpropInputTunnerTiling, cinG),
  FIELD(Conv3DBackpropInputTunnerTiling, coutG),
  FIELD(Conv3DBackpropInputTunnerTiling, cout1),
  FIELD(Conv3DBackpropInputTunnerTiling, cin1),
  FIELD(Conv3DBackpropInputTunnerTiling, cout1G),
  FIELD(Conv3DBackpropInputTunnerTiling, cin1G),
  FIELD(Conv3DBackpropInputTunnerTiling, backpropPadTail),
  FIELD(Conv3DBackpropInputTunnerTiling, backpropPadUp),
  FIELD(Conv3DBackpropInputTunnerTiling, backpropPadDown),
  FIELD(Conv3DBackpropInputTunnerTiling, backpropPadLeft),
  FIELD(Conv3DBackpropInputTunnerTiling, backpropPadRight),
  FIELD(Conv3DBackpropInputTunnerTiling, singleCoreGroup),
  FIELD(Conv3DBackpropInputTunnerTiling, singleCoreCout),
  FIELD(Conv3DBackpropInputTunnerTiling, singleCoreCin),
  FIELD(Conv3DBackpropInputTunnerTiling, singleCoreDin),
  FIELD(Conv3DBackpropInputTunnerTiling, baseM),
  FIELD(Conv3DBackpropInputTunnerTiling, baseK),
  FIELD(Conv3DBackpropInputTunnerTiling, baseN),
  FIELD(Conv3DBackpropInputTunnerTiling, stepM),
  FIELD(Conv3DBackpropInputTunnerTiling, stepN),
  FIELD(Conv3DBackpropInputTunnerTiling, stepKa),
  FIELD(Conv3DBackpropInputTunnerTiling, stepKb),
  FIELD(Conv3DBackpropInputTunnerTiling, singleIterateDk),
  FIELD(Conv3DBackpropInputTunnerTiling, singleCoreBatch),
  FIELD(Conv3DBackpropInputTunnerTiling, singleCoreM),
  FIELD(Conv3DBackpropInputTunnerTiling, enRelu),
  FIELD(Conv3DBackpropInputTunnerTiling, coreNum),
  FIELD(Conv3DBackpropInputTunnerTiling, kSCoutFullLoad),
  FIELD(Conv3DBackpropInputTunnerTiling, kSUseWorkSpace),
  FIELD(Conv3DBackpropInputTunnerTiling, loadB2Condition),
  FIELD(Conv3DBackpropInputTunnerTiling, loadB1Condition));
}  // namespace tuningtiling
#endif