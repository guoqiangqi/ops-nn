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
 * \file entend_conv_transpose_tiling.h
 * \brief
 */
#ifndef EXTEND_CONV_TRANSPOSE_TILING_ADVANCE_H
#define EXTEND_CONV_TRANSPOSE_TILING_ADVANCE_H

#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_fullLoad_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_fullLoad_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.h"
// Conv3DBackpropInputV2 已回退到 tr51，tr51 不含 small kernel tiling 基类（Conv3DDXV2SmallKernelTiling），
// 故 ExtendConvTranspose 暂不注册 small kernel 模板，避免引用被回退删除的头文件。
// #include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_kernel_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_shape_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

class ExtendConvTransposeTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit ExtendConvTransposeTiling(gert::TilingContext* context) : Conv3DDXV2InnerProductTiling(context)
    {
        Reset();
        opType_ = optiling::OpTypeV2::kExtendConvTranspose;
    }
    ~ExtendConvTransposeTiling() override = default;
};

// ExtendConvTransposeSmallKernelTiling 已移除：tr51 回退后 Conv3DDXV2SmallKernelTiling 基类不存在。
// 精度验证期间不注册 small kernel 模板，其余 5 个模板（优先级 97-102）基类均保留。

class ExtendConvTransposeSmallShapeTiling : public Conv3DDXV2SmallShapeTiling {
public:
    explicit ExtendConvTransposeSmallShapeTiling(gert::TilingContext* context) : Conv3DDXV2SmallShapeTiling(context)
    {
        Reset();
        opType_ = optiling::OpTypeV2::kExtendConvTranspose;
    }
    ~ExtendConvTransposeSmallShapeTiling() override = default;
};

class ExtendConvTransposeFullLoadTiling : public Conv3DDXV2FullLoadTiling {
public:
    explicit ExtendConvTransposeFullLoadTiling(gert::TilingContext* context) : Conv3DDXV2FullLoadTiling(context)
    {
        Reset();
        opType_ = optiling::OpTypeV2::kExtendConvTranspose;
    }
    ~ExtendConvTransposeFullLoadTiling() override = default;
};

class ExtendConvTransposeInnerProductTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit ExtendConvTransposeInnerProductTiling(gert::TilingContext* context) : Conv3DDXV2InnerProductTiling(context)
    {
        Reset();
        opType_ = optiling::OpTypeV2::kExtendConvTranspose;
    }
    ~ExtendConvTransposeInnerProductTiling() override = default;
};

class ExtendConvTransposeKernelSplitTiling : public Conv3DDXV2KernelSplitTiling {
public:
    explicit ExtendConvTransposeKernelSplitTiling(gert::TilingContext* context) : Conv3DDXV2KernelSplitTiling(context)
    {
        Reset();
        opType_ = optiling::OpTypeV2::kExtendConvTranspose;
    }
    ~ExtendConvTransposeKernelSplitTiling() override = default;
};

class ExtendConvTransposeKernelSplitFullLoadTiling : public Conv3DDXV2KernelSplitFullLoadTiling {
public:
    explicit ExtendConvTransposeKernelSplitFullLoadTiling(gert::TilingContext* context)
        : Conv3DDXV2KernelSplitFullLoadTiling(context)
    {
        Reset();
        opType_ = optiling::OpTypeV2::kExtendConvTranspose;
    }
    ~ExtendConvTransposeKernelSplitFullLoadTiling() override = default;
};

} // namespace Conv
} // namespace NN
} // namespace Ops
#endif // EXTEND_CONV_TRANSPOSE_TILING_ADVANCE_H
