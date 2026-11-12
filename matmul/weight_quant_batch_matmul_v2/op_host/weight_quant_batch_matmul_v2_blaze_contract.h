/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include "graph/types.h"
#include "op_common/op_host/util/op_const_def.h"

namespace Ops {
namespace NN {
namespace WqbmmV2 {

inline constexpr bool IsDav960Arch(NpuArch arch)
{
    return arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202;
}

enum class BlazeB8Status { NOT_CANDIDATE, INVALID, VALID };

struct BlazeTensorDesc {
    bool present = false;
    ge::DataType dtype = ge::DT_UNDEFINED;
    ge::Format format = ge::FORMAT_ND;
    std::vector<int64_t> shape;
    bool shapeValid = true;
};

// Matrix shapes are logical: X=[M,K], W=[K,N], Y=[M,N].
// Scale and offset use physical shapes: [N], NN [1,N], or NT [N,1].
// ACLNN validates view strides before converting tensors for the Host.
struct BlazeB8Contract {
    bool isDav960 = false;
    bool transA = false;
    bool transB = false;
    int64_t groupSize = 0;
    int64_t innerPrecise = 0;
    BlazeTensorDesc x, weight, scale, offset, quantScale, quantOffset, bias, y;
};

struct BlazeB8Result {
    BlazeB8Status status;
    const char* reason;
};

inline bool IsBlazeB8Weight(ge::DataType dtype)
{
    return dtype == ge::DT_INT8 || dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_HIFLOAT8;
}

inline bool IsBlazeEmpty(const BlazeTensorDesc& tensor)
{
    return tensor.present && std::find(tensor.shape.begin(), tensor.shape.end(), 0) != tensor.shape.end();
}

inline bool IsBlazeVector(const BlazeTensorDesc& tensor, int64_t size, bool column)
{
    if (tensor.shape.size() == 1) {
        return tensor.shape[0] == size;
    }
    return tensor.shape.size() == 2 &&
           tensor.shape[0] == (column ? size : 1) &&
           tensor.shape[1] == (column ? 1 : size);
}

inline BlazeB8Result ClassifyBlazeB8(const BlazeB8Contract& c)
{
    constexpr BlazeB8Result legacy{BlazeB8Status::NOT_CANDIDATE, "outside DAV_9201/DAV_9202 Blaze B8 contract"};
    if (!c.isDav960 || !c.weight.present || !IsBlazeB8Weight(c.weight.dtype) ||
        c.weight.format != ge::FORMAT_ND || (c.weight.dtype == ge::DT_INT8 && c.groupSize > 0) ||
        (c.x.present && c.x.shape.size() != 2) || c.weight.shape.size() != 2 ||
        IsBlazeEmpty(c.x) || IsBlazeEmpty(c.weight) || IsBlazeEmpty(c.y) ||
        c.scale.dtype == ge::DT_UINT64 || c.scale.dtype == ge::DT_INT64 ||
        c.scale.dtype == ge::DT_FLOAT8_E8M0) {
        return legacy;
    }
    if (!c.x.present || !c.scale.present || !c.y.present) {
        return {BlazeB8Status::INVALID, "X, weight, antiquantScale and Y must be present"};
    }
    for (const auto* tensor : {&c.x, &c.weight, &c.scale, &c.offset, &c.bias, &c.y}) {
        if (tensor->present && !tensor->shapeValid) {
            return {BlazeB8Status::INVALID, "Blaze ND origin/storage shapes must agree and descriptors must be complete"};
        }
    }
    if (c.groupSize != 0 || (c.innerPrecise != 0 && c.innerPrecise != 1)) {
        return {BlazeB8Status::INVALID, "Blaze B8 requires groupSize=0 and innerPrecise in {0,1}"};
    }
    if (c.transA || c.quantScale.present || c.quantOffset.present) {
        return {BlazeB8Status::INVALID, "B8 ND requires transA=false and no output quantization parameters"};
    }
    if ((c.x.dtype != ge::DT_FLOAT16 && c.x.dtype != ge::DT_BF16) || c.y.dtype != c.x.dtype ||
        c.scale.dtype != c.x.dtype) {
        return {BlazeB8Status::INVALID, "X/Y/antiquantScale must have the same FP16 or BF16 dtype"};
    }
    for (const auto* tensor : {&c.x, &c.weight, &c.scale, &c.offset, &c.bias, &c.y}) {
        if (tensor->present && tensor->format != ge::FORMAT_ND) {
            return {BlazeB8Status::INVALID, "Blaze inputs and output must use ND format"};
        }
    }
    const int64_t m = c.x.shape[0];
    const int64_t k = c.x.shape[1];
    const int64_t n = c.weight.shape[1];
    // AS writes M/N/Ka/Kb and singleCoreK into signed 32-bit TCubeTiling fields.
    constexpr int64_t maxDim = std::numeric_limits<int32_t>::max();
    if (m <= 0 || n <= 0 || k <= 0 || m > maxDim || n > maxDim || k > maxDim ||
        c.weight.shape[0] != k || c.y.shape.size() != 2 || c.y.shape[0] != m || c.y.shape[1] != n) {
        return {BlazeB8Status::INVALID, "require positive M/N/K within dtype limits, matching K, and Y=[M,N]"};
    }
    const bool isInt8 = c.weight.dtype == ge::DT_INT8;
    const bool scalar = IsBlazeVector(c.scale, 1, false);
    if (!((isInt8 && scalar) || IsBlazeVector(c.scale, n, c.transB))) {
        return {BlazeB8Status::INVALID, "INT8 supports scalar or N-element scale; F8 requires N-element scale"};
    }
    if (c.offset.present && (!isInt8 || c.offset.dtype != c.scale.dtype || c.offset.shape != c.scale.shape)) {
        return {BlazeB8Status::INVALID, "offset is INT8-only and must match antiquantScale dtype and shape"};
    }
    if (c.bias.present) {
        const bool fp32Bias = isInt8 && c.x.dtype == ge::DT_BF16 && c.bias.dtype == ge::DT_FLOAT;
        const bool emptyBias = c.bias.shape.size() == 1 && c.bias.shape[0] == 0;
        if ((!fp32Bias && c.bias.dtype != c.x.dtype) || (!emptyBias && !IsBlazeVector(c.bias, n, false))) {
            return {BlazeB8Status::INVALID, "bias must be [0]/[N]/[1,N] with X dtype; FP32 bias requires BF16/INT8"};
        }
    }
    return {BlazeB8Status::VALID, "DAV_9201/DAV_9202 Blaze B8"};
}
} // namespace WqbmmV2
} // namespace NN
} // namespace Ops
