/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HUBER_LOSS_TILING_DATA_H_
#define HUBER_LOSS_TILING_DATA_H_
#include <cstdint>

struct HuberLossTilingData {
    uint64_t smallCoreDataNum = 0;
    uint64_t bigCoreDataNum = 0;
    uint64_t finalBigTileNum = 0;
    uint64_t finalSmallTileNum = 0;
    uint64_t tileDataNum = 0;
    uint64_t smallTailDataNum = 0;
    uint64_t bigTailDataNum = 0;
    uint64_t tailBlockNum = 0;
    uint64_t totalDataNum = 0;      // 实际元素总数
    uint64_t coreAlignElements = 1; // 核切分粒度（元素数），= 512B / elemBytes
    uint32_t blockBytes = 0;        // 平台 block bytes
    float delta = 1.0f;             // Huber 分段阈值，必须大于 0
    int32_t reduction = 1;          // 归约模式（0:none, 1:mean, 2:sum）
};

namespace huber_loss_host {

template <typename AttrsT>
inline int32_t GetReductionTypeFromAttrs(const AttrsT* attrs)
{
    // attr 顺序与 op_def 声明一致：delta(0), reduction(1)
    if (attrs == nullptr) {
        return 1;
    }
    auto iv = attrs->GetInt(1);
    if (iv == nullptr) {
        return 1;
    }
    int32_t v = static_cast<int32_t>(*iv);
    if (v < 0 || v > 2) {
        return -1;
    }
    return v;
}

template <typename AttrsT>
inline float GetDeltaFromAttrs(const AttrsT* attrs)
{
    if (attrs == nullptr) {
        return 1.0f;
    }
    auto fv = attrs->GetFloat(0);
    if (fv == nullptr) {
        return 1.0f;
    }
    float v = *fv;
    if (!(v > 0.0f)) {
        return -1.0f;
    }
    return v;
}

template <typename ContextT>
inline int32_t GetReductionTypeFromContext(const ContextT* context)
{
    if (context == nullptr) {
        return 1;
    }
    return GetReductionTypeFromAttrs(context->GetAttrs());
}

template <typename ContextT>
inline float GetDeltaFromContext(const ContextT* context)
{
    if (context == nullptr) {
        return 1.0f;
    }
    return GetDeltaFromAttrs(context->GetAttrs());
}

} // namespace huber_loss_host

#endif
