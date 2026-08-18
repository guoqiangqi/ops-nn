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
 * \file npu_alloc_float_status.h
 * \brief NPUAllocFloatStatus SIMT kernel: Scalar SetValue 零值写入 GM
 *
 * 设计决策（单核无 VF、SetValue 黑名单例外理由、DCache 一致性处理）
 * 详见 MDE 文档 §1.1/§1.2/§5.1/§8.1。
 */

#ifndef NPU_ALLOC_FLOAT_STATUS_H
#define NPU_ALLOC_FLOAT_STATUS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "npu_alloc_float_status_tiling_data.h"
#include "npu_alloc_float_status_tiling_key.h"

namespace NsNPUAllocFloatStatus {

using namespace AscendC;

// 固定输出 8 个 float32 元素（MDE §5.1）
static constexpr int32_t ALLOC_ELEMENT_COUNT = 8;

// Process: Scalar SetValue 零值写入 GM（MDE §5.1）
template <typename T>
__aicore__ inline void Process(GM_ADDR data)
{
    // 获取输出 GM 地址并创建 GlobalTensor
    __gm__ T* dataGm = (__gm__ T*)data;
    GlobalTensor<T> dataGmTensor;
    dataGmTensor.SetGlobalBuffer(dataGm, ALLOC_ELEMENT_COUNT);

    // SetValue 逐元素写零值到 GM（绕过 UB，规避 DYN/BIN 首字节污染）
    for (int32_t i = 0; i < ALLOC_ELEMENT_COUNT; i++) {
        dataGmTensor.SetValue(i, static_cast<T>(0));
    }

    // 刷新 DCache 保证 GM 数据一致性（Scalar 写 GM 后必需）
    DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(dataGmTensor);
}

} // namespace NsNPUAllocFloatStatus
#endif // NPU_ALLOC_FLOAT_STATUS_H
