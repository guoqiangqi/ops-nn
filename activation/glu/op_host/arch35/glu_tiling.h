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
 * \file glu_tiling.h
 * \brief GLU算子Tiling数据结构定义
 */
#ifndef GLU_TILING_H_
#define GLU_TILING_H_

#include <cstdint>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
// 迭代一：使用标准C++ struct定义TilingData（不使用废弃的BEGIN_TILING_DATA_DEF宏）
struct GluTilingData {
    uint64_t totalLength = 0;      // 总数据长度（输出张量的元素个数）
    uint32_t tileLength = 0;       // 单次处理长度（每个 block 处理的元素个数）
    int32_t dim = 0;               // 拆分维度
    uint32_t splitOffset = 0;      // a 和 b 部分在 dim 维度上的偏移量（N/2）
    uint32_t aOffset = 0;          // a 部分在 GM 中的起始偏移（字节）
    uint32_t bOffset = 0;          // b 部分在 GM 中的起始偏移（字节）
    uint32_t outerStride = 0;      // dim 维度外部的步长（字节）
    uint32_t innerStride = 0;      // dim 维度内部的步长（字节）
    uint32_t dataTypeSize = 0;     // 数据类型大小（字节）
};

// 迭代二：TilingKey定义（支持FP16 + FP32 + BF16）
enum class GluTilingKey : int32_t {
    TILINGKEY_FP16 = 1,      // FP16数据类型
    TILINGKEY_FP32 = 2,      // FP32数据类型（迭代二新增）
    TILINGKEY_BF16 = 3,      // BF16数据类型（迭代二新增）
};

// CompileInfo结构
struct GluCompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
};

} // namespace optiling
#endif // GLU_TILING_H_
