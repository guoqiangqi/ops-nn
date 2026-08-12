/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool1d_tiling_data.h
 * \brief tiling data struct for avg_pool1d (MDE §3.1)
 */

#ifndef AVG_POOL1D_TILING_DATA_H
#define AVG_POOL1D_TILING_DATA_H

// AvgPool1dTilingData: Tiling 数据结构。
// Tiling 是 AscendC 算子的核心概念：Host 端（CPU）在编译/运行时计算出的
// 切分参数，通过此结构体传递给 Device 端（AICore）的 kernel。
// kernel 读取这些参数来决定如何并行处理数据（用多少核、每次处理多少元素等）。
//
// 字段顺序和类型必须与 op_host/arch35/avg_pool1d_tiling.cpp 中的 SetTilingData
// 写入顺序严格一致，否则 kernel 读取的数据会错位。
struct AvgPool1dTilingData {
    // needCoreNum: 实际使用的 AICore 核数。
    // 由 Host 端根据数据量大小决定（小数据可能只用 1 核，大数据用全部核）。
    // kernel 中用于 SetBlockDim(needCoreNum) 设置核数。
    int32_t needCoreNum = 0;
    // totalOutputElements: 输出张量的总元素数 = N * C * L_out。
    // 用于 Grid-Stride 循环，决定每个核处理多少输出元素。
    int64_t totalOutputElements = 0;
    // L: 输入张量最后一维（池化维度）的长度。
    // kernel 读取输入时需要知道原始数据长度，以正确处理 padding 边界。
    int64_t L = 0;
    // L_out: 输出张量最后一维的长度（池化后的长度）。
    // 由 Host 端按 SE §5.2 公式计算，kernel 直接使用，无需重复计算。
    int64_t L_out = 0;
    // ksize: 池化窗口大小（窗口覆盖的元素数）。
    int32_t ksize = 0;
    // strides: 滑动步长（窗口每次移动的元素数）。
    int32_t strides = 0;
    // pad_left / pad_right: 左右 padding 大小。
    // kernel 需要知道 padding 信息以正确计算每个窗口的分母（尤其 count_include_pad=False 时）。
    int32_t pad_left = 0;
    int32_t pad_right = 0;
    // count_include_pad: 是否将 padding 元素计入平均值分母。
    // 0 = false（不含 padding），1 = true（含 padding）。
    // 注意：SIMT VF（向量函数）参数不支持 bool 类型，因此用 int32_t 替代。
    int32_t count_include_pad = 0;
};

#endif  // AVG_POOL1D_TILING_DATA_H
