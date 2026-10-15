/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ar_reduce_common_tiling.h
 * \brief group_norm_grad NC->C AR reduce 公共 tiling（stage4 提取件）
 * 从 GroupNormGradRegBaseMixTiling::Stage2Tiling() 的 mode1 部分提取打包，
 * 仅作为新增件供 c_per_g 模板使用，不改变原有模板代码。
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_AR_REDUCE_COMMON_TILING_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_AR_REDUCE_COMMON_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// stage4（NC reduce成C）tilingdata：字段由原 stage2Mode1 相关字段改名 stage2->stage4 打包而来
// 输入workspace布局为 [reduceNCnt][C] 的 fp32 数据，沿N轴AR reduce得到 [C] 输出
BEGIN_TILING_DATA_DEF(ar_reduce_common)
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_factor);            // 单次UB处理的C数量(已对齐)
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_block_factor);      // 主核处理的C数量
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_tail_block_factor); // 尾核处理的C数量
TILING_DATA_FIELD_DEF(uint32_t, stage4_core_used);           // stage4使用的核数
TILING_DATA_FIELD_DEF(int32_t, stage4_reduce_n_cnt);         // reduce的N数量(workspace行数)
TILING_DATA_FIELD_DEF(int32_t, stage4_binary_add_quotient);  // N>8时的二分折叠前半长度
TILING_DATA_FIELD_DEF(int32_t, stage4_binary_add_k);         // N>8时的二分折叠层数
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ar_reduce_commonOp, ar_reduce_common)

// NCreduceTiling 入参：由调用方（各模板tiling）从公共参数中组装
struct ArReduceCommonParam {
    int64_t c = 0;            // 输出C长度
    int64_t reduceNCnt = 0;   // reduce的N长度（workspace行数）
    uint32_t elemSize = 4;    // 输出dtype字节数(fp32=4, b16=2)
    uint32_t ubSizePlatForm = 0;
    uint32_t coreNum = 0;
    uint32_t blockSize = 0;
};

// NC reduce成C 的公共tiling：计算c切分/核切分/二分折叠参数，写入ar_reduce_common
// 提取自 GroupNormGradRegBaseMixTiling::Stage2Tiling() mode1 路径，逻辑保持一致
inline ge::graphStatus NCreduceTiling(const ArReduceCommonParam& in, ar_reduce_common& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr uint32_t SPLIT_COUNT = 2;       // UB预算对半切（与原逻辑一致）
    constexpr uint32_t DOUBLE_BUFFER = 2;     // UB预算再对半切（与原逻辑一致）
    constexpr int64_t SCALE_COEF_EIGHT = 8;   // RA二分折叠阈值
    constexpr int64_t RA_BINARY_ADD_THRESHOLD = 8;

    if (in.c <= 0 || in.reduceNCnt <= 0 || in.coreNum == 0 || in.blockSize == 0 || in.ubSizePlatForm == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    int64_t reduceNCnt = in.reduceNCnt;
    int64_t cTotal = in.c;
    // UB可用空间：与原Stage2Tiling保持一致的预留比例
    size_t ubCanUseSize = (((in.ubSizePlatForm / SPLIT_COUNT / DOUBLE_BUFFER) / in.blockSize) * in.blockSize);
    // 每个C元素占用UB：输入(reduceNCnt+1)行fp32 + 1行fp32 + 输出elemSize字节
    auto ubSizePerC = (reduceNCnt + 1) * FLOAT_DTYPE_BYTES + FLOAT_DTYPE_BYTES + in.elemSize;
    if (reduceNCnt > SCALE_COEF_EIGHT) {
        ubSizePerC = ubSizePerC + (reduceNCnt + SCALE_COEF_EIGHT - 1) / SCALE_COEF_EIGHT * FLOAT_DTYPE_BYTES;
    }
    if (ubSizePerC <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    int64_t cFactor = static_cast<int64_t>(ubCanUseSize) / ubSizePerC;
    if (cFactor <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    // cFactor向下对齐到fp32的32B块粒度，保证kernel内行pitch不越界
    int64_t f32PerBlock = in.blockSize / FLOAT_DTYPE_BYTES;
    cFactor = cFactor / f32PerBlock * f32PerBlock;
    if (cFactor <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    // 核切分：每核至少一个对齐块
    int64_t theLeastAPerCore = in.blockSize / in.elemSize;
    int64_t cBlockFactor = (cTotal + in.coreNum - 1) / in.coreNum;
    cBlockFactor = (cBlockFactor < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
    int64_t coreUsed = (cTotal + cBlockFactor - 1) / cBlockFactor;
    int64_t cTailBlockFactor = cTotal - cBlockFactor * (coreUsed - 1);

    out.set_stage4_c_factor(static_cast<uint32_t>(cFactor));
    out.set_stage4_c_block_factor(static_cast<uint32_t>(cBlockFactor));
    out.set_stage4_c_tail_block_factor(static_cast<uint32_t>(cTailBlockFactor));
    out.set_stage4_core_used(static_cast<uint32_t>(coreUsed));
    out.set_stage4_reduce_n_cnt(static_cast<int32_t>(reduceNCnt));
    // 二分折叠参数（reduceNCnt<=8时kernel走逐行累加路径，不使用该参数）
    out.set_stage4_binary_add_quotient(0);
    out.set_stage4_binary_add_k(0);
    if (reduceNCnt > RA_BINARY_ADD_THRESHOLD) {
        int64_t binaryAddQuotient = RA_BINARY_ADD_THRESHOLD;
        while (binaryAddQuotient < reduceNCnt) {
            binaryAddQuotient *= SPLIT_COUNT;
        }
        binaryAddQuotient /= SPLIT_COUNT;
        int64_t binaryAddNum = binaryAddQuotient / RA_BINARY_ADD_THRESHOLD;
        int64_t binaryAddK = 0;
        int64_t curBinaryAddNum = 1;
        while (curBinaryAddNum < binaryAddNum) {
            binaryAddK++;
            curBinaryAddNum *= SPLIT_COUNT;
        }
        out.set_stage4_binary_add_quotient(static_cast<int32_t>(binaryAddQuotient));
        out.set_stage4_binary_add_k(static_cast<int32_t>(binaryAddK));
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif // OPS_NN_NORM_GROUP_NORM_GRAD_AR_REDUCE_COMMON_TILING_H
