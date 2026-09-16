/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_tiling_simt.h
 * \brief RepeatInterleave SIMT(非连续输入) tiling: 结构定义与函数化入口声明(无 tiling 类),
 *        由 RepeatInterleaveTilingForAscendC 入口经 IsSimtNonContiguousView 前置判断后调用 DoSimtTiling
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY = 301;
// 主拷贝索引升宽实例(输出元素总数或 x 视图跨度 > INT32_MAX 时), 与 301 共用 tiling 结构
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 = 302;

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataSimt)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, formerCoreOutNum);
TILING_DATA_FIELD_DEF(int64_t, tailCoreOutNum);
TILING_DATA_FIELD_DEF(int64_t, threadNum);
TILING_DATA_FIELD_DEF(int64_t, rank);
TILING_DATA_FIELD_DEF(int64_t, axis);
TILING_DATA_FIELD_DEF(int64_t, repeatAxisSize);
TILING_DATA_FIELD_DEF(int64_t, totalRepeatSum);
TILING_DATA_FIELD_DEF(int64_t, totalOutSize);
TILING_DATA_FIELD_DEF(int64_t, isRepeatScalar);
TILING_DATA_FIELD_DEF(int64_t, prefixInUb);
TILING_DATA_FIELD_DEF(int64_t, ubPrefixN);
TILING_DATA_FIELD_DEF(int64_t, scanChunkTotal);
TILING_DATA_FIELD_DEF(int64_t, scanChunkRows);
TILING_DATA_FIELD_DEF(int64_t, prefixOffset);
TILING_DATA_FIELD_DEF(int64_t, rowMapOffset);
TILING_DATA_FIELD_DEF(int64_t, partialsOffset);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, outStrides);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, xStrides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_301, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_302, RepeatInterleaveTilingKernelDataSimt)

// 轻量前置判断: 输入为视图且 stride 非连续且 rank ∈ [1,4] 时走 SIMT tiling(不解析不校验)
bool IsSimtNonContiguousView(gert::TilingContext* context);
// SIMT tiling 全流程(解析/校验/分块计算/workspace/下发), 在前置判断通过后由 tiling 入口调用
ge::graphStatus DoSimtTiling(gert::TilingContext* context);
} // namespace optiling
#endif
