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
 * \brief RepeatInterleave SIMT(非连续视图输入) tiling 模板: 继承 RepeatInterleaveBaseTiling,
 *        与 Norm 模板兄弟并列注册, 由 tiling 注册表按优先级选取(Simt 优先, 未命中落回 Norm)
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
// SIMT 非连续视图路径 tiling(key 301/302)
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY = 301;
// 主拷贝索引升宽实例(输出元素总数或 x 视图跨度 > INT32_MAX 时), 与 301 共用 tiling 结构
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 = 302;

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataSimt)
// 字段统一 int64(与 Norm 结构体同风格): R/M/totalOutSize/workspace 偏移/strides 可超 int32,
// 小值字段(核数/线程数/rank/axis/标志位)同宽直传免转换
// cumSum* 与 mergedDims: 前缀和相位消费(kernel 侧 CumSumExclusive 直接读该组字段),
// 仅在 tensor repeats(非标量)时有效; mergedDims[1] = repeatAxisSize 为 coreSum 的 workspace 元素偏移
TILING_DATA_FIELD_DEF(int64_t, cumSumCoreNum);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreTailUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreTailUbFactors);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_MERGED_DIM_LENGTH, mergedDims);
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
TILING_DATA_FIELD_DEF(int64_t, srcRowTabOffset);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, outStrides);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, xStrides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_301, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_302, RepeatInterleaveTilingKernelDataSimt)

class RepeatInterleaveTilingKernelSimt : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelSimt(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelSimt() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    bool IsStrideContiguous();
    void CalcOutStrides();
    void CalcUseInt64();
    void DumpSimtTilingInfo();

private:
    bool useInt64_{false};
    int64_t outStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t totalOutSize_{0};
    int64_t formerCoreOutNum_{0};
    int64_t tailCoreOutNum_{0};
    int64_t threadNum_{0};
    int64_t isRepeatScalar_{0};
    int64_t prefixInUb_{0};
    int64_t srcRowTabOffset_{0};
};
} // namespace optiling
#endif
