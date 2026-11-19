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
// SIMT 非连续视图路径 tiling key: bit0=int64 宽度, bit1=UB 路由(标量 repeats 无前缀和, 归入 UB 档,
// apt 侧两类都免前缀和前置相位; 宽度与路由均为编译期信息, kernel 按 key 实例化)
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY = 301;          // int32 + GM(前缀和 apt 侧完成)
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 = 302;    // int64 + GM
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB = 303;       // int32 + UB(本核扫描)/标量
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB_INT64 = 304; // int64 + UB/标量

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
TILING_DATA_FIELD_DEF(int64_t, repeatsCount);
TILING_DATA_FIELD_DEF(int64_t, srcRowTabOffset);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, outStrides);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, xStrides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_301, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_302, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_303, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_304, RepeatInterleaveTilingKernelDataSimt)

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
    void CalcOutStrides();
    void CalcUseInt64();
    bool BuildMergedView();
    void UseOriginalView();
    void DumpSimtTilingInfo();

private:
    bool useInt64_{false};
    int64_t outStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t totalOutSize_{0};
    int64_t formerCoreOutNum_{0};
    int64_t tailCoreOutNum_{0};
    int64_t threadNum_{0};
    int64_t isRepeatScalar_{0};
    int64_t repeatsCount_{-1};
    int64_t prefixInUb_{0};
    int64_t maxPrefixByUb_{0};
    int64_t maxPrefixInUb_{0};
    int64_t srcRowTabOffset_{0};
    // 连续轴合并后的内部表示；UseOriginalView() 时退化为原始视图
    int64_t simtRank_{0};
    int64_t simtAxis_{0};
    int64_t simtXStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t simtOutStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    // 原始 repeat 轴信息，合并前保存，供 workspace/table/tiling data 使用
    int64_t repeatAxisSize_{0};
    int64_t totalRepeatSum_{0};
};
} // namespace optiling
#endif
