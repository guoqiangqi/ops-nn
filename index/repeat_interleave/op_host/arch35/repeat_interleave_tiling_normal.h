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
 * \file repeat_interleave_tiling_normal.h
 * \brief
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NORMAL_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NORMAL_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataNorm)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, eachCoreBatchCount);
TILING_DATA_FIELD_DEF(int64_t, tailCoreBatchCount);
TILING_DATA_FIELD_DEF(int64_t, isSplitCP);
TILING_DATA_FIELD_DEF(int64_t, normalCP);
TILING_DATA_FIELD_DEF(int64_t, tailCP);
TILING_DATA_FIELD_DEF(int64_t, cpSlice);
TILING_DATA_FIELD_DEF(int64_t, ubFactor);
TILING_DATA_FIELD_DEF(int64_t, repeatsCount);
TILING_DATA_FIELD_DEF(int64_t, totalRepeatSum);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_MERGED_DIM_LENGTH, mergedDims);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave, RepeatInterleaveTilingKernelDataNorm)

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataSmall)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, eachCoreBatchCount);
TILING_DATA_FIELD_DEF(int64_t, tailCoreBatchCount);
TILING_DATA_FIELD_DEF(int64_t, normalRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, tailRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, repeatsSlice);
TILING_DATA_FIELD_DEF(int64_t, ubFactor);
TILING_DATA_FIELD_DEF(int64_t, totalRepeatSum);
TILING_DATA_FIELD_DEF(int64_t, averageRepeatTime);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_MERGED_DIM_LENGTH, mergedDims);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_201, RepeatInterleaveTilingKernelDataSmall)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_202, RepeatInterleaveTilingKernelDataSmall)

// SIMT 非连续视图路径 tiling(key 301/302), 流程嵌入 Norm tiling 各阶段, 由 isSimt_ 分支
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY = 301;
// 主拷贝索引升宽实例(输出元素总数或 x 视图跨度 > INT32_MAX 时), 与 301 共用 tiling 结构
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 = 302;

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataSimt)
// 小值字段 uint32(值域 ≤ INT32_MAX 由 tiling 门控保证): kernel 侧免窄化 cast;
// former/tailCoreOutNum/totalOutSize(key 302 可超 int32)、workspace 偏移与 strides(视图跨度
// 可超 int32)保持 int64
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, formerCoreOutNum);
TILING_DATA_FIELD_DEF(int64_t, tailCoreOutNum);
TILING_DATA_FIELD_DEF(uint32_t, threadNum);
TILING_DATA_FIELD_DEF(uint32_t, rank);
TILING_DATA_FIELD_DEF(uint32_t, axis);
TILING_DATA_FIELD_DEF(uint32_t, repeatAxisSize);
TILING_DATA_FIELD_DEF(uint32_t, totalRepeatSum);
TILING_DATA_FIELD_DEF(int64_t, totalOutSize);
TILING_DATA_FIELD_DEF(uint32_t, isRepeatScalar);
TILING_DATA_FIELD_DEF(uint32_t, prefixInUb);
TILING_DATA_FIELD_DEF(uint32_t, ubPrefixN);
TILING_DATA_FIELD_DEF(uint32_t, prefixTileNum);
TILING_DATA_FIELD_DEF(int64_t, prefixOffset);
TILING_DATA_FIELD_DEF(int64_t, coreSumOffset);
TILING_DATA_FIELD_DEF(int64_t, srcRowTabOffset);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, outStrides);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM, xStrides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_301, RepeatInterleaveTilingKernelDataSimt)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_302, RepeatInterleaveTilingKernelDataSimt)

class RepeatInterleaveTilingKernelNorm : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelNorm(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelNorm() override {}

protected:
    int64_t eachCoreBatchCount_{0};
    int64_t tailCoreBatchCount_{0};
    int64_t normalCP_{0};
    int64_t tailCP_{0};
    int64_t cpSlice_{0};
    int64_t ubFactor_{0};
    int64_t repeatsCount_{-1};
    int64_t isSplitCP_{0};
    int64_t totalRepeatSum_{0};
    bool isSplitShape_{false};
    int64_t normalRepeatsCount_{0};
    int64_t tailRepeatsCount_{0};
    int64_t repeatsSlice_{0};
    int64_t usedCoreNumBefore_{0};
    int64_t averageRepeatTime_{0};
    int64_t isUseInt64_{0};
    RepeatInterleaveTilingKernelDataNorm kernelTilingData_;
    RepeatInterleaveTilingKernelDataSmall kernelTilingDataSmall_;

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;
    void SplitCP();
    void GetUbFactor();
    void UseInt64();
    void SplitRepeatsShape();

private:
    // ---- SIMT 非连续路径(嵌入公共流程的分支逻辑, 实现单放 repeat_interleave_tiling_simt.cpp) ----
    bool IsStrideContiguous();
    void FillSimtDenseStrides();
    ge::graphStatus DoSimtOpTiling();
    void CalcSimtOutStrides();
    void CalcSimtMainCopyPartition();
    void CalcSimtPrefixTile();
    void CalcSimtSmallMPartition();
    int64_t CalcSimtWorkspaceUserSize();
    ge::graphStatus PostSimtTiling();
    void DumpSimtTilingInfo();

private:
    bool isSimt_{false};
    bool useInt64Idx_{false};
    int64_t outStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t totalOutSize_{0};
    int64_t formerCoreOutNum_{0};
    int64_t tailCoreOutNum_{0};
    int64_t threadNum_{0};
    int64_t isRepeatScalar_{0};
    int64_t prefixInUb_{0};
    int64_t ubPrefixN_{0};
    int64_t prefixTileNum_{0};
    int64_t prefixOffset_{0};
    int64_t coreSumOffset_{0};
    int64_t srcRowTabOffset_{0};
};
} // namespace optiling
#endif
