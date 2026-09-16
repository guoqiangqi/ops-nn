/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_tiling_simt.h
 * \brief RepeatInterleave SIMT(非连续输入) tiling: 结构定义与tiling类声明
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_SIMT_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY = 301;
// 主拷贝索引升宽实例(输出元素总数或 x 视图跨度 > INT32_MAX 时), 与 301 共用 tiling 结构
constexpr int64_t REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 = 302;
constexpr int64_t REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM = 4;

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

class RepeatInterleaveTilingKernelSimt : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelSimt(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelSimt() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    bool IsStrideContiguous();
    void CalcMainCopyPartition();
    void CalcScanPartition();
    void CalcSmallMPartition();
    void CalcOutStrides();

private:
    int64_t xStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t outStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    int64_t rank_{0};
    int64_t totalOutSize_{0};
    int64_t formerCoreOutNum_{0};
    int64_t tailCoreOutNum_{0};
    int64_t usedCoreNum_{0};
    int64_t threadNum_{0};
    int64_t isRepeatScalar_{0};
    int64_t prefixInUb_{0};
    int64_t ubPrefixN_{0};
    int64_t scanChunkTotal_{0};
    int64_t scanChunkRows_{0};
    int64_t prefixOffset_{0};
    int64_t rowMapOffset_{0};
    int64_t partialsOffset_{0};
    bool isView_{false};
    // 主拷贝索引宽度选择: true 时 tiling key 302(kernel CopyMain IdxT=int64)
    bool useInt64Idx_{false};
    RepeatInterleaveTilingKernelDataSimt kernelTilingData_;
};
} // namespace optiling
#endif
