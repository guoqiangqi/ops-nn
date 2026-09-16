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
 * \file repeat_interleave_tiling_base.h
 * \brief
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_BASE_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_BASE_H_

#include "log/log.h"
#include "platform/platform_info.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"

using Ops::NN::Optiling::TilingBaseClass;
namespace optiling {
constexpr uint32_t REPEAT_INTERLEAVE_MERGED_DIM_LENGTH = 3;
// SIMT 非连续路径支持的输入维度上限(视图 stride 数组容量)
constexpr int64_t REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM = 4;

// 供 Norm/Simt tiling 共用的整除与对齐工具
template <typename T1, typename T2>
inline T1 CeilDiv(T1 a, T2 b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

inline int64_t AlignUp(int64_t a, int64_t align) { return CeilDiv(a, align) * align; }

// 输入元信息(视图感知), Norm/Simt tiling 共用同一份解析
struct RepeatInterleaveInputMeta {
    gert::Shape repeatShape;
    gert::Shape inputShape; // 视图输入时为视图形状
    gert::Shape yShape;
    ge::DataType inputDtype = ge::DT_UNDEFINED;
    ge::DataType repeatDtype = ge::DT_UNDEFINED;
    int64_t axis = 0;
    bool isDefaultAxis = false;
    int64_t rank = 0;
    bool isView = false;
    int64_t xStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
};

// 解析输入 shape/attr/dtype; 形状与 dtype 校验; 均为 Norm/Simt 共用实现
ge::graphStatus ParseRepeatInterleaveInputs(gert::TilingContext* context, RepeatInterleaveInputMeta& meta);
ge::graphStatus CheckRepeatInterleaveShape(gert::TilingContext* context, const RepeatInterleaveInputMeta& meta);
ge::graphStatus CheckRepeatInterleaveDtype(gert::TilingContext* context, const RepeatInterleaveInputMeta& meta);
int64_t MergeDimExceptAxis(const gert::Shape& input, int64_t axis);

class RepeatInterleaveBaseTiling : public TilingBaseClass {
public:
    explicit RepeatInterleaveBaseTiling(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~RepeatInterleaveBaseTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void MergDimForTensor();
    void MergDimForScalar();
    void MergDim();

protected:
    int64_t totalCoreNum_{0};
    int64_t ubSize_{0};
    int64_t usedCoreNum_{0};
    int64_t rank_{0};
    bool isView_{false};
    int64_t xStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    gert::Shape repeatShape_;
    gert::Shape inputShape_;
    gert::Shape yShape_;
    ge::DataType inputDtype_;
    ge::DataType repeatDtype_;
    int64_t mergedDim_[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH] = {0};
    int64_t axis_{0};
    bool isDefaultAxis_{false};
    int64_t repeatsCount_{-1};
};
} // namespace optiling
#endif
