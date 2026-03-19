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
 * \file index_put_v2_simd_tiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_PUT_V2_SIMD_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_PUT_V2_SIMD_TILING_H

#include <array>
#include <cstdint>
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_base.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "util/platform_util.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
constexpr size_t MAX_DIM_NUM = 8;

struct IndexPutV2SimdCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class IndexPutV2SimdTiling : public TilingBaseClass {
public:
    explicit IndexPutV2SimdTiling(gert::TilingContext* context)
        : TilingBaseClass(context), opName_(context->GetNodeName())
    {}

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

    ge::graphStatus SetTilingData();
    bool CheckInputDtype();
    void DoUBTiling();
    bool IsContinuous(int64_t* indexedSizes, int64_t indexedSizesNum);
    std::set<int64_t> ListFactors(int64_t usedCoreNum);
    void AutoTilingRowCol(int64_t& blockNumInRow, int64_t& blockNumInCol, int64_t usedCoreNum, int64_t rowTotalNum, int64_t colTotalNum);
    void GenIndexSimdTilingKey();

private:
    const std::string opName_ = "IndexPutV2";
    ge::DataType valueType;
    ge::DataType indicesType;
    uint64_t valueTypeSize = 0;
    uint64_t indicesTypeSize = 0;
    uint64_t ubSize_ = 0;   // 可用ub
    uint64_t totalCoreNum_ = 0;  // 平台核数
    uint64_t needCoreNum_ = 0;  // 所需核数
    uint64_t tmp_buf = 0;
    uint64_t inputLength_ = 0;  // 输入shape长度
    uint64_t valueLength_ = 0;  // value长度
    uint64_t inputDimNum_ = 0;  // 输入x的维度数
    uint64_t indexedDimNum_ = 0;    // 索引轴个数
    uint64_t nonIndexedDimNum_ = 0; // 非索引轴个数
    uint64_t indexedSizesNum_ = 0;  // 第三个输入index_size的维度数
    uint64_t accumulateMode_ = 0;   // 累加标志位
    uint64_t inputShapes_[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // 输出的每个维度
    uint64_t indexedStrides_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t indexedLength_ = 0;      // 索引轴所有维度乘积
    int64_t nonIndexedLength_ = 0; // 非索引轴所有维度乘积
    int64_t indexedSizes_[MAX_DIM_NUM] = {0};    // 获取runtime param
    int64_t nonIndexDims_[MAX_DIM_NUM] = {0};   // 获取非索引轴的维度
    int64_t normalCoreRowsNum_ = 0; // 核间切分每个block在行方向需要处理的元素个数
    int64_t normalCoreColsNum_ = 0; // 核间切分每个block在列方向需要处理的元素个数
    uint64_t tailCoreRowsNum_ = 0;  // 行方向尾块
    uint64_t tailCoreColsNum_ = 0;  // 列方向尾块
    int64_t blockNumInCol_ = 0;    // 列方向块数
    int64_t blockNumInRow_ = 0;    // 行方向块
    int64_t colsFactor_ = 0;     // UB内切分每次处理列方向的元素数量
    int64_t rowsFactor_ = 0;     // UB内切分每次处理行方向的元素数量
    uint32_t tilingkey_ = 0;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_PUT_V2_SIMD_TILING_H