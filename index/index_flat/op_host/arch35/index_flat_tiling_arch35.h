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
* \file index_flat_tiling_arch35.h
* \brief IndexFlat tiling file
*/
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_FLAT_TILING_ARCH35_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_FLAT_TILING_ARCH35_H

#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"
#include "util/math_util.h"
#include "index_flat_base_tiling.h"

namespace optiling {
constexpr int16_t COMBINE_AXIS = 3;

class IndexFlatTiling : public TilingBaseClass
{
public:
    explicit IndexFlatTiling(gert::TilingContext* context) : TilingBaseClass(context)
    {
    }

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus CheckInputDtype();
    void CombineShape(const gert::Shape& dataShape, const gert::Shape& indicesShape);
    void DoIndexFlatTiling();
    void SetTilingData();
    void LogTilingResult();
    void DoBlockTiling();
    void DoUbTiling();

public:
    int64_t rank_ = 0;
    int64_t dim_ = 0;
    int64_t indicesSize_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t ubSize_ = 0;
    int64_t varCombineShape_[COMBINE_AXIS] = {1, 1, 1};
    int64_t indicesCombineShape_[COMBINE_AXIS] = {1, 1, 1};
    int64_t perCoreHandleNums_ = 0;
    int64_t usedCoreNums_ = 0;
    int64_t tailCoreHandleNums_ = 0;
    int64_t indicesUbFactor_ = 0;
    int64_t indicesTailUbFactor_ = 0;
    int64_t indicesUbLoop_ = 0;
    int64_t indicesTailCoreLoop_ = 0;
    int64_t indicesTailCoreTailLoopSize_ = 0;

};
}  // namespace optiling
#endif  // OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_FLAT_TILING_ARCH35_H