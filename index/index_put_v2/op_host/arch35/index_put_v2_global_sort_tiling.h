/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_TILING_H
#define INDEX_PUT_V2_GLOBAL_SORT_TILING_H
#include "../../../index/op_host/arch35/index_tiling.h"
#include "../../../sort_lib/op_host/arch35/sort_lib_tiling.h"
#include "../../common/index_put_v2_global_sort_plan.h"

namespace optiling {
class IndexPutV2GlobalSortTiling : public IndexTilingCommon {
public:
    explicit IndexPutV2GlobalSortTiling(gert::TilingContext* context) : IndexTilingCommon(context) {}

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;

    using Status = IndexPutV2::GlobalSortPlan::Status;
    using Shape = IndexPutV2::GlobalSortPlan::Shape;
    static Shape ReadShape(const gert::StorageShape* shape);
    static bool IsContinuous(const Shape& shape, const gert::Stride* strides);
    ge::graphStatus ReportFailure(Status status, const char* reason) const;
    SortLib::SortTilingResult ComputeSortPlan();
    Status CalcCoreTiling();
    Status CalcUbTiling(uint64_t usableUbBytes);
    uint32_t MaxIndicesTile(uint64_t budget) const;
    uint32_t MaxColumnsTile(uint64_t budget) const;
    Status PlanWorkspace(uint64_t workspaceLimit);
    static uint64_t Phase3UbBytes(uint32_t indicesTile, uint32_t columnTile, uint32_t keyBytes, uint32_t permBytes,
                                  uint32_t valueBytes, bool accumulate = true);

    static constexpr uint64_t FRAMEWORK_UB_BYTES = 512;
    static constexpr uint64_t MIN_COLUMN_BYTES = 512;
    static constexpr uint64_t MIN_INDEX_TILE_BYTES = 8 * 1024;
    static constexpr uint32_t INDICES_INPUT_INDEX = 4;

    Shape selfShape_;
    Shape valueShape_;
    Shape axisMask_;
    std::vector<Shape> indexShapes_;
    bool accumulate_{false};
    uint32_t valueBytes_{0};
    uint32_t blockDim_{1};
    uint64_t localMemoryBytes_{0}; // Per-stage UB budget; phases reuse memory after Reset.
    uint64_t systemWorkspaceBytes_{0};
    SortLib::SortTilingResult sortResult_{};
    IndexPutV2::IndexPutV2GlobalSortTilingData tilingData_{};
    const char* failureReason_{""};
};

bool IsIndexPutV2GlobalSort(gert::TilingContext* context);
ge::graphStatus TilingIndexPutV2GlobalSort(gert::TilingContext* context);
} // namespace optiling
#endif
