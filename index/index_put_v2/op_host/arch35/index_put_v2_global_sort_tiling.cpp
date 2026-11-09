/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "index_put_v2_global_sort_tiling.h"
#include <cstring>
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../common/index_put_v2_global_sort_plan.h"
#include "../../op_kernel/arch35/index_put_v2_tiling_key.h"
#include "../../../sort_lib/op_host/arch35/sort_lib_tiling.h"
namespace optiling {
using namespace IndexPutV2;
namespace {
GlobalSortPlan::Shape ShapeOf(const gert::StorageShape* shape)
{
    GlobalSortPlan::Shape result;
    // ND scalar tensors can have physical shape [1] while their logical rank is zero.
    if (shape && shape->GetOriginShape().GetDimNum() == 0 && shape->GetShape().GetShapeSize() == 1)
        return result;
    if (shape)
        for (size_t d = 0; d < shape->GetShape().GetDimNum(); ++d)
            result.push_back(shape->GetShape().GetDim(d));
    return result;
}
bool Continuous(const GlobalSortPlan::Shape& shape, const gert::Stride* strides)
{
    if (shape.empty() || !strides || strides->GetDimNum() == 0)
        return true;
    if (strides->GetDimNum() != shape.size())
        return false;
    uint64_t expected = 1;
    for (size_t d = shape.size(); d-- > 0;) {
        if (shape[d] != 1 && static_cast<uint64_t>((*strides)[d]) != expected)
            return false;
        if (shape[d] < 0 || !GlobalSortPlan::Mul(expected, shape[d], expected))
            return false;
    }
    return true;
}
bool Accumulate(gert::TilingContext* ctx)
{
    auto attrs = ctx->GetAttrs();
    auto attr = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    return attr && *attr;
}
uint32_t ValueBytes(ge::DataType type)
{
    switch (type) {
        case ge::DT_INT64:
            return 8;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return 1;
        default:
            return 0;
    }
}
} // namespace
bool IsIndexPutV2GlobalSort(gert::TilingContext* context)
{
    const bool deterministic = context->GetDeterministic() || context->GetDeterministicLevel() == 1;
    if (!deterministic || !context->GetInputDesc(0))
        return false;
    // Enable new routing only on the first validated platform (Ascend950).
    auto* platform = context->GetPlatformInfo();
    if (platform &&
        platform_ascendc::PlatformAscendC(platform).GetSocVersion() != platform_ascendc::SocVersion::ASCEND950)
        return false;
    auto dtype = context->GetInputDesc(0)->GetDataType();
    return Accumulate(context) ? (dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) :
                                 ValueBytes(dtype) != 0;
}
ge::graphStatus TilingIndexPutV2GlobalSort(gert::TilingContext* ctx)
{
    const auto fail = [ctx](const char* reason) {
        OP_LOGE(ctx->GetNodeName(), "IndexPutV2 deterministic global sort: %s", reason);
        return ge::GRAPH_FAILED;
    };
    auto xDesc = ctx->GetInputDesc(0);
    auto valueDesc = ctx->GetInputDesc(1);
    auto maskTensor = ctx->GetInputTensor(2);
    if (!xDesc || !valueDesc || !ctx->GetInputShape(0) || !ctx->GetInputShape(1) || !maskTensor ||
        maskTensor->GetDataType() != ge::DT_INT64 || !maskTensor->GetData<int64_t>())
        return fail("missing shapes or constant int64 axis mask");
    auto self = ShapeOf(ctx->GetInputShape(0));
    auto value = ShapeOf(ctx->GetInputShape(1));
    if (!ctx->GetOutputShape(0) || ShapeOf(ctx->GetOutputShape(0)) != self ||
        !Continuous(self, ctx->GetOutputStride(0)))
        return fail("output must have the same contiguous shape as self");
    const int64_t maskNum = maskTensor->GetShapeSize();
    if (!ctx->GetInputShape(2) || ctx->GetInputShape(2)->GetShape().GetDimNum() != 1 || maskNum <= 0 || maskNum > 8 ||
        static_cast<size_t>(maskNum) != self.size())
        return fail("invalid mask length");
    GlobalSortPlan::Shape mask(maskTensor->GetData<int64_t>(), maskTensor->GetData<int64_t>() + maskNum);
    uint32_t k = 0;
    for (auto flag : mask) {
        if (flag != 0 && flag != 1)
            return fail("indexed_sizes must contain only 0/1 axis flags");
        k += flag;
    }
    if (!k || ctx->GetComputeNodeInfo()->GetInputsNum() != 4 + k)
        return fail("mask/indices count mismatch");
    if (xDesc->GetStorageFormat() != ge::FORMAT_ND || valueDesc->GetStorageFormat() != ge::FORMAT_ND)
        return fail("self and values must be ND");
    if (xDesc->GetDataType() != valueDesc->GetDataType() || !ctx->GetOutputDesc(0) ||
        xDesc->GetDataType() != ctx->GetOutputDesc(0)->GetDataType())
        return fail("self/value/output dtype mismatch");
    if (!Continuous(self, ctx->GetInputStride(0)) || !Continuous(value, ctx->GetInputStride(1)))
        return fail("direct IndexPutV2 requires contiguous ND self and values");
    std::vector<GlobalSortPlan::Shape> indices;
    ge::DataType indexType = ge::DT_UNDEFINED;
    for (uint32_t j = 0; j < k; ++j) {
        auto shape = ctx->GetDynamicInputShape(4, j);
        auto desc = ctx->GetDynamicInputDesc(4, j);
        if (!shape || !desc)
            return fail("missing dynamic index");
        if (j == 0)
            indexType = desc->GetDataType();
        if ((indexType != ge::DT_INT32 && indexType != ge::DT_INT64) || desc->GetDataType() != indexType)
            return fail("indices must share int32 or int64 dtype");
        indices.push_back(ShapeOf(shape));
        if (desc->GetStorageFormat() != ge::FORMAT_ND || !Continuous(indices.back(), ctx->GetDynamicInputStride(4, j)))
            return fail("indices must be contiguous");
    }
    IndexPutV2GlobalSortTilingData td{};
    uint32_t valueBytes = ValueBytes(xDesc->GetDataType());
    auto status = GlobalSortPlan::Metadata(self, value, mask, indices, valueBytes, td);
    if (status != GlobalSortPlan::Status::SUPPORTED)
        return fail("invalid or unsupported normalized metadata / address overflow");
    auto platformInfo = ctx->GetPlatformInfo();
    if (!platformInfo)
        return fail("missing platform");
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t cores = platform.GetCoreNumAiv();
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    uint32_t blocks = 1;
    uint64_t localMemory = 0;
    if (GlobalSortPlan::Resources(td, cores, ub, platform.GetLibApiWorkSpaceSize(), Accumulate(ctx), valueBytes, blocks,
                                  localMemory) != GlobalSortPlan::Status::SUPPORTED)
        return fail("no valid SortLib/UB/workspace/row/column plan");
    auto raw = ctx->GetRawTilingData();
    auto ws = ctx->GetWorkspaceSizes(1);
    if (!raw || raw->GetCapacity() < sizeof(td) || !ws || blocks > cores)
        return fail("invalid tiling storage");
    std::memcpy(raw->GetData(), &td, sizeof(td));
    raw->SetDataSize(sizeof(td));
    // User area starts at workspace offset 0 (3510 kernel contract after the
    // arch35 workspace cleanup); lib API reserve is not used by this kernel.
    ws[0] = td.userWorkspaceBytes;
    ctx->SetTilingKey(GET_TPL_TILING_KEY(0, 0, 0, 0, 0, static_cast<uint64_t>(Accumulate(ctx)), 0, 1));
    ctx->SetBlockDim(blocks);
    ctx->SetScheduleMode(1);
    // Empty updates still support disjoint-output initialization.
    if (ctx->SetLocalMemorySize(localMemory) != ge::GRAPH_SUCCESS)
        return fail("SetLocalMemorySize failed");
    OP_LOGI(ctx->GetNodeName(),
            "GlobalSort FIRST M=%ld A=%ld Q=%u C=%u key=%u perm=%u blocks=%u singleSort=%u workspace=%lu H3=%u T3=%u",
            td.m, td.a, td.rows, td.cols, td.keyBytes, td.permBytes, blocks, td.isSingleCore, td.userWorkspaceBytes,
            td.indicesFactor, td.ubFactor);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
