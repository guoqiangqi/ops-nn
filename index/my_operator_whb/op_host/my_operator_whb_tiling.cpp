/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file top_k_top_p_sample_tiling.cpp
 * \brief
 */

#include "my_operator_whb_tiling.h"

#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "log/log.h"

using namespace ge;
using namespace AscendC;

// tiling Registration
namespace optiling {
constexpr uint32_t CACHE_LINE_SIZE = 128;

constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X3_INDEX = 1;

constexpr uint32_t X2_IDX = 0;

constexpr uint32_t Y_INDEX = 0;


int64_t SafeCeil(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

class MyOperatorWhbTiling
{
public:
    MyOperatorWhbTiling() = default;
    ~MyOperatorWhbTiling() = default;

    MyOperatorWhbTilingData tiling;
    ge::graphStatus RunKernelTiling(gert::TilingContext* context);

private:
    ge::graphStatus CheckOpInputDtype(const gert::TilingContext* context);
    ge::graphStatus CheckOpInputShape(const gert::TilingContext* context);
    ge::graphStatus CheckOpOutputDtype(const gert::TilingContext* context);
    ge::graphStatus CheckOpOutputShape(const gert::TilingContext* context);
    void ResetTilingParams()
    {
        tiling.set_blockNum(0);
        tiling.set_elementNum(0);
        tiling.set_cacheLineNum(0);
        tiling.set_isAdd(false);
        tiling.set_ubSize(0);
    }

};

// 增加校验逻辑， x3 必须dim为1，shape也必须为1
ge::graphStatus MyOperatorWhbTiling::CheckOpInputShape(const gert::TilingContext* context)
{
    auto x3Shape = context->GetInputShape(X3_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x3Shape);

    OP_CHECK_IF(
        (x3Shape->GetStorageShape().GetShapeSize() != 1),
        OP_LOGE(context->GetNodeName(), "x3 shape size is not one, error!"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// todo 增加输入类型检测
ge::graphStatus MyOperatorWhbTiling::CheckOpInputDtype(const gert::TilingContext* context)
{
    auto x1Desc = context->GetInputDesc(X1_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    auto x1DataType = x1Desc->GetDataType();
    if (x1DataType != ge::DataType::DT_FLOAT && x1DataType != ge::DataType::DT_INT32) {
        OP_LOGE(context->GetNodeName(), "x1 dtype is only support fp32 or int32.");
        return ge::GRAPH_FAILED;       
    }

    auto x3Desc = context->GetInputDesc(X3_INDEX);
    if (x3Desc->GetDataType() != ge::DataType::DT_FLOAT) {
        OP_LOGE(context->GetNodeName(), "x3 dtype is not equals float.");
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyOperatorWhbTiling::CheckOpOutputShape(const gert::TilingContext* context)
{
    auto x1Shape = context->GetInputShape(X1_INDEX);
    auto Yshape = context->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, Yshape);
    // todo 存疑，针对origin shape 和 storage shape，需要用哪个？ 
    if (Yshape->GetStorageShape().GetDimNum() != x1Shape->GetStorageShape().GetDimNum() 
    || Yshape->GetStorageShape().GetShapeSize() != x1Shape->GetStorageShape().GetShapeSize()) {
        OP_LOGE(context->GetNodeName(), "y shape is not follow with x1 shape");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

// 增加输出数据类型检测 输出数据y要和 x1 type一致
ge::graphStatus MyOperatorWhbTiling::CheckOpOutputDtype(const gert::TilingContext* context)
{
    auto x1Desc = context->GetInputDesc(X1_INDEX);
    auto yDesc = context->GetOutputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    if (x1Desc->GetDataType() != yDesc->GetDataType()) {
        OP_LOGE(context->GetNodeName(), "y dtype is not follow with x1 dtype");
        return ge::GRAPH_FAILED;      
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyOperatorWhbTiling::RunKernelTiling(gert::TilingContext* context)
{
    // todo 存疑， 可能不需要
    ResetTilingParams();
    auto info = context->GetCompileInfo<MyOperatorWhbCompileInfo>();
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t *x2_ptr = attrs->GetAttrPointer<int64_t>(X2_IDX);
    if (*x2_ptr == 0) {
        // 走乘法路线
        context->SetTilingKey(0);
    } else if (*x2_ptr == 1) {
        context->SetTilingKey(1);
    } else {
        OP_LOGE(context->GetNodeName(), "Check X2 param falied!");
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(
        (CheckOpInputShape(context) != ge::GRAPH_SUCCESS), OP_LOGE(context->GetNodeName(), "input shape check failed!"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOpInputDtype(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context->GetNodeName(), "x or smooth_scales dtype is invalid"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOpOutputShape(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context->GetNodeName(), "output shape check failed!"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (CheckOpOutputDtype(context) != ge::GRAPH_SUCCESS),
        OP_LOGE(context->GetNodeName(), "op output dtype is invalid"), return ge::GRAPH_FAILED);

    tiling.set_isAdd(*x2_ptr == 0);

    int64_t x1ShapeSize = context->GetInputShape(X1_INDEX)->GetStorageShape().GetShapeSize();
    
    int64_t blockNum = SafeCeil(x1ShapeSize, CACHE_LINE_SIZE);

    tiling.set_ubSize(info->ubSize);
    context->SetBlockDim(info->coreNum);
    tiling.set_blockNum(blockNum);
    tiling.set_cacheLineNum(CACHE_LINE_SIZE);
    tiling.set_elementNum(x1ShapeSize);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    // 简单搬运，不需要usr space
    currentWorkspace[0] = platformInfo.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

static bool CheckTilingContext(gert::TilingContext* context)
{
    if (context == nullptr || (context->GetRawTilingData() == nullptr) || 
       (context->GetRawTilingData()->GetData() == nullptr) || (context->GetWorkspaceSizes(1) == nullptr) ||
       context->GetWorkspaceNum() <= 0) {
        return false;
    }
    return true;
}

static ge::graphStatus TilingForMyOperatorWhb(gert::TilingContext* context)
{
    if (!CheckTilingContext(context)) {
        OP_LOGE(context->GetNodeName(), "CheckTilingContext falied!");
        return ge::GRAPH_FAILED;
    }
    static thread_local MyOperatorWhbTiling tiling;
    auto ret = tiling.RunKernelTiling(context);
    return ret;
}
// todo set block dim
ge::graphStatus TilingPrepareForMyOperatorWhb(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepareForMyOperatorWhb is running.");
    auto compileInfo = context->GetCompiledInfo<MyOperatorWhbCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyOperatorWhb)
    .Tiling(TilingForMyOperatorWhb)
    .TilingParse<MyOperatorWhbCompileInfo>(TilingPrepareForMyOperatorWhb);
} // namespace optiling