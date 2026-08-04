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
 * \file mul_example_tiling.cpp
 * \brief MulExample 算子 Tiling 策略实现
 *
 * Tiling 流程：
 *   1. 获取平台信息（UB 大小、AI Core 数量）
 *   2. 校验输入 shape 与 dtype
 *   3. 核切分：尽量用满所有核
 *   4. UB 切分：按 6 块 UB tensor（2 输入 + 1 输出，各双缓冲）均分 UB 空间
 *   5. 按 dtype 设置 TilingKey（ASCENDC_TPL_SEL_PARAM）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "../op_kernel/mul_example_tiling_data.h"
#include "../op_kernel/mul_example_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;
using Ops::Base::FloorDiv;
using Ops::Base::GetUbBlockSize;

// 矢量算子无需 workspace
constexpr size_t WS_SYS_SIZE = 0U;
// 缓冲区数量：2 输入 + 1 输出，各双缓冲 = 6 块
constexpr int64_t BUFFER_NUM = 6;
// 标量 shape 归一化为 {1}
static const gert::Shape g_vec_1_shape = {1};

struct MulExampleCompileInfo {};

// 标量 shape 转换为 {1}，保持处理一致性
static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

// 获取平台信息：UB 大小、AI Core 数量
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取并校验输入 shape、dtype
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto inputY = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputY);
    auto inputShapeY = EnsureNotScalar(inputY->GetStorageShape());

    auto outZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outZ);
    auto outShapeZ = EnsureNotScalar(outZ->GetStorageShape());

    OP_CHECK_IF(inputShapeX.GetShapeSize() != outShapeZ.GetShapeSize(),
                OP_LOGE(context, "MulExample: input and output shape size mismatch"), return ge::GRAPH_FAILED);

    totalNum = inputShapeX.GetShapeSize();

    // dtype 校验：仅支持 float32 / int32
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_INT32};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// workspace 大小：本算子不使用 workspace
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// MulExample 主 Tiling 函数
static ge::graphStatus MulExampleTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行时信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2、获取 shape、属性信息
    int64_t totalNum;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3、获取 WorkspaceSize 信息
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 4、设置 Tiling 信息
    MulExampleTilingData* tiling = context->GetTilingData<MulExampleTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(MulExampleTilingData), 0, sizeof(MulExampleTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 核切分：尽量用满所有核
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // UB 切分：6 块 UB tensor 均分可用 UB 空间，并按 32B 对齐
    int64_t typeSize = ge::GetSizeByDataType(dataType);
    int64_t ubBlockSize = GetUbBlockSize(context);
    if (typeSize <= 0 || ubBlockSize <= 0) {
        OP_LOGE(context, "MulExample: invalid typeSize=%ld or ubBlockSize=%ld", typeSize, ubBlockSize);
        return ge::GRAPH_FAILED;
    }
    tiling->ubFactor = FloorAlign(FloorDiv(static_cast<int64_t>(ubSize) / typeSize, BUFFER_NUM), ubBlockSize);

    context->SetBlockDim(usedCoreNum);

    // 5、按 dtype 设置 TilingKey
    uint32_t dType = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dType);
    return ge::GRAPH_SUCCESS;
}

// Tiling 解析：本算子无需静态 Tiling
static ge::graphStatus TilingParseForMulExample([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling 注册入口
IMPL_OP_OPTILING(MulExample).Tiling(MulExampleTilingFunc).TilingParse<MulExampleCompileInfo>(TilingParseForMulExample);
} // namespace optiling
