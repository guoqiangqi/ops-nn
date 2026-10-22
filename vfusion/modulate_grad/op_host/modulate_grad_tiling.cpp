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
 * \file modulate_grad_tiling.cc
 * \brief
 */
#include "modulate_grad_tiling.h"
#include <cassert>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

namespace optiling {
namespace {
// EZ1008 自建入口：op_host 侧无 opApiInfo（GetLogApiInfo 仅 op_api 可用），
// 故按 nnopbase_error_msg.h:78-86 的码表 Arglist {opName, reason} 用显式参数复刻。
static void ReportTilingExecutionError(const char* opName, const char* reason)
{
    std::string name = opName;
    std::string reasonStr = reason;
    std::string msg = "Failed to execute operator " + name + ". Reason: " + reasonStr + ".";
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {name.c_str(), reasonStr.c_str()};
    OP_LOGE_WITHOUT_REPORT(name.c_str(), "%s", msg.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

// 框架契约指针为空时上报正式语义码 EZ0004（Invalid_Input），
// 替代会展开到泛化内部码 EZ9999 的 OP_CHECK_NULL_WITH_CONTEXT。
template <typename ContextType>
void ReportNullPtrWithContext(const ContextType* context, const char* ptrName)
{
    const char* name = (context->GetNodeName() == nullptr) ? "nil" : context->GetNodeName();
    OP_LOGE_WITH_INVALID_INPUT(name, ptrName);
}
} // namespace

struct ModulateGradTilingData {
    uint64_t B;
    uint64_t L;
    uint64_t D;
    uint32_t dataType = 2;
    uint32_t block_dim;
    uint32_t dataTypeSize = 4;

    uint32_t splitB;
    uint32_t coresPerB;
    uint32_t usedCores;
    uint32_t formerNum;
    uint32_t formerLength;
    uint32_t tailNum;
    uint32_t tailLength;
    uint32_t has_scale;
    uint32_t has_shift;
};

constexpr uint32_t DATA_TYPE_SIZE[] = {2, 2, 4};
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_BLOCK_NUM = 384;
constexpr uint32_t MAX_AVAILABLE_UB_BLOCK_NUM = UB_BLOCK_NUM / BUFFER_NUM * BUFFER_NUM;

void PrintTilingData(gert::TilingContext* context, ModulateGradTilingData& tiling)
{
    OP_LOGD(context, "B:%lu.", tiling.B);
    OP_LOGD(context, "L:%lu", tiling.L);
    OP_LOGD(context, "D:%lu.", tiling.D);
    OP_LOGD(context, "dataType:%u.", tiling.dataType);
    OP_LOGD(context, "block_dim:%u.", tiling.block_dim);
    OP_LOGD(context, "dataTypeSize:%u.", tiling.dataTypeSize);
    OP_LOGD(context, "splitB:%u.", tiling.splitB);
    OP_LOGD(context, "coresPerB:%u.", tiling.coresPerB);
    OP_LOGD(context, "usedCores:%u.", tiling.usedCores);
    OP_LOGD(context, "formerLength:%u.", tiling.formerLength);
    OP_LOGD(context, "tailNum:%u.", tiling.tailNum);
    OP_LOGD(context, "tailLength:%u.", tiling.tailLength);
    OP_LOGD(context, "has_scale:%u.", tiling.has_scale);
    OP_LOGD(context, "has_shift:%u.", tiling.has_shift);
}
void GenerateTilingData(ModulateGradTilingData* tiling, uint32_t numBlocks)
{
    uint64_t B = tiling->B;
    uint64_t D = tiling->D;
    if (numBlocks == 0) {
        return;
    }
    numBlocks = numBlocks < B * D ? numBlocks : B * D;
    uint32_t splitBlock = numBlocks / 2;
    tiling->splitB = (B < splitBlock) ? 1 : 0;

    if (tiling->splitB) {
        tiling->coresPerB = numBlocks / B;
        tiling->usedCores = tiling->coresPerB * B;

        uint32_t dPerCore = D / tiling->coresPerB;
        uint32_t remainderD = D % tiling->coresPerB;

        tiling->formerNum = remainderD;
        tiling->formerLength = dPerCore + 1;
        tiling->tailNum = tiling->coresPerB - remainderD;
        tiling->tailLength = dPerCore;
    } else {
        numBlocks = numBlocks < B ? numBlocks : B;
        tiling->coresPerB = 1;
        uint32_t bPerCore = B / numBlocks;
        tiling->usedCores = numBlocks;
        uint32_t remainderB = B % numBlocks;

        tiling->formerNum = (remainderB == 0) ? 0 : remainderB;
        tiling->formerLength = (remainderB == 0) ? 0 : bPerCore + 1;
        tiling->tailNum = (remainderB == 0) ? numBlocks : (numBlocks - remainderB);
        tiling->tailLength = bPerCore;
    }
}
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    constexpr uint32_t INPUT_INDEX = 1;
    constexpr uint32_t SCALE_INDEX = 2;
    constexpr uint32_t SHIFT_INDEX = 3;
    uint32_t has_scale = 0;
    uint32_t has_shift = 0;
    ModulateGradTiling tilingData;
    ModulateGradTilingData tiling;
    const gert::StorageShape* input_shape = context->GetInputShape(INPUT_INDEX);
    auto scale_input = context->GetOptionalInputShape(SCALE_INDEX);
    auto shift_input = context->GetOptionalInputShape(SHIFT_INDEX);
    if (scale_input != nullptr && scale_input->GetStorageShape().GetDimNum() > 0) {
        has_scale = 1;
    }
    if (shift_input != nullptr && shift_input->GetStorageShape().GetDimNum() > 0) {
        has_shift = 1;
    }
    const uint64_t B = input_shape->GetStorageShape().GetDim(0);
    const uint64_t L = input_shape->GetStorageShape().GetDim(1);
    const uint64_t D = input_shape->GetStorageShape().GetDim(2);
    tiling.B = B;
    tiling.L = L;
    tiling.D = D;
    tiling.has_scale = has_scale;
    tiling.has_shift = has_shift;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t block_dim = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "ascendcPlatform CoreNum: %u.", block_dim);
    tiling.block_dim = block_dim;
    GenerateTilingData(&tiling, block_dim);
    context->SetBlockDim(tiling.usedCores);

    tilingData.set_B(tiling.B);
    tilingData.set_L(tiling.L);
    tilingData.set_D(tiling.D);
    tilingData.set_dataType(tiling.dataType);
    tilingData.set_block_dim(tiling.block_dim);
    tilingData.set_dataTypeSize(tiling.dataTypeSize);
    tilingData.set_splitB(tiling.splitB);
    tilingData.set_coresPerB(tiling.coresPerB);
    tilingData.set_usedCores(tiling.usedCores);
    tilingData.set_formerNum(tiling.formerNum);
    tilingData.set_formerLength(tiling.formerLength);
    tilingData.set_tailNum(tiling.tailNum);
    tilingData.set_tailLength(tiling.tailLength);
    tilingData.set_has_scale(tiling.has_scale);
    tilingData.set_has_shift(tiling.has_shift);

    PrintTilingData(context, tiling);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingPrepareForModulateGrad(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Tiling Prepare For ModulateGrad start.");
    auto compileInfo = context->GetCompiledInfo<ModulateGradCompileInfo>();
    OP_CHECK_IF(compileInfo == nullptr, ReportNullPtrWithContext(context, "compileInfo"), return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, ReportNullPtrWithContext(context, "platformInfo"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (compileInfo->totalCoreNum == 0) {
        ReportTilingExecutionError(context->GetNodeName(), "totalCoreNum is 0");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;
    OP_LOGD(context, "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    OP_LOGD(context, "Tiling Prepare For ModulateGrad end.");
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(ModulateGrad).Tiling(TilingFunc).TilingParse<ModulateGradCompileInfo>(TilingPrepareForModulateGrad);
} // namespace optiling
