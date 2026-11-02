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
 * \file modulate_grad_tiling.cpp
 * \brief Host tiling for ModulateGrad.
 *
 * Fixes in this revision (all previously uninitialized / wrong-value paths):
 *   1. dataType / dataTypeSize were struct-default hardcodes (2 / 4) never derived from the
 *      actual input dtype — fp16 inputs were tiled as if fp32.
 *   2. GenerateTilingData returned early when B*D == 0, leaving every split field of the
 *      stack-allocated ModulateGradTilingData uninitialized; the garbage usedCores then fed
 *      SetBlockDim. All fields are now zero-initialized and B*D==0 yields a deterministic
 *      single-core, no-work configuration.
 *   3. Empty-shape validation: input must be 3-D; scale/shift, when present, must match
 *      [B, D] (or a broadcastable [B, 1, D]); otherwise tiling fails with EZ1008 instead of
 *      reading GetDim(1)/GetDim(2) out of range.
 */

#include "modulate_grad_tiling.h"
#include <cassert>
#include <string>
#include <vector>
#include "error_util.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

namespace optiling {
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

// 合法输入下 tiling 内部/环境失败统一上报正式码 EZ1008（Execution_Error），携带 opName 与 reason。
static ge::graphStatus ReportTilingFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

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
    // 修复：所有字段先确定性初始化；空张量（B==0 / D==0 / numBlocks==0）下发
    // 「零工作量」配置：tailNum/tailLength 置 0 使 kernel 的 tileNumB_ 为 0，
    // kernel 循环体不执行、不写任何 GM（此时 grad_input/grad_scale/grad_shift
    // 均为零元素张量）。若置 tailLength=1，kernel 会按 1 个 batch 写 L*D 元素
    // 造成 GM 越界写。L==0 走正常 tiling 路径，由 kernel 的 WriteZeroScaleShift
    // 负责写零，不受此分支影响。
    tiling->splitB = 0;
    tiling->coresPerB = 1;
    tiling->usedCores = 1;
    tiling->formerNum = 0;
    tiling->formerLength = 0;
    tiling->tailNum = 0;
    tiling->tailLength = 0;
    if (numBlocks == 0 || B == 0 || D == 0) {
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

// 修复：dataType/dataTypeSize 原先从不根据输入 dtype 设置（始终为结构体默认 2/4），
// fp16/bf16 输入会按 fp32 的字节宽度做 tiling。现由 grad_output 的实际 dtype 推导，
// 并顺带覆盖 scale/shift 的 dtype 一致性检查（def 声明三输入同 dtype）。
static bool ResolveDataType(gert::TilingContext* context, uint32_t& dataType, uint32_t& dataTypeSize)
{
    const ge::DataType dtype = context->GetInputDesc(1)->GetDataType();
    switch (dtype) {
        case ge::DT_FLOAT16:
            dataType = 0;
            dataTypeSize = DATA_TYPE_SIZE[0];
            return true;
        case ge::DT_BF16:
            dataType = 1;
            dataTypeSize = DATA_TYPE_SIZE[1];
            return true;
        case ge::DT_FLOAT:
            dataType = 2;
            dataTypeSize = DATA_TYPE_SIZE[2];
            return true;
        default:
            return false;
    }
}

// scale/shift 可选但一旦实例化，必须能与 [B, D]（grad_output 的 B、D 维）按 kernel 预期
// 的 [B, D] 连续布局对齐：允许 [B, D] 与 [B, 1, D]（二者内存布局等价），其余形状拒绝。
static bool ScaleShiftShapeOk(const gert::StorageShape* ssShape, uint64_t B, uint64_t D)
{
    if (ssShape == nullptr) {
        return true;
    }
    const gert::Shape& s = ssShape->GetStorageShape();
    const size_t dimNum = s.GetDimNum();
    if (dimNum == 2) {
        return static_cast<uint64_t>(s.GetDim(0)) == B && static_cast<uint64_t>(s.GetDim(1)) == D;
    }
    if (dimNum == 3) {
        // [B, 1, D] 与 [B, D] 布局等价（广播语义下最常见的两种合法形态）
        return static_cast<uint64_t>(s.GetDim(0)) == B && s.GetDim(1) == 1 &&
               static_cast<uint64_t>(s.GetDim(2)) == D;
    }
    return false;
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
    ModulateGradTilingData tiling = {}; // 修复：零初始化，杜绝未初始化字段泄漏进 kernel
    const gert::StorageShape* input_shape = context->GetInputShape(INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);
    auto scale_input = context->GetOptionalInputShape(SCALE_INDEX);
    auto shift_input = context->GetOptionalInputShape(SHIFT_INDEX);
    if (scale_input != nullptr && scale_input->GetStorageShape().GetDimNum() > 0) {
        has_scale = 1;
    }
    if (shift_input != nullptr && shift_input->GetStorageShape().GetDimNum() > 0) {
        has_shift = 1;
    }
    // 修复：原实现无条件 GetDim(0)/GetDim(1)/GetDim(2)，非 3 维输入会越界读 shape。
    const gert::Shape& inShape = input_shape->GetStorageShape();
    if (inShape.GetDimNum() != 3) {
        return ReportTilingFailure(context->GetNodeName(),
                                   "input must be a 3-D [B, L, D] tensor, got dimNum=" +
                                       std::to_string(inShape.GetDimNum()));
    }
    const uint64_t B = inShape.GetDim(0);
    const uint64_t L = inShape.GetDim(1);
    const uint64_t D = inShape.GetDim(2);
    if (!ScaleShiftShapeOk(scale_input, B, D) || !ScaleShiftShapeOk(shift_input, B, D)) {
        return ReportTilingFailure(context->GetNodeName(),
                                   "scale/shift (when present) must be [B, D] or broadcastable [B, 1, D] "
                                   "matching grad_output's batch and feature dims");
    }
    tiling.B = B;
    tiling.L = L;
    tiling.D = D;
    tiling.has_scale = has_scale;
    tiling.has_shift = has_shift;
    if (!ResolveDataType(context, tiling.dataType, tiling.dataTypeSize)) {
        return ReportTilingFailure(context->GetNodeName(), "unsupported input dtype (expected fp16/bf16/fp32)");
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t block_dim = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "ascendcPlatform CoreNum: %u.", block_dim);
    tiling.block_dim = block_dim;
    GenerateTilingData(&tiling, block_dim);
    // 修复：usedCores 现在在任何路径下都已初始化；同时保证至少为 1。
    context->SetBlockDim(tiling.usedCores > 0 ? tiling.usedCores : 1);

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
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (compileInfo->totalCoreNum == 0) {
        return ReportTilingFailure(context->GetNodeName(), "the platform reports 0 available AIV cores (coreNum is 0)");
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
