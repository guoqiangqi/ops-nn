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
 * \file nll_loss_grad_tiling_arch35.cpp
 * \brief nll_loss_grad_tiling_arch35
 */

#include "nll_loss_grad_tiling_arch35.h"
#include "tiling_base/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"

using namespace AscendC;

namespace optiling
{
// 核同步模式
constexpr uint32_t BATCH_MODE = 1;

// 输入shape的索引
constexpr int64_t NUMBER_TWO = 2;
constexpr int64_t NUMBER_THREE = 3;
constexpr uint32_t INPUT_TARGET_IDX = 2;

// reduction
constexpr uint32_t NONE_MODE = 0;
constexpr uint32_t MEAN_MODE = 1;
constexpr uint32_t SUM_MODE = 2;

// 维度
constexpr uint32_t INPUT_X_ONE_DIM = 1;
constexpr uint32_t INPUT_X_TWO_DIM = 2;
constexpr uint32_t INPUT_X_FOUR_DIM = 4;

// memory size
constexpr uint32_t DCACHE_SIZE = 32 * 1024;
constexpr uint32_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;

ge::graphStatus NLLLossGradSimtTiling::GetShapeAttrsInfo()
{
    OP_LOGD("NLLLossGrad", "Tiling4SimtNLLLossGrad rt2.0 is running.");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);

    ge::graphStatus shapeStatus = ProcessShapeInfo();
    if (shapeStatus != ge::GRAPH_SUCCESS) {
        return shapeStatus;
    }

    ge::graphStatus attrStatus = ProcessAttributesInfo();
    if (attrStatus != ge::GRAPH_SUCCESS) {
        return attrStatus;
    }

    OP_LOGD("NLLLossGrad", "batchNum_: %lu, classNum: %lu, height_: %lu, width_: %lu, reduction: %lu",
            batchNum_, tilingData_.get_classNum(), height_, width_, reduction_);
    return GenerateTilingKey();
}

ge::graphStatus NLLLossGradSimtTiling::ProcessShapeInfo() {
    // get input shape & input shape's dim num
    auto const inShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inShape);
    auto const inShapeVal = inShape->GetStorageShape();
    uint32_t inputRank = inShapeVal.GetDimNum();
    xDims_ = inputRank;
    if (inputRank == INPUT_X_ONE_DIM) {
        // 设置TilingData
        batchNum_ = 1;
        tilingData_.set_batchNum(1);
        tilingData_.set_classNum(inShapeVal.GetDim(0));

        // 设置Tilingkey
        schId_ = TPL_SCH_ID_2D;
        idxInt32_ = TPL_TARGET_SIZE_UINT32;
    } else if (inputRank == INPUT_X_TWO_DIM) {
        batchNum_ = inShapeVal.GetDim(0);
        tilingData_.set_batchNum(batchNum_);
        tilingData_.set_classNum(inShapeVal.GetDim(1));

        schId_ = TPL_SCH_ID_2D;
        idxInt32_ = batchNum_ > UINT32_MAX ? TPL_TARGET_SIZE_N_UINT32 : TPL_TARGET_SIZE_UINT32;
    } else if (inputRank == INPUT_X_FOUR_DIM) {
        batchNum_ = inShapeVal.GetDim(0);
        height_ = inShapeVal.GetDim(NUMBER_TWO);
        width_ = inShapeVal.GetDim(NUMBER_THREE);
        OP_CHECK_IF(
            (height_ <= 0U), OP_LOGE("NLLLossGrad", "NLLLossGrad input height_ should be greater than 0!"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (width_ <= 0U), OP_LOGE("NLLLossGrad", "NLLLossGrad input width_ should be greater than 0!"),
            return ge::GRAPH_FAILED);
        tilingData_.set_batchNum(batchNum_);
        tilingData_.set_classNum(inShapeVal.GetDim(1));
        tilingData_.set_height(height_);
        tilingData_.set_width(width_);

        schId_ = TPL_SCH_ID_4D;
        idxInt32_ = batchNum_ * height_ * width_ > UINT32_MAX ? TPL_TARGET_SIZE_N_UINT32 : TPL_TARGET_SIZE_UINT32;
    } else {
        OP_LOGE("NLLLossGrad", "Input x dim is %u, support dim is 1, 2, 4!", inputRank);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::ProcessAttributesInfo() {
    auto const attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* reduction = attrs->GetAttrPointer<char>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, reduction);
    if (strcmp(reduction, "none") == 0) {
        reduction_ = TPL_REDUCTION_NONE;
    } else if (strcmp(reduction, "mean") == 0) {
        reduction_ = TPL_REDUCTION_MEAN;
    } else if (strcmp(reduction, "sum") == 0) {
        reduction_ = TPL_REDUCTION_SUM;
    } else {
        OP_LOGE("NLLLossGrad", "Invalid reduction mode, only support mean, sum and none!");
        return ge::GRAPH_FAILED;
    }

    auto* ignoreIndex = attrs->GetAttrPointer<int32_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ignoreIndex);
    tilingData_.set_ignoreIdx(*ignoreIndex);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::GetPlatformInfo()
{
    auto platformInfo = this->context_->GetPlatformInfo();
    OP_CHECK_IF(
        nullptr == platformInfo, OP_LOGE("NLLLossGrad", "platform info is null"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    this->aivCoreNum_ = ascendcPlatform.GetCoreNumAiv();

    OP_LOGW("NLLLossGrad", "Get aivCoreNum: %ld", this->aivCoreNum_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::DoOpTiling()
{
    auto const outShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outShape);

    int64_t totalOutElements = outShape->GetStorageShape().GetShapeSize();
    this->notVeryImportantProcessCoreNums_ = totalOutElements < this->aivCoreNum_ ? totalOutElements : this->aivCoreNum_;
    this->blockPerCore_ = Ops::Base::FloorDiv(totalOutElements, this->notVeryImportantProcessCoreNums_);
    this->blockTailCore_ = totalOutElements - this->blockPerCore_ * this->notVeryImportantProcessCoreNums_;
    OP_LOGD("NLLLossGrad", "Get totalOutElements=%ld, notVeryImportantProcessCoreNums_=%ld, blockPerCore_=%ld, blockTailCore_=%ld",
        totalOutElements, this->notVeryImportantProcessCoreNums_, this->blockPerCore_, this->blockTailCore_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::GenerateTilingKey()
{
    // 校验self输入的类型为浮点类型的fp32 bf16 fp16
    auto paramsDtype = context_->GetInputDesc(0)->GetDataType();
    if (paramsDtype != ge::DT_FLOAT && paramsDtype != ge::DT_BF16 && paramsDtype != ge::DT_FLOAT16) {
        OP_LOGE("NLLLossGrad", "ValuesDtype = %s not supported.", Ops::Base::ToString(paramsDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    // 校验target输入的类型是否为整型 int64 int32 uint8
    auto targetDtype = context_->GetInputDesc(INPUT_TARGET_IDX)->GetDataType();
    if (targetDtype != ge::DT_INT64 && targetDtype != ge::DT_INT32 && targetDtype != ge::DT_UINT8) {
        OP_LOGE("NLLLossGrad", "Target type = %s not supported.", Ops::Base::ToString(targetDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    
    // 生成Tilingkey
    tilingKey_ = GET_TPL_TILING_KEY(schId_, reduction_, idxInt32_);
    OP_LOGI("NLLLossGrad", "schId is %ld, reduction is %ld, idxInt32 is %ld, tilingKey is %ld", schId_, reduction_, idxInt32_, tilingKey_);

    return ge::GRAPH_SUCCESS;
}

uint64_t NLLLossGradSimtTiling::GetTilingKey() const
{
    return tilingKey_;
}

ge::graphStatus NLLLossGradSimtTiling::GetWorkspaceSize()
{
    size_t* workspace = context_->GetWorkspaceSizes(1);
    workspace[0] = ASCENDC_TOOLS_WORKSPACE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::PostTiling()
{
    int64_t sizeOfNHW = batchNum_ * height_ * width_; // height width 初始化为1, 1维和2维不影响计算结果
    int64_t veryImportantProcessCoreNums = sizeOfNHW < aivCoreNum_ ? sizeOfNHW : aivCoreNum_;
    computeBlockPerCore_ = Ops::Base::FloorDiv(sizeOfNHW, veryImportantProcessCoreNums);
    computeBlockTailCore_ = sizeOfNHW - computeBlockPerCore_ * veryImportantProcessCoreNums;

    tilingData_.set_veryImportantProcessCoreNums(static_cast<uint32_t>(veryImportantProcessCoreNums));
    tilingData_.set_notVeryImportantProcessCoreNums(static_cast<uint32_t>(notVeryImportantProcessCoreNums_));
    tilingData_.set_blockPerCore(blockPerCore_);
    tilingData_.set_blockTailCore(blockTailCore_);
    tilingData_.set_computeBlockPerCore(computeBlockPerCore_);
    tilingData_.set_computeBlockTailCore(computeBlockTailCore_);

    context_->SetBlockDim(notVeryImportantProcessCoreNums_); // 不参与计算的分核数一定大于等于参与计算的

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    context_->SetLocalMemorySize(ubSizePlatForm - DCACHE_SIZE);
    context_->SetScheduleMode(BATCH_MODE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NLLLossGradTiling(gert::TilingContext *context) {
  auto compile_info = reinterpret_cast<const NLLLossGradCompileInfo *>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  OP_LOGD("NLLLossGrad", "Tiling4NLLLossGrad dsl compile_info is Null, running Simt tiling.");
  NLLLossGradSimtTiling tilingObj(context);
  tilingObj.maxThread_ = compile_info->max_thread;
  tilingObj.coreNum_ = compile_info->core_num;
  return tilingObj.DoTiling();
}

ge::graphStatus TilingPrepareNLLLossGradForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD("NLLLossGrad", "Start init NLLLossGrad AscendC Tiling.");
    auto compile_info = context->GetCompiledInfo<NLLLossGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compile_info->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compile_info->core_num <= 0),
                    OP_LOGE("NLLLossGrad", "Failed to get core num."),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compile_info->ub_size = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compile_info->ub_size <= 0),
                    OP_LOGE("NLLLossGrad", "Failed to get ub size."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NLLLossGradParse(gert::TilingParseContext *context) {
  auto compile_info = context->GetCompiledInfo<NLLLossGradCompileInfo>();
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  compile_info->max_thread = Ops::Base::GetSimtMaxThreadNum<gert::TilingParseContext>(context);
  TilingPrepareNLLLossGradForAscendC(context);
  OP_LOGD("NLLLossGrad", "AscendC TilingPrepare4NLLLossGrad Simt Mode success!");
  return ge::GRAPH_SUCCESS;
}

// register tiling interface of the NLLLossGrad op.
IMPL_OP_OPTILING(NLLLossGrad).Tiling(NLLLossGradTiling).TilingParse<NLLLossGradCompileInfo>(NLLLossGradParse);
}  // namespace optiling
