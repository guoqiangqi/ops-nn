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
 * \file foreach_erfc_tiling_arch35.cpp
 * \brief Tiling implementation for foreach_erfc operator (arch35).
 */

#include <algorithm>
#include "util/math_util.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "graph/utils/type_utils.h"
#include "foreach_erfc_tiling_arch35.h"
#include "foreach/foreach_erfc/op_kernel/arch35/foreach_erfc_scalar_tiling.h"

using namespace AscendC;

namespace optiling {
namespace {
constexpr int64_t INPUT_IDX = 0;
constexpr size_t MAX_DIM_NUM = 8U;
// 与 FOREACH 家族一致的粗粒度参考：每核至少处理 4096B 的数据块。
constexpr int64_t ERFC_FLAT_COARSE_BLOCK_BYTES = 4096;
// 给 Erfc 逐 repeat 尾部访问与 TPipe 对齐留出的 UB 余量。
constexpr int64_t ERFC_UB_RESERVE_BYTES = 512;
constexpr int64_t ERFC_UB_DOUBLE_BUFFER = 2;
constexpr int64_t ERFC_BUFFER_FLOWS = 2; // 输入 + 输出

static bool IsSupportedInputDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

static ge::graphStatus ValidateForeachErfc(gert::TilingContext* context, int32_t tensorNum)
{
    // 校验 x 与 y 的 Tensor 数量一致
    OP_CHECK_IF(context->GetComputeNodeOutputNum() != static_cast<uint64_t>(tensorNum),
                OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                    context->GetNodeName(), "x and y",
                    (std::to_string(tensorNum) + " and " + std::to_string(context->GetComputeNodeOutputNum())).c_str(),
                    "The tensor nums in {x, y} must be the same"),
                return ge::GRAPH_FAILED);

    ge::DataType listDtype = ge::DT_UNDEFINED;
    for (int32_t i = 0; i < tensorNum; i++) {
        auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX, i);
        // 校验 x 的 desc 非空
        OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context, "x[%d] descriptor is null", i), return ge::GRAPH_FAILED);
        auto inputShape = context->GetDynamicInputShape(INPUT_IDX, i);
        // 校验 x 的 shape 非空
        OP_CHECK_IF(inputShape == nullptr, OP_LOGE(context, "x[%d] shape is null", i), return ge::GRAPH_FAILED);
        const gert::Shape& inputStorageShape = inputShape->GetStorageShape();
        // 校验 x 的维度不超过 8 维
        OP_CHECK_IF(inputStorageShape.GetDimNum() > MAX_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(inputStorageShape.GetDimNum()).c_str(),
                        ("The shape dim of the " + std::to_string(i) +
                         "th tensor in the tensor list should be less than or equal to " + std::to_string(MAX_DIM_NUM))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        // 校验 x 的元素数非负（GetShapeSize 溢出时返回 INT64_MIN 哨兵，一并拦截）
        OP_CHECK_IF(inputStorageShape.GetShapeSize() < 0,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context->GetNodeName(), "x", std::to_string(inputStorageShape.GetShapeSize()).c_str(),
                        ("The shape size of the " + std::to_string(i) +
                         "th tensor in the tensor list must be 0 or a positive number")
                            .c_str()),
                    return ge::GRAPH_FAILED);
        ge::DataType inputDtype = inputDesc->GetDataType();
        // 校验 x 的 dtype 在支持范围内
        OP_CHECK_IF(!IsSupportedInputDtype(inputDtype),
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                              ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
                                              "DT_FLOAT, DT_FLOAT16 or DT_BF16"),
                    return ge::GRAPH_FAILED);
        if (listDtype == ge::DT_UNDEFINED) {
            listDtype = inputDtype;
        } else {
            // 校验 x 列表内各 Tensor 的 dtype 一致
            OP_CHECK_IF(inputDtype != listDtype,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            context->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
                            ("The dtypes of all tensors in the tensor list must be the same. "
                             "Currently, the dtype of the " +
                             std::to_string(i) + "th tensor is inconsistent with that (" +
                             ge::TypeUtils::DataTypeToSerialString(listDtype) + ") of other tensors")
                                .c_str()),
                        return ge::GRAPH_FAILED);
        }

        auto outputDesc = context->GetOutputDesc(i);
        // 校验 y 的 desc 非空
        OP_CHECK_IF(outputDesc == nullptr, OP_LOGE(context, "y[%d] descriptor is null", i), return ge::GRAPH_FAILED);
        auto outputShape = context->GetOutputShape(i);
        // 校验 y 的 shape 非空
        OP_CHECK_IF(outputShape == nullptr, OP_LOGE(context, "y[%d] shape is null", i), return ge::GRAPH_FAILED);
        // 校验 y 的 dtype 与 x 一致
        OP_CHECK_IF(
            outputDesc->GetDataType() != listDtype,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context->GetNodeName(), "y", ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType()).c_str(),
                "The dtype of y must be the same as x"),
            return ge::GRAPH_FAILED);
        const gert::Shape& outputStorageShape = outputShape->GetStorageShape();
        // 校验 y 的 shape size 不小于对应位置的 x（与 arch22 公共校验口径一致：仅拒绝 y 小于 x）
        OP_CHECK_IF(inputStorageShape.GetShapeSize() > outputStorageShape.GetShapeSize(),
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context->GetNodeName(), "x and y",
                        (std::to_string(inputStorageShape.GetShapeSize()) + " and " +
                         std::to_string(outputStorageShape.GetShapeSize()))
                            .c_str(),
                        ("The shape size of " + std::to_string(i) +
                         "th tensor in tensor list y should be greater than or equal to that of the tensor "
                         "in the same position of the another tensor list x")
                            .c_str()),
                    return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4ForeachErfc(gert::TilingContext* context)
{
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingParseForForeachErfc([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

ge::graphStatus ForeachErfcRegbaseTiling::GetShapeAttrsInfo()
{
    // 基类负责解析 tensor list 的 shape/dtype/元素数并写入 totalDataCount_ / totalTensorCount_。
    ge::graphStatus status = ForeachRegbaseTiling::GetShapeAttrsInfo();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    OP_CHECK_IF(static_cast<int32_t>(totalTensorCount_) > MAX_TENSOR_NUM_FOREACH_ERFC,
                OP_LOGE_FOR_INVALID_TENSORNUM(
                    context_->GetNodeName(), "x", static_cast<int64_t>(totalTensorCount_),
                    ("within the range [0, " + std::to_string(MAX_TENSOR_NUM_FOREACH_ERFC) + "]").c_str()),
                return ge::GRAPH_FAILED);
    // 保留 arch35 既有的输入合法性校验（tensor 数量、dtype、维度、shape size、y>=x）。
    return ValidateForeachErfc(context_, static_cast<int32_t>(totalTensorCount_));
}

ge::graphStatus ForeachErfcRegbaseTiling::DoOpTiling()
{
    OP_CHECK_IF(CheckOutput() != ge::GRAPH_SUCCESS, OP_LOGE(context_, "check output info failed."),
                return ge::GRAPH_FAILED);
    const int64_t sizePerElem = ge::GetSizeByDataType(dataType_);
    OP_CHECK_IF(sizePerElem <= 0, OP_LOGE(context_, "The datatype size is neg: %ld.", sizePerElem),
                return ge::GRAPH_FAILED);

    bool allScalar = totalTensorCount_ > 0;
    for (uint16_t i = 0; i < totalTensorCount_; ++i) {
        allScalar = allScalar && tensorDataCountList_[i] == 1;
    }
    // A single SIMT warp avoids queue setup for short scalar lists.
    // Longer lists retain the parallel RegBase route instead of serial warp iterations.
    if (allScalar && totalTensorCount_ <= 32 &&
        platform_ascendc::PlatformAscendC(context_->GetPlatformInfo()).GetSocVersion() ==
                         platform_ascendc::SocVersion::ASCEND950) {
        numBlocks_ = 1;
        // The scalar route owns no UB tile. Reuse this private payload field
        // with a flag, preserving the shared tiling layout and dtype keys.
        foreachSoloTilingData_.set_inputsTensorUbSize(FOREACH_ERFC_SCALAR_FLAG | totalTensorCount_);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t aivCoreNum = std::max<int64_t>(static_cast<int64_t>(aicoreParams_.numBlocks), 1);
    const int64_t tensorCount = std::max<int64_t>(static_cast<int64_t>(totalTensorCount_), 1);
    const int64_t totalElements = totalDataCount_;

    int64_t elementsPerBlock = 1;
    if (totalElements == 0) {
        // 空列表 / 总量 0：单核、无任何 DMA（kernel 侧据 startOffset > endOffset 直接返回）。
        numBlocks_ = 1;
        tensorStartList_[0] = 0;
        tensorEndList_[0] = 0;
        tensorStartOffsetList_[0] = 0;
        tensorEndOffsetList_[0] = -1;
    } else {
        // 分核粒度：elementsPerBlock = clamp(4096/sizeof(T), 1, ceilDiv(total, min(aivCore, tensorCount)))，
        // 使 tiny tensor list 也能按元素级粒度摊到多核，而大 case 仍以 4096B 块为粒度。
        const int64_t lanes = std::max<int64_t>(std::min<int64_t>(aivCoreNum, tensorCount), 1);
        const int64_t perCoreCeil = Ops::Base::CeilDiv(totalElements, lanes);
        const int64_t coarsestPerBlock = ERFC_FLAT_COARSE_BLOCK_BYTES / sizePerElem;
        elementsPerBlock = std::clamp<int64_t>(coarsestPerBlock, 1, std::max<int64_t>(perCoreCeil, 1));

        const int64_t blockCount = Ops::Base::CeilDiv(totalElements, elementsPerBlock);
        numBlocks_ = std::min<int64_t>(aivCoreNum, static_cast<int64_t>(MAX_CORE_CONT_950));
        numBlocks_ = std::min<int64_t>(numBlocks_, blockCount);
        numBlocks_ = std::max<int64_t>(numBlocks_, 1);
        AssignFlatRangeToEachCore(numBlocks_, elementsPerBlock);
    }

    foreachSoloTilingData_.set_tensorDataCountList(tensorDataCountList_);
    foreachSoloTilingData_.set_tensorStartList(tensorStartList_);
    foreachSoloTilingData_.set_tensorEndList(tensorEndList_);
    foreachSoloTilingData_.set_tensorStartOffsetList(tensorStartOffsetList_);
    foreachSoloTilingData_.set_tensorEndOffsetList(tensorEndOffsetList_);

    // UB 预算：输入 depth2 + 输出 depth2（bf16 另加 fp32 scratch depth2）。
    int64_t ubSizePerNumber = sizePerElem * ERFC_UB_DOUBLE_BUFFER * ERFC_BUFFER_FLOWS;
    if (dataType_ == ge::DT_BF16) {
        ubSizePerNumber += static_cast<int64_t>(sizeof(float)) * ERFC_UB_DOUBLE_BUFFER;
    }
    const int64_t ubSizeCanUse = std::max<int64_t>(static_cast<int64_t>(aicoreParams_.ubSize) - ERFC_UB_RESERVE_BYTES,
                                                  0);
    const int64_t blockSize = Ops::Base::GetUbBlockSize(context_);
    int64_t inputsTensorUbSize = ubSizeCanUse / ubSizePerNumber;
    inputsTensorUbSize = Ops::Base::FloorAlign(inputsTensorUbSize * sizePerElem, blockSize) / sizePerElem;
    OP_CHECK_IF(inputsTensorUbSize < 1,
                OP_LOGE(context_, "invalid inputsTensorUbSize=%ld (ubSize=%lu, ubSizePerNumber=%ld).",
                        inputsTensorUbSize, aicoreParams_.ubSize, ubSizePerNumber),
                return ge::GRAPH_FAILED);
    foreachSoloTilingData_.set_inputsTensorUbSize(static_cast<uint32_t>(inputsTensorUbSize));

    OP_LOGI(context_,
            "foreach_erfc flat tiling: dtypeSize=%ld total=%ld tensorCount=%d blockDim=%ld elementsPerBlock=%ld "
            "inputsTensorUbSize=%ld.",
            sizePerElem, totalElements, static_cast<int32_t>(totalTensorCount_), numBlocks_, elementsPerBlock,
            inputsTensorUbSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ForeachErfcRegbaseTiling::PostTiling()
{
    const auto status = ForeachRegbaseTiling::PostTiling();
    if (status != ge::GRAPH_SUCCESS) return status;
    if ((foreachSoloTilingData_.get_inputsTensorUbSize() & FOREACH_ERFC_SCALAR_FLAG) != 0) {
        return context_->SetLocalMemorySize(0);
    }
    return ge::GRAPH_SUCCESS;
}

void ForeachErfcRegbaseTiling::AssignFlatRangeToEachCore(int64_t needCoreNum, int64_t elementsPerBlock)
{
    const int64_t blockCount = Ops::Base::CeilDiv(totalDataCount_, elementsPerBlock);
    const int64_t baseBlocks = blockCount / needCoreNum;
    const int64_t remainder = blockCount % needCoreNum;
    int64_t flatCursor = 0;
    int64_t consumedElems = 0;
    uint16_t tensorIdx = 0;

    for (int64_t core = 0; core < needCoreNum; ++core) {
        const int64_t coreBlocks = baseBlocks + ((core < remainder) ? 1 : 0);
        if (coreBlocks <= 0 || flatCursor >= totalDataCount_) {
            tensorStartList_[core] = 0;
            tensorEndList_[core] = 0;
            tensorStartOffsetList_[core] = 0;
            tensorEndOffsetList_[core] = -1;
            continue;
        }
        const int64_t startFlat = flatCursor;
        const int64_t endFlat = std::min<int64_t>(startFlat + coreBlocks * elementsPerBlock, totalDataCount_) - 1;

        while (tensorIdx < totalTensorCount_ && startFlat >= consumedElems + tensorDataCountList_[tensorIdx]) {
            consumedElems += tensorDataCountList_[tensorIdx];
            ++tensorIdx;
        }
        tensorStartList_[core] = tensorIdx;
        tensorStartOffsetList_[core] = startFlat - consumedElems;

        int64_t endConsumed = consumedElems;
        uint16_t endIdx = tensorIdx;
        while (endIdx < totalTensorCount_ && endFlat >= endConsumed + tensorDataCountList_[endIdx]) {
            endConsumed += tensorDataCountList_[endIdx];
            ++endIdx;
        }
        tensorEndList_[core] = (endIdx < totalTensorCount_) ? endIdx : static_cast<uint16_t>(totalTensorCount_ - 1);
        tensorEndOffsetList_[core] = endFlat - endConsumed;

        flatCursor = endFlat + 1;
    }
}

// 与 foreach_utils/op_host/foreach_regbase_tiling.cpp 的 TPL_REGISTER_PRIORITY 同值（30000），
// 只注册 erfc 自己的私有子类，不改公共模板注册表。
REGISTER_OPS_TILING_TEMPLATE(ForeachErfc, ForeachErfcRegbaseTiling, 30000);

IMPL_OP_OPTILING(ForeachErfc)
    .Tiling(Tiling4ForeachErfc)
    .TilingParse<ForeachErfcCompileInfo>(TilingParseForForeachErfc);

} // namespace optiling
