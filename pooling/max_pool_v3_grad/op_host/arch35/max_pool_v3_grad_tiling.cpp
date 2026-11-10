/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_v3_grad_tiling.cpp
 * \brief MaxPoolV3Grad tiling 入口(模板注册分发) + 公共校验基类 + SIMT 模板实现
 */

#include "max_pool_v3_grad_tiling.h"

namespace optiling {

using Ops::NN::Optiling::TilingRegistry;

// ==================== 公共辅助 ====================

static bool SubOverflow(int64_t left, int64_t right, int64_t& result)
{
    if ((right > 0 && left < std::numeric_limits<int64_t>::min() + right) ||
        (right < 0 && left > std::numeric_limits<int64_t>::max() + right)) {
        return true;
    }

    result = left - right;
    return false;
}

static int64_t FloorDiv(int64_t dividend, int64_t divisor)
{
    int64_t quotient = dividend / divisor;
    const int64_t remainder = dividend % divisor;

    if (remainder < 0) {
        --quotient;
    }

    return quotient;
}

template <typename ShapeType>
static ge::graphStatus ValidateConcreteShape(gert::TilingContext* context, const ShapeType& shape,
                                             const char* inputName)
{
    if (shape.GetDimNum() != 4) {
        OP_LOGE(context->GetNodeName(), "%s must be a 4D tensor.", inputName);
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            OP_LOGE(context->GetNodeName(), "%s contains a negative or unresolved dimension.", inputName);
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

template <typename ShapeTypeA, typename ShapeTypeB>
static bool IsSameShape(const ShapeTypeA& left, const ShapeTypeB& right)
{
    if (left.GetDimNum() != right.GetDimNum()) {
        return false;
    }

    for (size_t i = 0; i < left.GetDimNum(); ++i) {
        if (left.GetDim(i) != right.GetDim(i)) {
            return false;
        }
    }

    return true;
}

static ge::graphStatus ValidateAttrs(gert::TilingContext* context, const std::string& paddingMode,
                                     const std::string& dataFormat, bool globalPooling, const int64_t* ksize,
                                     const int64_t* strides, const int64_t* pads)
{
    if (dataFormat != "NCHW" && dataFormat != "NHWC") {
        OP_LOGE(context->GetNodeName(), "data_format must be NCHW or NHWC.");
        return ge::GRAPH_FAILED;
    }

    if (paddingMode != "SAME" && paddingMode != "VALID" && paddingMode != "CALCULATED") {
        OP_LOGE(context->GetNodeName(), "padding_mode must be SAME, VALID or CALCULATED.");
        return ge::GRAPH_FAILED;
    }

    const int32_t channelIndex = dataFormat == "NCHW" ? 1 : 3;
    const int32_t heightIndex = dataFormat == "NCHW" ? 2 : 1;
    const int32_t widthIndex = dataFormat == "NCHW" ? 3 : 2;

    if (strides[0] != 1 || strides[channelIndex] != 1) {
        OP_LOGE(context->GetNodeName(), "The N/C dimensions of strides must be 1.");
        return ge::GRAPH_FAILED;
    }

    if (strides[heightIndex] < 1 || strides[heightIndex] > 63 || strides[widthIndex] < 1 || strides[widthIndex] > 63) {
        OP_LOGE(context->GetNodeName(), "The H/W dimensions of strides must be in [1, 63].");
        return ge::GRAPH_FAILED;
    }

    if (!globalPooling) {
        if (ksize[0] != 1 || ksize[channelIndex] != 1) {
            OP_LOGE(context->GetNodeName(), "The N/C dimensions of ksize must be 1.");
            return ge::GRAPH_FAILED;
        }

        if (ksize[heightIndex] < 1 || ksize[heightIndex] > 255 || ksize[widthIndex] < 1 || ksize[widthIndex] > 255) {
            OP_LOGE(context->GetNodeName(), "The H/W dimensions of ksize must be in [1, 255].");
            return ge::GRAPH_FAILED;
        }

        if (paddingMode == "CALCULATED" && (pads[0] < 0 || pads[1] < 0 || pads[2] < 0 || pads[3] < 0)) {
            OP_LOGE(context->GetNodeName(), "pads must be nonnegative under CALCULATED mode.");
            return ge::GRAPH_FAILED;
        }

        // 该约束与正向 MaxPoolV3 保持一致。
        if (paddingMode == "CALCULATED" && (pads[0] >= ksize[heightIndex] || pads[1] >= ksize[heightIndex] ||
                                            pads[2] >= ksize[widthIndex] || pads[3] >= ksize[widthIndex])) {
            OP_LOGE(context->GetNodeName(),
                    "pads must be less than the corresponding ksize under CALCULATED mode, "
                    "ksize H=%ld, W=%ld.",
                    ksize[heightIndex], ksize[widthIndex]);
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

// 单维池化参数推导: 输出尺寸 + 前后 pad
static ge::graphStatus ComputeOneDim(gert::TilingContext* context, int64_t inputSize, int64_t kernelSize,
                                     int64_t stride, const std::string& paddingMode, int64_t explicitPadBefore,
                                     int64_t explicitPadAfter, bool ceilMode, int64_t& effectivePadBefore,
                                     int64_t& effectivePadAfter, int64_t& outputSize)
{
    if (paddingMode == "SAME") {
        outputSize = Ops::Base::CeilDiv(inputSize, stride);

        int64_t outputMinusOne = outputSize > 0 ? outputSize - 1 : 0;
        int64_t coveredSize = 0;
        int64_t requiredSize = 0;
        int64_t totalPadding = 0;
        if (ge::MulOverflow(outputMinusOne, stride, coveredSize) ||
            ge::AddOverflow(coveredSize, kernelSize, requiredSize) ||
            SubOverflow(requiredSize, inputSize, totalPadding)) {
            OP_LOGE(context->GetNodeName(), "Overflow occurred while computing SAME padding.");
            return ge::GRAPH_FAILED;
        }

        totalPadding = std::max(totalPadding, static_cast<int64_t>(0));
        effectivePadBefore = totalPadding / 2;
        effectivePadAfter = totalPadding - effectivePadBefore;
        return ge::GRAPH_SUCCESS;
    }

    int64_t padBefore = 0;
    int64_t padAfter = 0;

    if (paddingMode == "CALCULATED") {
        padBefore = explicitPadBefore;
        padAfter = explicitPadAfter;
    }

    int64_t numerator = 0;
    int64_t inputMinusKernel = 0;

    if (SubOverflow(inputSize, kernelSize, inputMinusKernel) ||
        ge::AddOverflow(inputMinusKernel, padBefore, numerator) || ge::AddOverflow(numerator, padAfter, numerator)) {
        OP_LOGE(context->GetNodeName(), "Overflow occurred while computing the output size.");
        return ge::GRAPH_FAILED;
    }

    // ceil_mode 仅对 CALCULATED 模式生效，与正向 MaxPoolV3 的语义保持一致
    const bool useCeilMode = (paddingMode == "CALCULATED") && ceilMode;
    const int64_t quotient = useCeilMode ? Ops::Base::CeilDiv(numerator, stride) : FloorDiv(numerator, stride);

    if (ge::AddOverflow(quotient, 1, outputSize)) {
        OP_LOGE(context->GetNodeName(), "Overflow occurred while computing the output size.");
        return ge::GRAPH_FAILED;
    }

    // 与正向 MaxPoolV3 一致的 ceil 末窗口回退：若 (outputSize - 1) * stride >= inputSize + padBefore，
    // 末窗口起始位置落在下侧 pad 填充位，该窗口被舍弃，输出尺寸减 1
    if (useCeilMode) {
        int64_t lastWindowStart = 0;
        int64_t inputWithPadBefore = 0;
        if (ge::MulOverflow(outputSize - 1, stride, lastWindowStart) ||
            ge::AddOverflow(inputSize, padBefore, inputWithPadBefore)) {
            OP_LOGE(context->GetNodeName(), "Overflow occurred while computing the output size.");
            return ge::GRAPH_FAILED;
        }
        if (lastWindowStart >= inputWithPadBefore) {
            --outputSize;
        }
    }

    effectivePadBefore = padBefore;
    effectivePadAfter = padAfter;
    // Ceil mode can retain a partial last window even without explicit pads.
    // Include its implicit trailing padding so NHWC reserves the padded input
    // buffer and clips GM loads to the valid input extent.
    if (useCeilMode && outputSize > 0) {
        int64_t lastWindowStart = 0;
        int64_t requiredSize = 0;
        int64_t inputWithPadBefore = 0;
        int64_t requiredPadAfter = 0;
        if (ge::MulOverflow(outputSize - 1, stride, lastWindowStart) ||
            ge::AddOverflow(lastWindowStart, kernelSize, requiredSize) ||
            ge::AddOverflow(inputSize, padBefore, inputWithPadBefore) ||
            SubOverflow(requiredSize, inputWithPadBefore, requiredPadAfter)) {
            OP_LOGE(context->GetNodeName(), "Overflow occurred while computing ceil-mode padding.");
            return ge::GRAPH_FAILED;
        }
        effectivePadAfter = std::max(effectivePadAfter, requiredPadAfter);
    }

    outputSize = std::max(outputSize, static_cast<int64_t>(0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputePoolParams(gert::TilingContext* context, int64_t inputHeight, int64_t inputWidth,
                                         int64_t kernelHeight, int64_t kernelWidth, int64_t strideHeight,
                                         int64_t strideWidth, const std::string& paddingMode, const int64_t* pads,
                                         bool ceilMode, int64_t& padTop, int64_t& padBottom, int64_t& padLeft,
                                         int64_t& padRight, int64_t& outputHeight, int64_t& outputWidth)
{
    if (ComputeOneDim(context, inputHeight, kernelHeight, strideHeight, paddingMode, pads[0], pads[1], ceilMode, padTop,
                      padBottom, outputHeight) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (ComputeOneDim(context, inputWidth, kernelWidth, strideWidth, paddingMode, pads[2], pads[3], ceilMode, padLeft,
                      padRight, outputWidth) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

// ==================== 公共校验基类 ====================

ge::graphStatus MaxPoolV3GradTilingBase::GetPlatformInfo()
{
    fe::PlatFormInfos* platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);

    platform_ascendc::PlatformAscendC platform(platformInfo);

    coreNum_ = platform.GetCoreNumAiv();
    if (coreNum_ <= 0 || coreNum_ > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        OP_LOGE(context_->GetNodeName(), "The AIV core number is invalid.");
        return ge::GRAPH_FAILED;
    }

    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);

    if (ubSize_ <= DCACHE_SIZE) {
        OP_LOGE(context_->GetNodeName(), "UB size must be greater than the reserved DCache size.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradTilingBase::GetShapeAttrsInfo()
{
    auto origInputShapePtr = context_->GetInputShape(ORIG_INPUT_INDEX);
    auto origOutputShapePtr = context_->GetInputShape(ORIG_OUTPUT_INDEX);
    auto gradShapePtr = context_->GetInputShape(GRAD_INDEX);
    auto outGradShapePtr = context_->GetOutputShape(OUT_GRAD_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(context_, origInputShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, origOutputShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outGradShapePtr);

    const auto origInputShape = origInputShapePtr->GetStorageShape();
    const auto origOutputShape = origOutputShapePtr->GetStorageShape();
    const auto gradShape = gradShapePtr->GetStorageShape();
    const auto outGradShape = outGradShapePtr->GetStorageShape();

    if (ValidateConcreteShape(context_, origInputShape, "orig_input") != ge::GRAPH_SUCCESS ||
        ValidateConcreteShape(context_, origOutputShape, "orig_output") != ge::GRAPH_SUCCESS ||
        ValidateConcreteShape(context_, gradShape, "grad") != ge::GRAPH_SUCCESS ||
        ValidateConcreteShape(context_, outGradShape, "out_grad") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (!IsSameShape(origOutputShape, gradShape)) {
        OP_LOGE(context_->GetNodeName(), "grad shape must equal orig_output shape.");
        return ge::GRAPH_FAILED;
    }

    if (!IsSameShape(origInputShape, outGradShape)) {
        OP_LOGE(context_->GetNodeName(), "out_grad shape must equal orig_input shape.");
        return ge::GRAPH_FAILED;
    }

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto ksizeAttr = attrs->GetListInt(ATTR_INDEX_KSIZE);
    auto stridesAttr = attrs->GetListInt(ATTR_INDEX_STRIDES);
    auto padsAttr = attrs->GetListInt(ATTR_INDEX_PADS);

    OP_CHECK_NULL_WITH_CONTEXT(context_, ksizeAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stridesAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padsAttr);

    if (ksizeAttr->GetSize() != ATTR_LIST_SIZE || stridesAttr->GetSize() != ATTR_LIST_SIZE ||
        padsAttr->GetSize() != ATTR_LIST_SIZE) {
        OP_LOGE(context_->GetNodeName(), "ksize, strides and pads must contain four elements.");
        return ge::GRAPH_FAILED;
    }

    const int64_t* ksize = ksizeAttr->GetData();
    const int64_t* strides = stridesAttr->GetData();
    const int64_t* pads = padsAttr->GetData();

    OP_CHECK_NULL_WITH_CONTEXT(context_, ksize);
    OP_CHECK_NULL_WITH_CONTEXT(context_, strides);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pads);

    const char* paddingModeAttr = attrs->GetAttrPointer<char>(ATTR_INDEX_PADDING_MODE);
    const char* dataFormatAttr = attrs->GetAttrPointer<char>(ATTR_INDEX_DATA_FORMAT);
    const bool* globalPoolingAttr = attrs->GetAttrPointer<bool>(ATTR_INDEX_GLOBAL_POOLING);
    const bool* ceilModeAttr = attrs->GetAttrPointer<bool>(ATTR_INDEX_CEIL_MODE);

    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingModeAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dataFormatAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, globalPoolingAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ceilModeAttr);

    const std::string paddingMode(paddingModeAttr);
    const std::string dataFormat(dataFormatAttr);
    const bool globalPooling = *globalPoolingAttr;
    const bool ceilMode = *ceilModeAttr;

    if (ValidateAttrs(context_, paddingMode, dataFormat, globalPooling, ksize, strides, pads) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const int32_t channelIndex = dataFormat == "NCHW" ? 1 : 3;
    const int32_t heightIndex = dataFormat == "NCHW" ? 2 : 1;
    const int32_t widthIndex = dataFormat == "NCHW" ? 3 : 2;

    inputData.inputFormat = dataFormat == "NCHW" ? ge::Format::FORMAT_NCHW : ge::Format::FORMAT_NHWC;
    inputData.ceilMode = ceilMode;
    inputData.inputDtype = context_->GetInputDesc(ORIG_INPUT_INDEX)->GetDataType();

    const int64_t n = origInputShape.GetDim(0);
    const int64_t c = origInputShape.GetDim(channelIndex);
    const int64_t inputHeight = origInputShape.GetDim(heightIndex);
    const int64_t inputWidth = origInputShape.GetDim(widthIndex);

    const int64_t outputN = origOutputShape.GetDim(0);
    const int64_t outputC = origOutputShape.GetDim(channelIndex);
    const int64_t outputHeight = origOutputShape.GetDim(heightIndex);
    const int64_t outputWidth = origOutputShape.GetDim(widthIndex);

    if (n != outputN || c != outputC) {
        OP_LOGE(context_->GetNodeName(), "orig_output N/C dimensions must match orig_input.");
        return ge::GRAPH_FAILED;
    }

    inputData.nX = n;
    inputData.cX = c;
    inputData.hX = inputHeight;
    inputData.wX = inputWidth;
    inputData.nGrad = outputN;
    inputData.cGrad = outputC;
    inputData.hGrad = outputHeight;
    inputData.wGrad = outputWidth;
    inputData.gradShapeSize = static_cast<int64_t>(gradShape.GetShapeSize());
    inputData.inputDataCount = n * c * inputHeight * inputWidth;

    int64_t kernelHeight = ksize[heightIndex];
    int64_t kernelWidth = ksize[widthIndex];
    const int64_t strideHeight = strides[heightIndex];
    const int64_t strideWidth = strides[widthIndex];

    int64_t inputHW = 0;
    int64_t outputHW = 0;
    int64_t nc = 0;
    int64_t totalInputElements = 0;
    int64_t totalOutputElements = 0;

    if (ge::MulOverflow(inputHeight, inputWidth, inputHW) || ge::MulOverflow(outputHeight, outputWidth, outputHW) ||
        ge::MulOverflow(n, c, nc) || ge::MulOverflow(nc, inputHW, totalInputElements) ||
        ge::MulOverflow(nc, outputHW, totalOutputElements)) {
        OP_LOGE(context_->GetNodeName(), "A shape element-count multiplication overflowed.");
        return ge::GRAPH_FAILED;
    }

    if (inputHeight == 0 || inputWidth == 0) {
        if (totalOutputElements != 0) {
            OP_LOGE(context_->GetNodeName(), "orig_output must be empty when the input spatial "
                                             "area is empty.");
            return ge::GRAPH_FAILED;
        }

        if (globalPooling) {
            kernelHeight = inputHeight;
            kernelWidth = inputWidth;
        }
        inputData.hKernel = kernelHeight;
        inputData.wKernel = kernelWidth;
        inputData.hStride = strideHeight;
        inputData.wStride = strideWidth;
        return ge::GRAPH_SUCCESS;
    }

    int64_t padTop = 0;
    int64_t padBottom = 0;
    int64_t padLeft = 0;
    int64_t padRight = 0;
    int64_t computedOutputHeight = 0;
    int64_t computedOutputWidth = 0;

    if (globalPooling) {
        kernelHeight = inputHeight;
        kernelWidth = inputWidth;
        computedOutputHeight = 1;
        computedOutputWidth = 1;
        padTop = 0;
        padBottom = 0;
        padLeft = 0;
        padRight = 0;
    } else if (ComputePoolParams(context_, inputHeight, inputWidth, kernelHeight, kernelWidth, strideHeight,
                                 strideWidth, paddingMode, pads, ceilMode, padTop, padBottom, padLeft, padRight,
                                 computedOutputHeight, computedOutputWidth) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (computedOutputHeight != inputData.hGrad || computedOutputWidth != inputData.wGrad) {
        OP_LOGE(context_->GetNodeName(), "orig_output spatial dimensions do not match "
                                         "the pooling attributes.");
        return ge::GRAPH_FAILED;
    }

    inputData.hKernel = kernelHeight;
    inputData.wKernel = kernelWidth;
    inputData.hStride = strideHeight;
    inputData.wStride = strideWidth;
    inputData.padH = padTop;
    inputData.padHBack = padBottom;
    inputData.padW = padLeft;
    inputData.padWBack = padRight;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradTilingBase::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// ==================== SIMT 模板 ====================

bool MaxPoolV3GradSimtTiling::IsCapable() { return true; }

ge::graphStatus MaxPoolV3GradSimtTiling::DoOpTiling()
{
    const int64_t inputHeight = inputData.hX;
    const int64_t inputWidth = inputData.wX;
    const int64_t outputHeight = inputData.hGrad;
    const int64_t outputWidth = inputData.wGrad;
    const int64_t n = inputData.nX;
    const int64_t c = inputData.cX;

    int64_t inputHW = 0;
    int64_t outputHW = 0;
    int64_t nc = 0;
    int64_t totalInputElements = 0;
    int64_t totalOutputElements = 0;

    if (ge::MulOverflow(inputHeight, inputWidth, inputHW) || ge::MulOverflow(outputHeight, outputWidth, outputHW) ||
        ge::MulOverflow(n, c, nc) || ge::MulOverflow(nc, inputHW, totalInputElements) ||
        ge::MulOverflow(nc, outputHW, totalOutputElements)) {
        OP_LOGE(context_->GetNodeName(), "A shape element-count multiplication overflowed.");
        return ge::GRAPH_FAILED;
    }

    needCoreNum_ = 1;
    if (totalInputElements > 0) {
        const int64_t desiredCoreNum = Ops::Base::CeilDiv(totalInputElements, PER_CORE_MIN_ELEMENTS);

        needCoreNum_ = static_cast<int64_t>(std::min(coreNum_, std::max(desiredCoreNum, static_cast<int64_t>(1))));
    }

    // int32 模板的循环变量为 uint32 且按 gridStride 递增，安全上界需再前移一个 gridStride 防回绕。
    constexpr int64_t MAX_UINT32 = 4294967295LL;
    constexpr int64_t SIMT_THREAD_DIM = 256; // 必须与 kernel 侧 MaxPoolGrad::THREAD_DIM 一致
    const int64_t gridStride = needCoreNum_ * SIMT_THREAD_DIM;
    const int64_t maxUint32LoopCount = MAX_UINT32 + 1 - gridStride;
    const int64_t planeSize = inputHW;
    needInt64Indices_ = planeSize > MAX_INT32 || totalInputElements > maxUint32LoopCount ||
                        totalOutputElements > maxUint32LoopCount;

    *tilingData_ = MaxPoolGradWithArgmaxSimtTilingCommonData{};

    tilingData_->nDim = n;
    tilingData_->cDim = c;
    tilingData_->hInDim = inputHeight;
    tilingData_->wInDim = inputWidth;
    tilingData_->hOutDim = outputHeight;
    tilingData_->wOutDim = outputWidth;
    tilingData_->kSizeH = inputData.hKernel;
    tilingData_->kSizeW = inputData.wKernel;
    tilingData_->stridesH = inputData.hStride;
    tilingData_->stridesW = inputData.wStride;
    tilingData_->padH = inputData.padH;
    tilingData_->padW = inputData.padW;
    tilingData_->dilationH = 1;
    tilingData_->dilationW = 1;
    tilingData_->ceilMode = inputData.ceilMode ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradSimtTiling::GetWorkspaceSize()
{
    const int64_t totalOutputElements = inputData.nGrad * inputData.cGrad * inputData.hGrad * inputData.wGrad;
    const size_t indicesSize = needInt64Indices_ ? static_cast<size_t>(INT64_SIZE) : static_cast<size_t>(INT32_SIZE);
    const int64_t argmaxCount = totalOutputElements;

    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    size_t argmaxWorkspaceSize = 0;
    if (ge::MulOverflow(static_cast<size_t>(argmaxCount), indicesSize, argmaxWorkspaceSize) ||
        ge::AddOverflow(argmaxWorkspaceSize, WS_SYS_SIZE, argmaxWorkspaceSize)) {
        OP_LOGE(context_->GetNodeName(), "The argmax workspace size computation overflowed.");
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = argmaxWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradSimtTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(needCoreNum_));

    // kernel 的 Process() 中有 SyncAll()，必须 batch mode 保证 block 同时启动，否则跨 block 同步死锁。
    context_->SetScheduleMode(BATCH_MODE);

    const uint64_t localMemorySize = ubSize_ - DCACHE_SIZE;
    if (localMemorySize > std::numeric_limits<uint32_t>::max()) {
        OP_LOGE(context_->GetNodeName(), "The local memory size exceeds uint32_t.");
        return ge::GRAPH_FAILED;
    }
    if (context_->SetLocalMemorySize(static_cast<uint32_t>(localMemorySize)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "SetLocalMemorySize failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPoolV3GradSimtTiling::GetTilingKey() const
{
    const uint32_t kernelMode = TPL_SIMT_KERNEL;
    const uint32_t format = inputData.inputFormat == ge::Format::FORMAT_NHWC ? TPL_NHWC_FORMAT : TPL_NCHW_FORMAT;
    const uint32_t indicesDtype = needInt64Indices_ ? TPL_INT64 : TPL_INT32;
    const uint32_t isCheckRange = TPL_NO_CHECK_RANGE;
    return GET_TPL_TILING_KEY(kernelMode, format, indicesDtype, isCheckRange);
}

// ==================== 入口 ====================

static ge::graphStatus Tiling4MaxPoolV3Grad(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4MaxPoolV3Grad(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolV3Grad", MaxPoolV3GradSimtTiling, 6);

IMPL_OP_OPTILING(MaxPoolV3Grad)
    .Tiling(Tiling4MaxPoolV3Grad)
    .TilingParse<MaxPoolV3GradCompileInfo>(TilingPrepare4MaxPoolV3Grad);

} // namespace optiling
