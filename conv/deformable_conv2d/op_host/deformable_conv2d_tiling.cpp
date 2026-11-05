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
 * \file deformable_conv2d_tiling.cpp
 * \brief
 */

#include "graph/utils/type_utils.h"
#include <limits>
#include <string>
#include <vector>
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "deformable_conv2d_tiling.h"

namespace {
void ReportConvolutionTilingFailure(const char* opName, const std::string& reason)
{
    const char* safeOpName = opName == nullptr ? "Convolution" : opName;
    OP_LOGE_WITHOUT_REPORT(safeOpName, "%s", reason.c_str());
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {safeOpName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
}
const char* DeformableNodeName(const gert::TilingContext* context)
{
    const char* name = context == nullptr ? nullptr : context->GetNodeName();
    return name == nullptr ? "DeformableConv2d" : name;
}

std::string DeformableShapeText(const gert::Shape& shape)
{
    std::string text = "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i != 0) {
            text += ", ";
        }
        text += std::to_string(shape.GetDim(i));
    }
    return text + "]";
}

bool CheckedDeformableOutputDim(int64_t input, int64_t before, int64_t after, int64_t effectiveKernel, int64_t stride,
                                int64_t& output)
{
    int64_t numerator = 0;
    if (__builtin_add_overflow(input, before, &numerator) || __builtin_add_overflow(numerator, after, &numerator) ||
        __builtin_sub_overflow(numerator, effectiveKernel, &numerator)) {
        return false;
    }
    return !__builtin_add_overflow(numerator / stride, int64_t{1}, &output);
}

void ReportDeformableListSize(const char* opName, const char* param, size_t actual, size_t expected)
{
    const std::string size = std::to_string(actual);
    const std::string reason = "Required size=" + std::to_string(expected);
    OP_LOGE_WITHOUT_REPORT(opName, "%s size=%zu; %s", param, actual, reason.c_str());
    const std::vector<const char*> keys = {"param_name", "op_name", "incorrect_size", "reason"};
    const std::vector<const char*> values = {param, opName, size.c_str(), reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ0038", keys, values);
}
} // namespace

namespace optiling {
constexpr int32_t INPUT_TENSOR_NUM = 3;
constexpr int32_t INDEX_ZERO = 0;
constexpr int32_t INDEX_ONE = 1;
constexpr int32_t INDEX_TWO = 2;
constexpr int32_t INDEX_THREE = 3;

constexpr int32_t DIM_FOUR = 4;
constexpr int32_t DIM_ONE = 1;

constexpr uint8_t FLOAT_TYPE = 1;
constexpr uint8_t HALF_TYPE = 2;
constexpr uint8_t BFLOAT_TYPE = 3;
constexpr uint8_t BYTE_LEN_4 = 4;
constexpr uint8_t BYTE_LEN_2 = 2;
constexpr int32_t HALF_BLOCK_NUM = 16;
constexpr int32_t FLOAT_BLOCK_NUM = 8;

constexpr int32_t PADDING_SIZE_CNT = 4;
constexpr int32_t KERNEL_SIZE_CNT = 2;
constexpr int32_t MAX_KERNEL_SIZE = 2048;
constexpr int32_t MAX_MATMUL_K = 65535;
constexpr int32_t INTMAX = 2147483647;

constexpr uint64_t WORK_SPACE_SIZE = 16 * 1024 * 1024;

class DeformableConv2dTiling {
public:
    explicit DeformableConv2dTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunBigKernelTiling();

private:
    uint8_t GetDataTypeSize() const;
    ge::graphStatus GetShapes();
    ge::graphStatus GetAttrs();
    ge::graphStatus GetTCubeTiling();
    void SplitCore(int32_t coreNumPlatform);
    void FillTilingData();

    template <typename T1, typename T2>
    inline auto CeilA2B(T1 a, T2 b) const -> T1;

private:
    DeformableConv2dTilingData tilingData;

    ge::DataType dataType = ge::DT_UNDEFINED;
    gert::TilingContext* tilingContext = nullptr;
    gert::Shape xShape;
    gert::Shape weightShape;
    gert::Shape offsetShape;
    gert::Shape biasShape;

    const gert::RuntimeAttrs* attrs = nullptr;
    const gert::ContinuousVector* kernelSizePtr = nullptr;
    const gert::ContinuousVector* stridePtr = nullptr;
    const gert::ContinuousVector* paddingPtr = nullptr;
    const gert::ContinuousVector* dilationPtr = nullptr;
    const int64_t* groups = nullptr;
    const int64_t* deformableGroups = nullptr;

    bool hasBias = false;
    uint8_t dataTypeSize = BYTE_LEN_4;

    int64_t n = 0;
    int64_t inC = 0;
    int64_t inH = 0;
    int64_t inW = 0;
    int64_t outC = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    int64_t kH = 0;
    int64_t kW = 0;

    int64_t padTop = 0;
    int64_t padBottom = 0;
    int64_t padLeft = 0;
    int64_t padRight = 0;
    int64_t strideH = 0;
    int64_t strideW = 0;
    int64_t dilationH = 0;
    int64_t dilationW = 0;

    int64_t slideSizeW = 0;
    int64_t groupLen = 0;
};

ge::graphStatus DeformableConv2dTiling::RunBigKernelTiling()
{
    if (tilingContext == nullptr) {
        ReportConvolutionTilingFailure("DeformableConv2d", "TilingEntry: context is null; actual=null");
        return ge::GRAPH_FAILED;
    }
    const char* opName = DeformableNodeName(tilingContext);
    auto xTensor = tilingContext->GetInputTensor(INDEX_ZERO);
    auto weightTensor = tilingContext->GetInputTensor(INDEX_ONE);
    auto offsetTensor = tilingContext->GetInputTensor(INDEX_TWO);
    auto biasTensor = tilingContext->GetOptionalInputTensor(INDEX_THREE);
    if (xTensor == nullptr || weightTensor == nullptr || offsetTensor == nullptr) {
        const char* name = xTensor == nullptr ? "x" : (weightTensor == nullptr ? "weight" : "offset");
        OP_LOGE_WITH_INVALID_INPUT(opName, name);
        return ge::GRAPH_FAILED;
    }
    hasBias = (biasTensor != nullptr);

    const char* inputNames[] = {"x", "weight", "offset", "bias"};
    int32_t inputTensorNum = hasBias ? INPUT_TENSOR_NUM + 1 : INPUT_TENSOR_NUM;
    for (int i = 0; i < inputTensorNum; ++i) {
        auto desc = tilingContext->GetInputDesc(i);
        if (desc == nullptr) {
            ReportConvolutionTilingFailure(
                opName, "GetInputDesc(" + std::string(inputNames[i]) + ") returned null; rebuild the tiling context");
            return ge::GRAPH_FAILED;
        }
        const auto dtype = desc->GetDataType();
        if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, inputNames[i],
                                                  ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
                                                  "Supported dtypes are float, float16 and bfloat16");
            return ge::GRAPH_FAILED;
        }
        if (dataType == ge::DT_UNDEFINED) {
            dataType = dtype;
        } else if (dataType != dtype) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                opName, "x and input",
                (ge::TypeUtils::DataTypeToSerialString(dataType) + " and " +
                 ge::TypeUtils::DataTypeToSerialString(dtype))
                    .c_str(),
                ("All input dtypes must match; mismatched input=" + std::string(inputNames[i])).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    attrs = tilingContext->GetAttrs();
    if (attrs == nullptr) {
        ReportConvolutionTilingFailure(opName, "GetAttrs returned null; rebuild the tiling context");
        return ge::GRAPH_FAILED;
    }
    if (GetAttrs() != ge::GRAPH_SUCCESS || GetShapes() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    dataTypeSize = GetDataTypeSize();
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        ReportConvolutionTilingFailure(opName, "GetWorkspaceSizes failed: required count=1, current count=" +
                                                   std::to_string(tilingContext->GetWorkspaceNum()) +
                                                   "; rebuild the workspace holder");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = (n * outH * outW * kH * kW * inC) * dataTypeSize + WORK_SPACE_SIZE;

    auto compileInfo = static_cast<const DeformableConv2dCompileInfo*>(tilingContext->GetCompileInfo());
    if (compileInfo == nullptr) {
        ReportConvolutionTilingFailure(opName, "GetCompileInfo returned null; rebuild platform compile information");
        return ge::GRAPH_FAILED;
    }
    int32_t coreNumPlatform = compileInfo->coreNum;
    if (coreNumPlatform <= 0) {
        ReportConvolutionTilingFailure(
            opName, "Tiling: platform AIC core count=" + std::to_string(coreNumPlatform) + "; required >0");
        return ge::GRAPH_FAILED;
    }
    SplitCore(coreNumPlatform);
    if (GetTCubeTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto raw = tilingContext->GetRawTilingData();
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < tilingData.GetDataSize()) {
        ReportConvolutionTilingFailure(
            opName,
            "Serialization capacity is insufficient: required bytes=" + std::to_string(tilingData.GetDataSize()) +
                ", actual capacity=" + std::to_string(raw == nullptr ? 0 : raw->GetCapacity()) +
                "; rebuild the tiling buffer");
        return ge::GRAPH_FAILED;
    }
    tilingContext->SetBlockDim(coreNumPlatform);
    tilingContext->SetTilingKey(1);
    FillTilingData();
    return ge::GRAPH_SUCCESS;
}

void DeformableConv2dTiling::SplitCore(int32_t coreNumPlatform)
{
    int32_t vecNum = coreNumPlatform + coreNumPlatform;
    if (*deformableGroups * kH * kW > MAX_KERNEL_SIZE) {
        slideSizeW = 1;
        groupLen = MAX_KERNEL_SIZE / (kH * kW);
    } else {
        int32_t blockNum = (dataType == ge::DT_FLOAT) ? FLOAT_BLOCK_NUM : HALF_BLOCK_NUM;
        int64_t ceilSize = CeilA2B(*deformableGroups * kH * kW, blockNum) * blockNum;
        slideSizeW = MAX_KERNEL_SIZE / ceilSize;
        int64_t slideNumW = CeilA2B(outW, slideSizeW);
        slideSizeW = CeilA2B(outW, slideNumW);
        groupLen = *deformableGroups;
    }
    int64_t singleVecNum = vecNum != 0 ? (n * outH) / vecNum : 0;
    int64_t tailVecNum = vecNum != 0 ? (n * outH) % vecNum : 0;

    tilingData.set_slideSizeW(slideSizeW);
    tilingData.set_groupLen(groupLen);
    tilingData.set_singleVecNum(singleVecNum);
    tilingData.set_tailVecNum(tailVecNum);
}

ge::graphStatus DeformableConv2dTiling::GetTCubeTiling()
{
    auto mmDataType = static_cast<matmul_tiling::DataType>(dataType);
    matmul_tiling::MatmulApiTiling mmTiling;
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, false);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, true);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
    mmTiling.SetOrgShape(outC / *groups, outW, kH * kW * inC / *groups);
    mmTiling.SetShape(outC / *groups, outW, kH * kW * inC / *groups);
    if (mmTiling.GetTiling(tilingData.mmTilingData) == -1) {
        ReportConvolutionTilingFailure(DeformableNodeName(tilingContext),
                                       "MatmulApiTiling::GetTiling returned -1: M=" + std::to_string(outC / *groups) +
                                           ", N=" + std::to_string(outW) +
                                           ", K=" + std::to_string(kH * kW * inC / *groups) +
                                           ", dtype=" + ge::TypeUtils::DataTypeToSerialString(dataType) +
                                           "; check matrix tiling/platform resource configuration");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void DeformableConv2dTiling::FillTilingData()
{
    tilingData.set_n(n);
    tilingData.set_inC(inC);
    tilingData.set_inH(inH);
    tilingData.set_inW(inW);
    tilingData.set_outC(outC);
    tilingData.set_outH(outH);
    tilingData.set_outW(outW);
    tilingData.set_kH(kH);
    tilingData.set_kW(kW);

    tilingData.set_padTop(padTop);
    tilingData.set_padLeft(padLeft);
    tilingData.set_strideH(strideH);
    tilingData.set_strideW(strideW);
    tilingData.set_dilationH(dilationH);
    tilingData.set_dilationW(dilationW);
    tilingData.set_deformableGroups(*deformableGroups);
    tilingData.set_groups(*groups);
    tilingData.set_hasBias(hasBias);

    tilingData.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(),
                            tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
}

ge::graphStatus DeformableConv2dTiling::GetAttrs()
{
    const char* opName = DeformableNodeName(tilingContext);
    size_t idx = 0;
    kernelSizePtr = attrs->GetAttrPointer<gert::ContinuousVector>(idx++);
    stridePtr = attrs->GetAttrPointer<gert::ContinuousVector>(idx++);
    paddingPtr = attrs->GetAttrPointer<gert::ContinuousVector>(idx++);
    dilationPtr = attrs->GetAttrPointer<gert::ContinuousVector>(idx++);
    groups = attrs->GetAttrPointer<int64_t>(idx++);
    deformableGroups = attrs->GetAttrPointer<int64_t>(idx++);
    if (kernelSizePtr == nullptr || stridePtr == nullptr || paddingPtr == nullptr) {
        const char* name = kernelSizePtr == nullptr ? "kernel_size" : (stridePtr == nullptr ? "stride" : "padding");
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, name, "Required attribute is missing");
        return ge::GRAPH_FAILED;
    }
    if (dilationPtr == nullptr || groups == nullptr || deformableGroups == nullptr) {
        ReportConvolutionTilingFailure(
            opName,
            "Defaulted dilation/groups/deformable_groups attribute storage is missing; rebuild runtime attributes");
        return ge::GRAPH_FAILED;
    }
    const gert::ContinuousVector* lists[] = {kernelSizePtr, stridePtr, paddingPtr, dilationPtr};
    const char* names[] = {"kernel_size", "stride", "padding", "dilation"};
    const size_t sizes[] = {KERNEL_SIZE_CNT, DIM_FOUR, PADDING_SIZE_CNT, DIM_FOUR};
    for (size_t i = 0; i < 4; ++i) {
        if (lists[i]->GetSize() != sizes[i]) {
            ReportDeformableListSize(opName, names[i], lists[i]->GetSize(), sizes[i]);
            return ge::GRAPH_FAILED;
        }
    }
    if (*groups <= 0 || *deformableGroups <= 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            opName, "groups, deformable_groups",
            (std::to_string(*groups) + ", " + std::to_string(*deformableGroups)).c_str(),
            "groups and deformable_groups must be positive");
        return ge::GRAPH_FAILED;
    }
    const int64_t* kernelSize = static_cast<const int64_t*>(kernelSizePtr->GetData());
    kH = kernelSize[0];
    kW = kernelSize[1];
    if (kH <= 0 || kW <= 0 || kH > MAX_KERNEL_SIZE / kW) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "kernel_size", (std::to_string(kH) + ", " + std::to_string(kW)).c_str(),
            ("Kernel dimensions must be positive and their product must not exceed " + std::to_string(MAX_KERNEL_SIZE))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t* stride = static_cast<const int64_t*>(stridePtr->GetData());
    const int64_t* dilation = static_cast<const int64_t*>(dilationPtr->GetData());
    for (int i = 0; i <= 1; ++i) {
        if (stride[i] != 1 || dilation[i] != 1) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                opName, "stride, dilation", (std::to_string(stride[i]) + ", " + std::to_string(dilation[i])).c_str(),
                ("Both values at index " + std::to_string(i) + " must be 1").c_str());
            return ge::GRAPH_FAILED;
        }
    }
    strideH = stride[INDEX_TWO];
    strideW = stride[INDEX_THREE];
    dilationH = dilation[INDEX_TWO];
    dilationW = dilation[INDEX_THREE];
    if (strideH <= 0 || strideW <= 0 || dilationH <= 0 || dilationW <= 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName, "stride, dilation",
                                               (std::to_string(strideH) + ", " + std::to_string(strideW) + "; " +
                                                std::to_string(dilationH) + ", " + std::to_string(dilationW))
                                                   .c_str(),
                                               "Spatial stride and dilation values must be positive");
        return ge::GRAPH_FAILED;
    }
    const int64_t* padding = static_cast<const int64_t*>(paddingPtr->GetData());
    padTop = padding[INDEX_ZERO];
    padBottom = padding[INDEX_ONE];
    padLeft = padding[INDEX_TWO];
    padRight = padding[INDEX_THREE];
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DeformableConv2dTiling::GetShapes()
{
    const char* opName = DeformableNodeName(tilingContext);
    xShape = tilingContext->GetInputShape(INDEX_ZERO)->GetOriginShape();
    weightShape = tilingContext->GetInputShape(INDEX_ONE)->GetOriginShape();
    offsetShape = tilingContext->GetInputShape(INDEX_TWO)->GetOriginShape();
    const gert::Shape* shapes[] = {&xShape, &weightShape, &offsetShape};
    const char* names[] = {"x", "weight", "offset"};
    for (size_t i = 0; i < 3; ++i) {
        if (shapes[i]->GetDimNum() != DIM_FOUR) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName, names[i], std::to_string(shapes[i]->GetDimNum()).c_str(), "4");
            return ge::GRAPH_FAILED;
        }
    }
    n = xShape.GetDim(INDEX_ZERO);
    inH = xShape.GetDim(INDEX_ONE);
    inW = xShape.GetDim(INDEX_TWO);
    inC = xShape.GetDim(INDEX_THREE);
    int64_t inputSpatial = 0;
    if (__builtin_mul_overflow(inH, inW, &inputSpatial) || inputSpatial > INTMAX) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "x", DeformableShapeText(xShape).c_str(),
                                              ("H*W must not exceed " + std::to_string(INTMAX)).c_str());
        return ge::GRAPH_FAILED;
    }
    outC = weightShape.GetDim(INDEX_ZERO);
    if (weightShape.GetDim(INDEX_ONE) != kH || weightShape.GetDim(INDEX_TWO) != kW ||
        weightShape.GetDim(INDEX_THREE) != inC / *groups) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "x, weight", (DeformableShapeText(xShape) + ", " + DeformableShapeText(weightShape)).c_str(),
            ("weight shape must be [outC, kernelH, kernelW, inC/groups]; kernel_size=" + std::to_string(kH) + ", " +
             std::to_string(kW) + ", groups=" + std::to_string(*groups))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t kernelArea = kH * kW; // GetAttrs proved 0 < kernelArea <= MAX_KERNEL_SIZE.
    int64_t matrixK = 0;
    if (__builtin_mul_overflow(kernelArea, inC, &matrixK)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            opName, "x", DeformableShapeText(xShape).c_str(),
            "kernelH*kernelW*inC exceeds int64; reduce the channel/kernel dimensions");
        return ge::GRAPH_FAILED;
    }
    matrixK /= *groups; // GetAttrs proved groups > 0.
    if (matrixK > MAX_MATMUL_K) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "x", DeformableShapeText(xShape).c_str(),
                                              ("kernelH*kernelW*inC/groups=" + std::to_string(matrixK) +
                                               " exceeds maximum matrix K=" + std::to_string(MAX_MATMUL_K))
                                                  .c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t maxDeformableGroups = std::numeric_limits<int64_t>::max() / (3 * kernelArea);
    if (*deformableGroups > maxDeformableGroups) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "deformable_groups", std::to_string(*deformableGroups).c_str(),
            ("3*deformable_groups*kernelH*kernelW exceeds int64; maximum groups for this kernel=" +
             std::to_string(maxDeformableGroups))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t offsetC = 3 * (*deformableGroups) * kernelArea;
    int64_t dilH = 0;
    int64_t dilW = 0;
    if (__builtin_mul_overflow(kH - 1, dilationH, &dilH) || __builtin_add_overflow(dilH, int64_t{1}, &dilH) ||
        __builtin_mul_overflow(kW - 1, dilationW, &dilW) || __builtin_add_overflow(dilW, int64_t{1}, &dilW)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            opName, "kernel_size, dilation",
            (std::to_string(kH) + ", " + std::to_string(kW) + "; " + std::to_string(dilationH) + ", " +
             std::to_string(dilationW))
                .c_str(),
            "Effective kernel dimensions exceed int64; reduce kernel size or dilation");
        return ge::GRAPH_FAILED;
    }
    if (!CheckedDeformableOutputDim(inH, padTop, padBottom, dilH, strideH, outH) ||
        !CheckedDeformableOutputDim(inW, padLeft, padRight, dilW, strideW, outW)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            opName, "x, padding, stride, dilation, kernel_size",
            ("Output dimension calculation exceeds int64; x=" + DeformableShapeText(xShape) + ", padding=" +
             std::to_string(padTop) + ", " + std::to_string(padBottom) + ", " + std::to_string(padLeft) + ", " +
             std::to_string(padRight) + ", effective kernel=" + std::to_string(dilH) + ", " + std::to_string(dilW))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    if (outH <= 0 || outW <= 0) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            opName, "x, kernel_size, stride, padding, dilation",
            ("Calculated output H,W must be positive; actual=" + std::to_string(outH) + ", " + std::to_string(outW))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    if (offsetShape.GetDim(INDEX_ZERO) != n || offsetShape.GetDim(INDEX_ONE) != outH ||
        offsetShape.GetDim(INDEX_TWO) != outW || offsetShape.GetDim(INDEX_THREE) != offsetC) {
        OP_LOGE_FOR_INVALID_SHAPE(opName, "offset", DeformableShapeText(offsetShape).c_str(),
                                  ("[" + std::to_string(n) + ", " + std::to_string(outH) + ", " + std::to_string(outW) +
                                   ", " + std::to_string(offsetC) + "]")
                                      .c_str());
        return ge::GRAPH_FAILED;
    }
    if (hasBias) {
        biasShape = tilingContext->GetInputShape(INDEX_THREE)->GetOriginShape();
        if (biasShape.GetDimNum() != DIM_ONE || biasShape.GetDim(INDEX_ZERO) != outC) {
            OP_LOGE_FOR_INVALID_SHAPE(opName, "bias", DeformableShapeText(biasShape).c_str(),
                                      ("[" + std::to_string(outC) + "]").c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

uint8_t DeformableConv2dTiling::GetDataTypeSize() const
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return BYTE_LEN_4;
        case ge::DT_FLOAT16:
            return BYTE_LEN_2;
        case ge::DT_BF16:
            return BYTE_LEN_2;
        default:
            return BYTE_LEN_4;
    }
}

template <typename T1, typename T2>
inline auto DeformableConv2dTiling::CeilA2B(T1 a, T2 b) const -> T1
{
    return (b != 0) ? (a + b - 1) / b : a;
}

static ge::graphStatus Tiling4DeformableConv2dTiling(gert::TilingContext* context)
{
    DeformableConv2dTiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

static ge::graphStatus TilingPrepareTiling(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        ReportConvolutionTilingFailure("DeformableConv2d", "TilingParse: context is null; actual=null");
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = context->GetCompiledInfo<DeformableConv2dCompileInfo>();
    if (compileInfo == nullptr || context->GetPlatformInfo() == nullptr) {
        ReportConvolutionTilingFailure(context->GetNodeName(),
                                       compileInfo == nullptr ?
                                           "TilingParse: compileInfo is null; rebuild platform compile information" :
                                           "TilingParse: platformInfo is null; reinitialize platform resources");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAic();

    OP_CHECK_IF(compileInfo->coreNum <= 0,
                ReportConvolutionTilingFailure(
                    context->GetNodeName(),
                    "TilingPrepareTiling: platform AIC core count=" + std::to_string(compileInfo->coreNum) +
                        "; required >0. Check platform resource initialization"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DeformableConv2d)
    .Tiling(Tiling4DeformableConv2dTiling)
    .TilingParse<DeformableConv2dCompileInfo>(TilingPrepareTiling);
} // namespace optiling
