/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file dynamic_stitch_infershape.cc
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

static constexpr size_t DYNAMICSTITCH_IDX_ZERO = 0;
static constexpr size_t DYNAMICSTITCH_IDX_IN_INDICES = 0;
static constexpr size_t DYNAMICSTITCH_IDX_IN_X = 1;
static constexpr size_t DYNAMICSTITCH_IDX_OUT_Y = 0;
static constexpr size_t DYNAMICSTITCH_IDX_ATTR_N = 0;
static constexpr int64_t DYNAMICSTITCH_UNKOWNSHAPE = -2;
static constexpr int64_t DYNAMICSTITCH_UNKNOWNDIM = -1;

static bool IsUnknownRankShape(const std::vector<int64_t>& shape_vec)
{
    if (shape_vec.size() == 1 && shape_vec[0] == DYNAMICSTITCH_UNKOWNSHAPE) {
        return true;
    }
    return false;
}

static bool IsUnKnownShape(const std::vector<int64_t>& shape_vec)
{
    auto found = find(shape_vec.begin(), shape_vec.end(), DYNAMICSTITCH_UNKNOWNDIM);
    return found != shape_vec.end();
}

static bool IsUnknown(const std::vector<int64_t>& shape_vec)
{
    return (IsUnKnownShape(shape_vec) || IsUnknownRankShape(shape_vec));
}

template <typename T>
static std::string ConcatString(const T& arg)
{
    std::ostringstream oss;
    oss << arg;
    return oss.str();
}

template <typename T, typename... Ts>
static std::string ConcatString(const T& arg, const Ts&... arg_left)
{
    std::ostringstream oss;
    oss << arg;
    oss << ConcatString(arg_left...);
    return oss.str();
}

static ge::graphStatus Merge(const int64_t dim1, const int64_t dim2, int64_t& out)
{
    if (dim1 == dim2) {
        out = dim1;
        return GRAPH_SUCCESS;
    }

    if (dim2 == UNKNOWN_DIM) {
        out = dim1;
        return GRAPH_SUCCESS;
    }

    if (dim1 == UNKNOWN_DIM) {
        out = dim2;
        return GRAPH_SUCCESS;
    }

    return GRAPH_FAILED;
}

static ge::graphStatus GetNattrValue(gert::InferShapeContext* context, int64_t& numIndices)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* attrN = attrs->GetAttrPointer<int64_t>(DYNAMICSTITCH_IDX_ATTR_N);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrN);
    numIndices = *attrN;
    OP_CHECK_IF(numIndices < 1,
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString("invalid value", "[", numIndices, "]", " of attr[N], it should be not less than 1.").c_str()),
        return ge::GRAPH_FAILED);
    const auto indicesInfoIndices = context->GetIrInputInstanceInfo(DYNAMICSTITCH_IDX_IN_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesInfoIndices);
    const auto instanceNumIndices = indicesInfoIndices->GetInstanceNum();
    const auto indicesInfoX = context->GetIrInputInstanceInfo(DYNAMICSTITCH_IDX_IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesInfoX);
    const auto instanceNumX = indicesInfoX->GetInstanceNum();
    bool isInvalid =
        (static_cast<size_t>(numIndices) != instanceNumIndices || static_cast<size_t>(numIndices) != instanceNumX ||
         instanceNumIndices != instanceNumX);
    OP_CHECK_IF(isInvalid,
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString(
                "the tensorList size of indices and x must be same of the value of N, now indices'size is: ",
                instanceNumIndices, ", x's size is: ", instanceNumX, ", N's value is: ", numIndices)
                .c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static bool CheckValidShapeSize(const gert::Shape* indicesShape, const gert::Shape* xShape, int32_t& zeroShapeNum)
{
    const int64_t indicesShapeSize = indicesShape->GetShapeSize();
    const int64_t xShapeSize = xShape->GetShapeSize();
    if (indicesShapeSize == DYNAMICSTITCH_UNKOWNSHAPE || xShapeSize == DYNAMICSTITCH_UNKOWNSHAPE) {
        return false;
    }
    if (*indicesShape == gert::Shape({DYNAMICSTITCH_IDX_ZERO})) {
        zeroShapeNum++;
        return false;
    }
    return true;
}

static ge::graphStatus StartWith(
    gert::InferShapeContext* context, const gert::Shape* indicesShape, const gert::Shape* xShape,
    std::vector<int64_t>& dims, const int64_t i)
{
    const size_t indicesDimNum = indicesShape->GetDimNum();
    const size_t xDimNum = xShape->GetDimNum();
    OP_CHECK_IF(indicesDimNum > xDimNum,
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString("the ", i, "th intput[indices]'s dimNum must <= the ", i,
                "th intput[x]'s dimNum, but now is: ", indicesDimNum, " and ", xDimNum)
                .c_str()),
        return ge::GRAPH_FAILED);
    dims.reserve(xDimNum);
    dims.resize(indicesDimNum);
    for (size_t j = 0; j < indicesDimNum; ++j) {
        if (indicesShape->GetDim(j) != DYNAMICSTITCH_UNKNOWNDIM && xShape->GetDim(j) != DYNAMICSTITCH_UNKNOWNDIM &&
            (Merge(xShape->GetDim(j), indicesShape->GetDim(j), dims[j]) != ge::GRAPH_SUCCESS)) {
            OP_LOGE(context->GetNodeName(), "%s",
                ConcatString(
                    "failed to call Merge function to merge the ", i, "th input[indices]'s dim", "[",
                    indicesShape->GetDim(j), "]", "and the ", i, "th input[x]'s dim", "[", xShape->GetDim(j), "]")
                    .c_str());
            return ge::GRAPH_FAILED;
        }
    }
    dims.resize(xDimNum - indicesDimNum);
    for (size_t j = 0; j < xDimNum - indicesDimNum; j++) {
        dims[j] = xShape->GetDim(j + indicesDimNum);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SameExtraShape(
    gert::InferShapeContext* context, gert::Shape& commonShape, const std::vector<int64_t>& dims, const int64_t i)
{
    if (commonShape == gert::Shape({DYNAMICSTITCH_UNKOWNSHAPE})) {
        commonShape.SetDimNum(dims.size());
        for (size_t j = 0; j < dims.size(); j++) {
            commonShape.SetDim(j, dims[j]);
        }
    } else {
        gert::Shape currSuffixShape;
        currSuffixShape.SetDimNum(dims.size());
        for (size_t j = 0; j < dims.size(); j++) {
            currSuffixShape.SetDim(j, dims[j]);
        }
        OP_CHECK_IF(currSuffixShape != commonShape,
            OP_LOGE(context->GetNodeName(), "%s",
                ConcatString("the suffixShape must be same, but now ", i, "th suffixShape is does not same.").c_str()),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetInputConstData(
    gert::InferShapeContext* context, const gert::Shape* indicesShape, int32_t& maxIndex, bool& getAllIndicesData,
    const int64_t i)
{
    auto indicesTensor = context->GetDynamicInputTensor(DYNAMICSTITCH_IDX_IN_INDICES, i);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesTensor);
    auto indicesDtype = indicesTensor->GetDataType();
    OP_CHECK_IF(indicesDtype != ge::DT_INT32,
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString("the indices dtype only support int32, but now get a ", Ops::Base::ToString(indicesDtype)).c_str()),
        return ge::GRAPH_FAILED);
    const int32_t* indicesTensorData = indicesTensor->GetData<int32_t>();
    if (indicesTensorData) {
        for (int64_t j = 0; j < indicesShape->GetShapeSize(); j++) {
            int32_t currValue = static_cast<int32_t>(*(indicesTensorData + j));
            OP_CHECK_IF(currValue < 0,
                OP_LOGE(context->GetNodeName(), "%s",
                    ConcatString("the indices'value must be a positive value, but got ", currValue).c_str()),
                return ge::GRAPH_FAILED);
            maxIndex = std::max(maxIndex, currValue);
        }
    } else {
        getAllIndicesData = false;
    }
    return ge::GRAPH_SUCCESS;
}

static void SetOuputShape(
    gert::Shape* yShape, const bool& getAllIndicesData, const int32_t& maxIndex, const gert::Shape& commonShape)
{
    int64_t outputDim0 = getAllIndicesData ? (static_cast<int64_t>(maxIndex) + 1) : (DYNAMICSTITCH_UNKNOWNDIM);
    size_t outputDimNum = commonShape.GetDimNum() + 1;
    yShape->SetDimNum(outputDimNum);
    yShape->SetDim(DYNAMICSTITCH_IDX_ZERO, outputDim0);
    for (size_t j = 1; j < outputDimNum; j++) {
        yShape->SetDim(j, commonShape.GetDim(j - 1));
    }
}

static ge::graphStatus InferShape4DynamicStitch(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferShape4DynamicStitch enter");
    int64_t numIndices = 0;
    OP_CHECK_IF(GetNattrValue(context, numIndices) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "%s", ConcatString("GetNattrValue failed.").c_str()), return ge::GRAPH_FAILED);
    bool getAllIndicesData = true;
    int32_t maxIndex = -1;
    int32_t zeroShapeNum = 0;
    gert::Shape commonShape({DYNAMICSTITCH_UNKOWNSHAPE});
    auto yShape = context->GetOutputShape(DYNAMICSTITCH_IDX_OUT_Y);
    for (int64_t i = 0; i < numIndices; i++) {
        auto indicesShape = context->GetDynamicInputShape(DYNAMICSTITCH_IDX_IN_INDICES, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
        auto xShape = context->GetDynamicInputShape(DYNAMICSTITCH_IDX_IN_X, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
        if (!CheckValidShapeSize(indicesShape, xShape, zeroShapeNum)) {
            continue;
        }
        std::vector<int64_t> dims;
        OP_CHECK_IF(StartWith(context, indicesShape, xShape, dims, i) != ge::GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "%s", ConcatString("StartWith failed.").c_str()), return ge::GRAPH_FAILED);
        if (IsUnknown(dims)) {
            yShape->SetDimNum(1);
            yShape->SetDim(0, DYNAMICSTITCH_UNKOWNSHAPE);
            return ge::GRAPH_SUCCESS;
        }
        OP_CHECK_IF(
            SameExtraShape(context, commonShape, dims, i) != ge::GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "%s", ConcatString("SameExtraShape failed.").c_str()),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            GetInputConstData(context, indicesShape, maxIndex, getAllIndicesData, i) != ge::GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "%s", ConcatString("GetInputConstData failed.").c_str()),
            return ge::GRAPH_FAILED);
    }
    if (zeroShapeNum == numIndices) {
        gert::Shape outputShape({DYNAMICSTITCH_IDX_ZERO});
        *yShape = outputShape;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(maxIndex >= std::numeric_limits<int32_t>::max(),
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString("the maxIndex must be less than the maximum value of int32, now got ", maxIndex).c_str()),
        return ge::GRAPH_FAILED);
    SetOuputShape(yShape, getAllIndicesData, maxIndex, commonShape);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4DynamicStitch(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4DynamicStitch enter");
    auto xDtype = context->GetDynamicInputDataType(DYNAMICSTITCH_IDX_IN_X, DYNAMICSTITCH_IDX_ZERO);
    context->SetOutputDataType(DYNAMICSTITCH_IDX_OUT_Y, xDtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4DynamicStitch end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DynamicStitch)
    .InputsDataDependency({DYNAMICSTITCH_IDX_IN_INDICES})
    .InferShape(InferShape4DynamicStitch)
    .InferDataType(InferDataType4DynamicStitch);
} // namespace ops
