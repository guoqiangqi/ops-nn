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
#include "aclnn_sparse4to2quant_matmul.h"

#include <cstdlib>
#include <vector>
#include <map>
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "util/math_util.h"

using Ops::Base::CeilDiv;
using std::map;
using std::vector;

// TODO: fix compile warning

namespace {
static const size_t SHAPE_DIM = 2;
static const int64_t SPARSE_MULTI = 2;
static const size_t SPARSE_INDEX_MULTI = 4;
static const size_t SPARSE_ATOMIC_SIZE = 8; // 8个数输出一个index
static const size_t INDEX_C0_SIZE = 8;
static const size_t NZ_DIM = 4;
static const int64_t NZ_C0_SIZE = 16;
static const int64_t NZ_K0_INT8_SIZE = 32;
struct DenseParam {
    uint64_t firstIndex = 0;
    uint64_t secondIndex = 0;
    uint8_t weightIndexValue = 0;
};
static const map<std::string, DenseParam> SPARSE_MAP{
    {"0000", {0UL, 0UL, 0b0}},
    {"0001", {0UL, 3UL, (0b10 << 2) | 0b00}},
    {"0010", {2UL, 3UL, (0b00 << 2) | 0b10}},
    {"0011", {2UL, 3UL, (0b10 << 2) | 0b10}},
    {"0100", {1UL, 2UL, (0b00 << 2) | 0b01}},
    {"0101", {1UL, 3UL, (0b10 << 2) | 0b01}},
    {"0110", {1UL, 2UL, (0b01 << 2) | 0b01}},
    {"1000", {0UL, 1UL, (0b00 << 2) | 0b00}},
    {"1001", {0UL, 3UL, (0b10 << 2) | 0b00}},
    {"1010", {0UL, 2UL, (0b01 << 2) | 0b00}},
    {"1100", {0UL, 1UL, (0b00 << 2) | 0b00}}};

static aclnnStatus CalcSparse4to2ParaSize(
    const aclIntArray* shape, uint64_t& sparseWeightSize, uint64_t& indexSize, vector<int64_t>& sparseWeightShape,
    vector<int64_t>& indexShape)
{
    const aclIntArray& weightShape = *shape;
    OP_CHECK(
        weightShape.Size() == SHAPE_DIM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dimension of shape must be 2"),
        return ACLNN_ERR_PARAM_INVALID);
    const int64_t shapeN = weightShape[0];
    const int64_t shapeK = weightShape[1];
    // TODO k非对齐到8的场景暂不支持
    OP_CHECK(
        shapeK % INDEX_C0_SIZE == 0, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Only support K dim of weight is 8 aligned."),
        return ACLNN_ERR_PARAM_INVALID);
    sparseWeightShape.push_back(CeilDiv(CeilDiv(shapeK, NZ_K0_INT8_SIZE), SPARSE_MULTI)); // ceil(K1 / 2)
    sparseWeightShape.push_back(CeilDiv(shapeN, NZ_C0_SIZE));                             // n1
    sparseWeightShape.push_back(NZ_C0_SIZE);                                              // n0
    sparseWeightShape.push_back(NZ_K0_INT8_SIZE);                                         // k0
    indexShape.push_back(sparseWeightShape[0]);
    indexShape.push_back(sparseWeightShape[1]);
    indexShape.push_back(NZ_C0_SIZE);
    indexShape.push_back(NZ_K0_INT8_SIZE / SPARSE_INDEX_MULTI); // k0 // 4
    sparseWeightSize = 1;
    for (auto value : sparseWeightShape) {
        sparseWeightSize *= value;
    }
    indexSize = sparseWeightSize / SPARSE_INDEX_MULTI;
    return ACLNN_SUCCESS;
}

void ReleaseMalloc(int8_t** sparseWeight, uint8_t** index, int64_t** sparseWeightShape, int64_t** indexShape)
{
    if (*sparseWeight != nullptr) {
        free(*sparseWeight);
        *sparseWeight = nullptr;
    }
    if (*index != nullptr) {
        free(*index);
        *index = nullptr;
    }
    if (*sparseWeightShape != nullptr) {
        free(*sparseWeightShape);
        *sparseWeightShape = nullptr;
    }
    if (*indexShape != nullptr) {
        free(*indexShape);
        *indexShape = nullptr;
    }
}

// TODO:
// bool SetPadWeightAndIndex(bool isMultiBlock, uint64_t dataLength, int8_t* sparseWeight, uint8_t* index)
// {
//     if (isMultiBlock) {
//         for (uint64_t indexOut = 0; indexOut < dataLength; indexOut++) {
//             index[indexOut] = 0;
//             for (uint64_t indexIn = 0; indexIn < SPARSE_INDEX_MULTI; indexIn++) {
//                 sparseWeight[indexOut * SPARSE_INDEX_MULTI + indexIn] = 0;
//             }
//         }
//     }
// }

bool ProcessWeightBlock(
    std::vector<int8_t>& sparseWeightBlock, std::vector<int8_t>& denseWeightBlock, uint8_t& weightIndexBlock)
{
    // 单次计算8个数据，生成4个稠密数据以及一个index
    std::string weightPattern0(""); // 前4个数
    std::string weightPattern1(""); // 后四个数
    for (size_t j = 0; j < SPARSE_INDEX_MULTI; j++) {
        // 低四位
        if (sparseWeightBlock[j] == 0) {
            weightPattern0.append("0");
        } else {
            weightPattern0.append("1");
        }
        // 高四位
        if (sparseWeightBlock[SPARSE_INDEX_MULTI + j] == 0) {
            weightPattern1.append("0");
        } else {
            weightPattern1.append("1");
        }
    }
    auto denseParam0 = SPARSE_MAP.find(weightPattern0);
    auto denseParam1 = SPARSE_MAP.find(weightPattern1);
    if (denseParam0 == SPARSE_MAP.end() || denseParam1 == SPARSE_MAP.end()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data of weight not satisfy 50%% spatsity rate.");
        return false;
    }
    denseWeightBlock.push_back(sparseWeightBlock[denseParam0->second.firstIndex]);
    denseWeightBlock.push_back(sparseWeightBlock[denseParam0->second.secondIndex]);
    denseWeightBlock.push_back(sparseWeightBlock[denseParam1->second.firstIndex + SPARSE_INDEX_MULTI]);
    denseWeightBlock.push_back(sparseWeightBlock[denseParam1->second.secondIndex + SPARSE_INDEX_MULTI]);
    weightIndexBlock =
        (denseParam1->second.weightIndexValue << SPARSE_INDEX_MULTI) | denseParam0->second.weightIndexValue;
    return true;
}

bool SetOneBlockDense(const int8_t* weight, int8_t* sparseWeight, uint8_t* index, const uint64_t& ndOffset)
{
    // TODO k非对齐到8的场景暂不支持
    uint8_t weightIndexBlock = 0;
    std::vector<int8_t> sparseWeightBlock; // 8个数为4选2的一组
    std::vector<int8_t> denseWeightBlock;  // 对应的稠密的4个数
    for (uint64_t i = 0; i < SPARSE_ATOMIC_SIZE; i++) {
        sparseWeightBlock.push_back(weight[i]);
    }
    if (!ProcessWeightBlock(sparseWeightBlock, denseWeightBlock, weightIndexBlock)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data of weight not satisfy 50%% spatsity rate on offset %lu.", ndOffset);
        return false;
    }
    for (uint64_t i = 0; i < SPARSE_INDEX_MULTI; i++) {
        sparseWeight[i] = denseWeightBlock[i];
    }
    *index = weightIndexBlock;
    return true;
}

bool CalParseWeightAndIndex(
    const int8_t* weight, aclIntArray* shape, int8_t* sparseWeight, uint8_t* index, int64_t* sparseWeightShape)
{
    int64_t nDimNzShape = sparseWeightShape[1] * sparseWeightShape[2];
    int64_t nDimNdShape = (*shape)[0];
    uint64_t kDimNdShape = (*shape)[1];

    for (int64_t k1Loop = 0; k1Loop < sparseWeightShape[0]; k1Loop++) { // K1循环
        for (int64_t nLoop = 0; nLoop < nDimNzShape; nLoop++) {            // n1*n0循环
            if (nLoop >= nDimNdShape) {                                    // N维度的padding
                continue;
            }
            for (size_t k0Loop = 0; k0Loop < INDEX_C0_SIZE; k0Loop++) { // 64个数对应稠密矩阵一个C0, 8个数对应一个index
                uint64_t kNdOffset = k1Loop * NZ_K0_INT8_SIZE * SPARSE_MULTI + k0Loop * SPARSE_ATOMIC_SIZE;
                if (kNdOffset >= kDimNdShape) {
                    continue;
                }
                uint64_t ndOffset = nLoop * kDimNdShape + kNdOffset;
                uint64_t sparseWeightOffset =
                    (k1Loop * nDimNzShape + nLoop) * NZ_K0_INT8_SIZE + k0Loop * SPARSE_INDEX_MULTI;
                uint64_t sparseIndexOffset = (k1Loop * nDimNzShape + nLoop) * INDEX_C0_SIZE + k0Loop;

                CHECK_RET(
                    SetOneBlockDense(
                        &weight[ndOffset], &sparseWeight[sparseWeightOffset], &index[sparseIndexOffset], ndOffset),
                    false);
            }
        }
    }

    return true;
}

void SetOutputDims(const vector<int64_t>& shape, int64_t* dims)
{
    // 恒成立
    if (dims != nullptr) {
        for (uint64_t i = 0; i < shape.size(); i++) {
            dims[i] = shape[i];
        }
    }
}
} // namespace

aclnnStatus aclnnTransSparse4to2Para(
    const int8_t* weight, aclIntArray* shape, int8_t** sparseWeight, int64_t** sparseWeightDims,
    uint64_t* sparseWeightDimsNum, uint8_t** index, int64_t** indexDims, uint64_t* indexDimsNum)
{
    CHECK_RET(shape != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(weight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(sparseWeight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(sparseWeightDims != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(sparseWeightDimsNum != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(index != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(indexDims != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(indexDimsNum != nullptr, ACLNN_ERR_INNER_NULLPTR);
    uint64_t sparseWeightSize = 0;
    uint64_t indexSize = 0;
    vector<int64_t> sparseWShape;
    vector<int64_t> idxShape;
    // 计算输出的size以及shape
    auto ret = CalcSparse4to2ParaSize(shape, sparseWeightSize, indexSize, sparseWShape, idxShape);
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Calculate size of sparseWeight and index failed"),
        return ret);
    // align
    *sparseWeight = (int8_t*)calloc(sparseWeightSize, sizeof(int8_t));
    OP_CHECK(
        *sparseWeight != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The *sparseWeight is nullptr."),
        return ACLNN_ERR_INNER_NULLPTR);
    *index = static_cast<uint8_t*>(calloc(indexSize, sizeof(uint8_t)));
    if (*index == nullptr) {
        ReleaseMalloc(sparseWeight, index, sparseWeightDims, indexDims);
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The *index is nullptr.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *sparseWeightDims = static_cast<int64_t*>(calloc(sparseWShape.size(), sizeof(int64_t)));
    if (*sparseWeightDims == nullptr) {
        ReleaseMalloc(sparseWeight, index, sparseWeightDims, indexDims);
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The *sparseWeightDims is nullptr.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *indexDims = static_cast<int64_t*>(calloc(idxShape.size(), sizeof(int64_t)));
    if (*indexDims == nullptr) {
        ReleaseMalloc(sparseWeight, index, sparseWeightDims, indexDims);
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The *indexDims is nullptr.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    SetOutputDims(sparseWShape, *sparseWeightDims);
    SetOutputDims(idxShape, *indexDims);
    if (!CalParseWeightAndIndex(weight, shape, *sparseWeight, *index, *sparseWeightDims)) {
        ReleaseMalloc(sparseWeight, index, sparseWeightDims, indexDims);
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Calculate sparseWeight and index failed");
        return ACLNN_ERR_PARAM_INVALID;
    }

    *sparseWeightDimsNum = sparseWShape.size();
    *indexDimsNum = idxShape.size();
    return ACLNN_SUCCESS;
}