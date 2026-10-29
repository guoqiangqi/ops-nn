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
 * \file aclnn_index_put_experimental.cpp
 * \brief IndexPut Aclnn file (910b 单算子实现, 对接本工程 IndexPut AIV kernel)
 *
 * 数据流与 index_put_v2 的 aclnnIndexPutExperimental 保持一致(host 职责):
 *   参数检查 -> Contiguous -> 索引解析(None/bool/下标, masks 标记) -> 索引广播
 *   -> 契约构造(indexed_sizes/indexed_strides + indices, kernel 内合一)
 *   -> l0op::IndexPut(本工程 AICORE 单算子) -> Cast 回原 dtype -> ViewCopy
 * 不使用 v2 的 sort / LinearIndexV2 / IndexPutWithSort 组合链路。
 */
#include "aclnn_index_put_experimental.h"
#include "index_put_experimental.h" // 本工程 experimental l0op::IndexPut（AICORE 单算子）
#include "../../index_check_experimental/op_api/index_check_experimental.h" // 同 PR 从算子，用相对路径避免依赖仓库根 -I(CI 暂存树)
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/cast.h"
#include "level0/broadcast_to.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#if __has_include("runtime/context.h")
#include "runtime/context.h"
#else
#include "runtime/runtime/context.h"
#endif

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，列出所能支持的所有dtype（self/value/out）
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_INT8, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_BF16, op::DataType::DT_FLOAT};

// 索引 dtype 契约: 仅 INT32/INT64(与 def.cpp indicesType 一致)。
// BOOL 掩码索引由框架层(torch_npu op-plugin)在调用本接口前转换为整型索引后下发,
// 本接口不直接接收 BOOL 索引。
static const std::initializer_list<op::DataType> INDICES_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT32,
                                                                               op::DataType::DT_INT64};

static const int64_t DIMLIMIT = 8;

// 按 mask 实际位置构造 self 的前移置换: 索引维(mask=1)升序前移, 非索引维(mask=0)+尾轴维升序后置;
// permBack 为 perm 的逆置换(用于转置回原布局)。修复 None 交错场景(如 masks=[1,0,1])
// 下按 None 个数固定旋转导致的置换错误。
static void GetSelfPerms(const FVector<int64_t, DIMLIMIT>& masks, int64_t selfDimNum, FVector<int64_t, DIMLIMIT>& perm,
                         FVector<int64_t, DIMLIMIT>& permBack)
{
    for (int64_t i = 0; i < static_cast<int64_t>(masks.size()); i++) {
        if (masks[i] == 1) {
            perm.emplace_back(i);
        }
    }
    for (int64_t i = 0; i < static_cast<int64_t>(masks.size()); i++) {
        if (masks[i] == 0) {
            perm.emplace_back(i);
        }
    }
    for (int64_t i = static_cast<int64_t>(masks.size()); i < selfDimNum; i++) {
        perm.emplace_back(i);
    }
    permBack.resize(static_cast<size_t>(selfDimNum));
    for (int64_t i = 0; i < selfDimNum; i++) {
        permBack[perm[i]] = i;
    }
}

static bool CheckDtypeEqual(const aclTensor* selfRef, const aclTensor* values)
{
    // 检查selfRef和values能否做数据类型推导
    OP_CHECK_DTYPE_NOT_MATCH(selfRef, values->GetDataType(), return false);
    return true;
}

static bool CheckNotNull(const aclTensor* self, const aclTensorList* indices, const aclTensor* values)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(values, return false);
    OP_CHECK_NULL(indices, return false);
    return true;
}

// indices 列表中 nullptr 表示该维为 None；shapeSize==0 的整型张量表示空索引，不选中任何元素。
static bool IsNoneIndex(const aclTensor* index) { return index == nullptr; }

static bool IsEmptyIndex(const aclTensor* index)
{
    return index != nullptr && index->GetViewShape().GetShapeSize() == 0;
}

static bool HasEmptyIndex(const aclTensorList* indices)
{
    for (uint64_t i = 0; i < indices->Size(); i++) {
        if (IsEmptyIndex((*indices)[i])) {
            return true;
        }
    }
    return false;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* value)
{
    // 检查self/value的数据类型是否在支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(value, DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckIndicesDtypeValid(const aclTensorList* indices)
{
    // 检查indices的数据类型是否在支持列表内
    for (size_t i = 0; i < indices->Size(); i++) {
        if (!IsNoneIndex((*indices)[i])) {
            OP_CHECK_DTYPE_NOT_SUPPORT((*indices)[i], INDICES_DTYPE_SUPPORT_LIST, return false);
        }
    }
    return true;
}

static inline bool CheckShape(const aclTensor* selfRef, const aclTensorList* indices)
{
    // self的维度必须小于等于8（DIMLIMIT 与 common/inc/op_api/op_api_def.h 的 MAX_SUPPORT_DIMS_NUMS 保持一致）
    OP_CHECK_MAX_DIM(selfRef, DIMLIMIT, return false);
    // indices的size必须小于self DimSize
    int64_t indicesSize = static_cast<int64_t>(indices->Size());
    if (indicesSize > static_cast<int64_t>(selfRef->GetViewShape().GetDimNum())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indicesSize must <= self DimSize.");
        return false;
    }
    return true;
}

// 依据 None(nullptr) 标记与索引广播, 推导 value 的目标广播 shape(与 AicoreCompute 构造一致):
// [索引广播维(右对齐逐维 max)] + [None 对应 self 维(升序)] + [self 尾部维]。
// indicesNum 返回有效索引个数; 为 0 时表示无需校验(走 None-only 分支)。
static void ComputeValueTargetShape(const aclTensor* selfRef, const aclTensorList* indices,
                                    std::vector<int64_t>& targetShape, int64_t& indicesNum)
{
    auto selfShape = selfRef->GetViewShape();
    int64_t selfDimNum = static_cast<int64_t>(selfShape.GetDimNum());
    int64_t indicesSize = static_cast<int64_t>(indices->Size());
    int64_t maxDim = 0;
    for (int64_t i = 0; i < indicesSize; i++) {
        const aclTensor* idx = (*indices)[i];
        if (IsNoneIndex(idx)) {
            continue;
        }
        maxDim = std::max(maxDim, static_cast<int64_t>(idx->GetViewShape().GetDimNum()));
    }
    std::vector<int64_t> indexBroadShape(static_cast<size_t>(maxDim), 1);
    indicesNum = 0;
    for (int64_t i = 0; i < indicesSize; i++) {
        const aclTensor* idx = (*indices)[i];
        if (IsNoneIndex(idx)) {
            continue;
        }
        indicesNum++;
        auto shp = idx->GetViewShape();
        int64_t rank = static_cast<int64_t>(shp.GetDimNum());
        int64_t offset = maxDim - rank;
        for (int64_t d = 0; d < rank; d++) {
            int64_t& cur = indexBroadShape[static_cast<size_t>(offset + d)];
            cur = std::max(cur, shp.GetDim(d));
        }
    }
    targetShape.clear();
    if (indicesNum == 0) {
        return;
    }
    targetShape.insert(targetShape.end(), indexBroadShape.begin(), indexBroadShape.end());
    for (int64_t i = 0; i < indicesSize && i < selfDimNum; i++) {
        const aclTensor* idx = (*indices)[i];
        if (IsNoneIndex(idx)) {
            targetShape.emplace_back(selfShape.GetDim(i)); // None 维: 取 self 对应维
        }
    }
    for (int64_t i = indicesSize; i < selfDimNum; i++) {
        targetShape.emplace_back(selfShape.GetDim(i)); // self 尾部维
    }
}

// 校验 values 能否广播到目标 shape(按 docs 公式): rank 不超过目标 rank,
// 且右对齐后每维为 1 或与目标维相等。indicesNum==0 时跳过校验。
static bool CheckValueShape(const aclTensor* selfRef, const aclTensorList* indices, const aclTensor* values)
{
    if (HasEmptyIndex(indices)) {
        return true; // 空索引不选中任何元素, 本次写入是 no-op
    }
    std::vector<int64_t> targetShape;
    int64_t indicesNum = 0;
    ComputeValueTargetShape(selfRef, indices, targetShape, indicesNum);
    if (indicesNum == 0) {
        return true;
    }
    auto valueShape = values->GetViewShape();
    int64_t valueRank = static_cast<int64_t>(valueShape.GetDimNum());
    int64_t targetRank = static_cast<int64_t>(targetShape.size());
    if (valueRank > targetRank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "values dim num %ld must not exceed expected %ld.", valueRank, targetRank);
        return false;
    }
    int64_t offset = targetRank - valueRank;
    for (int64_t d = 0; d < valueRank; d++) {
        int64_t valueDim = valueShape.GetDim(d);
        int64_t targetDim = targetShape[static_cast<size_t>(offset + d)];
        if (valueDim != 1 && valueDim != targetDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "values dim %ld (size %ld) is not broadcastable to target dim %ld.", d,
                    valueDim, targetDim);
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* selfRef, const aclTensorList* indices, const aclTensor* values)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(selfRef, indices, values), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(selfRef, values), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查selfRef和values能否做数据类型推导
    CHECK_RET(CheckDtypeEqual(selfRef, values), ACLNN_ERR_PARAM_INVALID);
    // 4. 检查indices的数据类型是否在支持范围内(INT32/INT64)
    CHECK_RET(CheckIndicesDtypeValid(indices), ACLNN_ERR_PARAM_INVALID);
    // 5. 检查输入的数据shape是否符合条件
    CHECK_RET(CheckShape(selfRef, indices), ACLNN_ERR_PARAM_INVALID);
    // 6. 检查values相对self/indices的形状是否满足广播契约(按 docs 公式)
    CHECK_RET(CheckValueShape(selfRef, indices, values), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static const aclTensor* AdaptValueforBroadcast(int64_t valueDimNum, const op::Shape& oriValueShape,
                                               const aclTensor* valuesCast, aclOpExecutor* executor)
{
    FVector<int64_t, DIMLIMIT> valueShape;
    if (valueDimNum <= static_cast<int64_t>(oriValueShape.GetDimNum())) {
        return valuesCast;
    }
    for (int64_t i = 0; i < valueDimNum - static_cast<int64_t>(oriValueShape.GetDimNum()); i++) {
        valueShape.emplace_back(1);
    }
    for (int64_t i = 0; i < static_cast<int64_t>(oriValueShape.GetDimNum()); i++) {
        valueShape.emplace_back(oriValueShape.GetDim(i));
    }
    auto shape = executor->AllocIntArray(valueShape.data(), valueDimNum);
    if (shape == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocIntArray for value broadcast shape failed.");
        return nullptr;
    }
    auto reshapeOut = l0op::Reshape(valuesCast, shape, executor);
    if (reshapeOut == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Reshape values for broadcast failed.");
        return nullptr;
    }
    return reshapeOut;
}

static bool CheckTensorValueSameShape(bool needBroadcast, const std::vector<int64_t>& tensorShape,
                                      const op::Shape& valueShape, int64_t valueDimNum)
{
    for (int32_t i = 0; i < valueDimNum; i++) {
        if (tensorShape[i] != valueShape[i]) {
            needBroadcast = true;
            break;
        }
    }
    return needBroadcast;
}

/**
 * @brief 单算子 AICore 计算入口: values 广播 + (非连续场景) 尾轴 permute 后
 *        调用本工程 l0op::IndexPut(AICORE 单算子, 对应 def 的 IndexPut 契约:
 *        x/value/indexed_sizes/indexed_strides/indices + accumulate)。
 */
static const aclTensor* AicoreCompute(const aclTensor* selfCast, const FVector<const aclTensor*, 8>& allDefinedIndices,
                                      const aclTensorList* indicesTensorList, const aclTensor* valuesCast,
                                      const aclTensor* maskTensor, const FVector<int64_t, 8> masks,
                                      const bool accumulate, int64_t masksNum, int64_t indicesNum,
                                      aclOpExecutor* executor)
{
    auto indicesShape = allDefinedIndices[0]->GetViewShape();
    const aclTensor* valueBroadcast = valuesCast;
    bool needBroadcast = false;
    auto selfShape = selfCast->GetViewShape();
    int64_t selfDimNum = static_cast<int64_t>(selfShape.GetDimNum());
    auto valueShape = valuesCast->GetViewShape();
    int64_t indicesDimNum = allDefinedIndices[0]->GetViewShape().GetDimNum();
    // 按 mask 实际位置构造 value 广播目标 shape: [索引广播维] + [非索引维(None 维+尾轴维, 升序)]。
    // 非索引维顺序与转置后 self 的尾部维度一致, 故 value 无需再单独转置。
    std::vector<int64_t> tensorShape;
    tensorShape.reserve(indicesDimNum + selfDimNum - indicesNum);
    for (int32_t i = 0; i < indicesDimNum; i++) {
        tensorShape.emplace_back(indicesShape[i]);
    }
    for (int32_t i = 0; i < masksNum; i++) {
        if (masks[i] == 0) {
            tensorShape.emplace_back(selfShape[i]);
        }
    }
    for (int64_t i = masksNum; i < selfDimNum; i++) {
        tensorShape.emplace_back(selfShape[i]);
    }
    int64_t valueDimNum = static_cast<int64_t>(tensorShape.size());
    if (valueDimNum != static_cast<int64_t>(valueShape.GetDimNum())) {
        valuesCast = AdaptValueforBroadcast(valueDimNum, valueShape, valuesCast, executor);
        needBroadcast = true;
    }
    needBroadcast = CheckTensorValueSameShape(needBroadcast, tensorShape, valueShape, valueDimNum);
    auto valueShapeBroad = executor->AllocIntArray(tensorShape.data(), valueDimNum);
    if (valueShapeBroad == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocIntArray for value broadcast shape failed.");
        return nullptr;
    }
    if (needBroadcast) {
        valueBroadcast = l0op::BroadcastTo(valuesCast, valueShapeBroad, executor);
        if (valueBroadcast == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "BroadcastTo values failed.");
            return nullptr;
        }
    }
    const aclTensor* indexPutOpOut;
    if (masksNum != indicesNum) {
        // 存在 None: 索引维按 mask 实际位置前移 -> IndexPut -> 转置回原布局。
        // 不区分尾轴大小, 全量支持 None(含交错 None)场景, 消除大尾轴静默写错。
        FVector<int64_t, DIMLIMIT> selfPerm;
        FVector<int64_t, DIMLIMIT> selfPermBack;
        GetSelfPerms(masks, selfDimNum, selfPerm, selfPermBack);
        auto perm = executor->AllocIntArray(selfPerm.data(), selfDimNum);
        if (perm == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocIntArray for self perm failed in None path.");
            return nullptr;
        }
        selfCast = l0op::Transpose(selfCast, perm, executor);
        if (selfCast == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Transpose self failed in None path.");
            return nullptr;
        }
        aclTensor* out = const_cast<aclTensor*>(selfCast);
        FVector<int64_t, DIMLIMIT> masksFinal;
        for (int32_t i = 0; i < indicesNum; i++) {
            masksFinal.emplace_back(1);
        }
        auto maskArray = executor->AllocIntArray(masksFinal.data(), indicesNum);
        if (maskArray == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocIntArray for masks failed in None path.");
            return nullptr;
        }
        auto maskTensorTrans = executor->ConvertToTensor(maskArray, op::ToOpDataType(ACL_INT64));
        if (maskTensorTrans == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ConvertToTensor for masks failed in None path.");
            return nullptr;
        }
        indexPutOpOut = l0op::IndexPut(selfCast, indicesTensorList, valueBroadcast, maskTensorTrans, accumulate, out,
                                       executor);
        if (indexPutOpOut == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "IndexPut failed in None path.");
            return nullptr;
        }
        auto permBack = executor->AllocIntArray(selfPermBack.data(), selfDimNum);
        if (permBack == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocIntArray for self permBack failed in None path.");
            return nullptr;
        }
        indexPutOpOut = l0op::Transpose(indexPutOpOut, permBack, executor);
        if (indexPutOpOut == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Transpose output back failed in None path.");
            return nullptr;
        }
    } else {
        aclTensor* out = const_cast<aclTensor*>(selfCast);
        indexPutOpOut = l0op::IndexPut(selfCast, indicesTensorList, valueBroadcast, maskTensor, accumulate, out,
                                       executor);
    }
    return indexPutOpOut;
}

static bool IndicesBroadcastUndeter(FVector<const aclTensor*, DIMLIMIT>& allIndices, aclOpExecutor* executor)
{
    OP_LOGD("Enter IndicesBroadcast");
    // 广播目标 shape：取所有索引逐维 max（支持 i0=[128,1], i1=[1,16] -> [128,16]）
    int32_t maxDim = 0;
    for (size_t i = 0; i < allIndices.size(); i++) {
        maxDim = std::max(maxDim, static_cast<int32_t>(allIndices[i]->GetViewShape().GetDimNum()));
    }
    std::vector<int64_t> tensorShape(maxDim, 1);
    for (size_t i = 0; i < allIndices.size(); i++) {
        auto shp = allIndices[i]->GetViewShape();
        int32_t offset = maxDim - static_cast<int32_t>(shp.GetDimNum());
        for (int32_t d = 0; d < static_cast<int32_t>(shp.GetDimNum()); d++) {
            tensorShape[offset + d] = std::max(tensorShape[offset + d], shp.GetDim(d));
        }
    }
    auto valueShapeBroad = executor->AllocIntArray(tensorShape.data(), maxDim);
    // dst dtype = 最宽类型: 任一索引为 INT64 即统一 INT64(避免 INT64→INT32 截断), 否则 INT32。
    // 与 def 的 INT64 组合对齐, 修复混合 dtype 下同 shape 跳过 Cast / 首索引 INT32 误截断。
    auto dstDtype = op::DataType::DT_INT32;
    for (size_t i = 0; i < allIndices.size(); i++) {
        if (allIndices[i]->GetDataType() == op::DataType::DT_INT64) {
            dstDtype = op::DataType::DT_INT64;
            break;
        }
    }
    for (size_t i = 0; i < allIndices.size(); i++) {
        // dtype 归一化独立于广播: 混合 dtype 索引先统一到 dstDtype, 再决定是否广播
        if (allIndices[i]->GetDataType() != dstDtype) {
            allIndices[i] = l0op::Cast(allIndices[i], dstDtype, executor);
            if (allIndices[i] == nullptr) {
                OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Cast indices[%zu] to dstDtype failed.", i);
                return false;
            }
        }
        bool needBroadcast = false;
        auto shp = allIndices[i]->GetViewShape();
        int32_t offset = maxDim - static_cast<int32_t>(shp.GetDimNum());
        for (int32_t j = 0; j < maxDim; j++) {
            int64_t srcDim = (j < offset || j >= offset + static_cast<int32_t>(shp.GetDimNum())) ?
                                 1 :
                                 shp.GetDim(j - offset);
            if (tensorShape[j] != srcDim) {
                needBroadcast = true;
                break;
            }
        }
        if (!needBroadcast) {
            continue;
        }
        if (!allIndices[i]->IsEmpty()) { // scalar tensor need broadcast, empty tensor not
            OP_LOGD("IndicesBroadcast start, index is %zu", i);
            allIndices[i] = l0op::BroadcastTo(allIndices[i], valueShapeBroad, executor);
        }
    }
    return true;
}

aclnnStatus aclnnIndexPutExperimentalGetWorkspaceSize(const aclTensor* selfRef, const aclTensorList* indices,
                                                      const aclTensor* values, bool accumulate, bool unsafe,
                                                      uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnIndexPutExperimental, DFX_IN(selfRef, indices, values, accumulate, unsafe), DFX_OUT(selfRef));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(selfRef, indices, values);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 空tensor处理
    if (selfRef->IsEmpty() || values->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入selfRef/values转换成连续的tensor
    auto* selfRefContiguous = l0op::Contiguous(selfRef, uniqueExecutor.get());
    CHECK_RET(selfRefContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto* valuesContiguous = l0op::Contiguous(values, uniqueExecutor.get());
    CHECK_RET(valuesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* selfCast = selfRefContiguous;
    const aclTensor* valuesCast = valuesContiguous;
    CHECK_RET(selfCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(valuesCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 空索引不选中任何元素, 按 torch.index_put 语义直接 no-op。
    if (HasEmptyIndex(indices)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 1. 索引解析: 收集已定义索引(allDefinedIndices)并标记 masks(0/1 表示该位置是否被索引)
    //    None 约定: 列表中 nullptr 表示该维为 None；空张量表示空索引, 已在上面按 no-op 返回。
    int64_t indicesSize = static_cast<int64_t>(indices->Size());
    FVector<int64_t, DIMLIMIT> masks;
    FVector<const aclTensor*, DIMLIMIT> allDefinedIndices;
    int64_t indicesNum = 0;
    int64_t masksNum = 0;
    for (int32_t i = 0; i < indicesSize; i++) {
        if (!IsNoneIndex((*indices)[i])) {
            auto indicesContiguous = l0op::Contiguous((*indices)[i], uniqueExecutor.get());
            CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
            allDefinedIndices.emplace_back(indicesContiguous);
            masks.emplace_back(1);
            indicesNum += 1;
            masksNum += 1;
        } else {
            masks.emplace_back(0);
            masksNum += 1;
        }
    }
    if (indicesNum == 0) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 2. 索引广播(与 torch advanced indexing 一致)
    auto brRet = IndicesBroadcastUndeter(allDefinedIndices, uniqueExecutor.get());
    CHECK_RET(brRet, ACLNN_ERR_INNER_NULLPTR);
    auto indicesTensorList = uniqueExecutor.get()->AllocTensorList(allDefinedIndices.data(), indicesNum);
    CHECK_RET(indicesTensorList != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto maskArray = uniqueExecutor.get()->AllocIntArray(masks.data(), masksNum);
    CHECK_RET(maskArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto maskTensor = uniqueExecutor.get()->ConvertToTensor(maskArray, op::ToOpDataType(ACL_INT64));
    CHECK_RET(maskTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 2.1 越界预校验: unsafe=True 时索引越界直接报错(对齐 v2 语义);
    //     unsafe=False 时不预校验, 越界行为由 kernel 内 -1 兜底跳过/可能出现运行时异常
    if (unsafe) {
        FVector<int64_t, DIMLIMIT> boundsVec;
        for (size_t i = 0; i < masks.size(); i++) {
            if (masks[i]) {
                int64_t bound = (selfRef->GetViewShape().GetDimNum() == 0) ?
                                    1 :
                                    selfRef->GetViewShape().GetDim(static_cast<int64_t>(i));
                boundsVec.emplace_back(bound);
            }
        }
        aclIntArray* boundsArray = uniqueExecutor.get()->AllocIntArray(boundsVec.data(), boundsVec.size());
        CHECK_RET(boundsArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclTensor* boundsTensor = uniqueExecutor.get()->ConvertToTensor(boundsArray, op::ToOpDataType(ACL_INT64));
        CHECK_RET(boundsTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto indexCheckStatus = l0op::IndexCheck(boundsTensor, indicesTensorList, uniqueExecutor.get());
        CHECK_RET(indexCheckStatus != l0op::IndexCheckStatus::FAILED, ACLNN_ERR_INNER_NULLPTR);
    }

    // 3. 单算子 AICore 计算(values 广播 + 尾轴 permute 后调用 l0op::IndexPut)
    const aclTensor* indexPutOpOut = AicoreCompute(selfCast, allDefinedIndices, indicesTensorList, valuesCast,
                                                   maskTensor, masks, accumulate, masksNum, indicesNum,
                                                   uniqueExecutor.get());
    CHECK_RET(indexPutOpOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 4. 固定写法，将计算结果转换成输出out的数据类型
    auto castOut = l0op::Cast(indexPutOpOut, selfRef->GetDataType(), uniqueExecutor.get());
    CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 5. 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(castOut, selfRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnIndexPutExperimental(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnIndexPutExperimental);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
