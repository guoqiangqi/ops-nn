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
 * \file lp_norm_reduce_tiling.cpp
 * \brief
 */

#include "lp_norm_reduce_tiling.h"

#include <algorithm>
#include <cinttypes>
#include <limits>
#include <set>
#include <string>

#include "tiling/tiling_api.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "norm/lp_norm_reduce/op_kernel/arch35/lp_norm_reduce_dag.h"
#include "norm/lp_norm_reduce/op_kernel/arch35/lp_norm_reduce_tiling_key.h"

namespace optiling {
using namespace LpNormReduce;

namespace {
constexpr int32_t ATTR_INDEX_P = 0;
constexpr int32_t ATTR_INDEX_AXES = 1;
constexpr int32_t ATTR_INDEX_KEEPDIM = 2;

// p 的两个无穷哨兵, 与 canndev lp_norm_reduce.py 的 Constant.CONST_INF 口径一致
constexpr int64_t P_SENTINEL_POS_INF = 2147483647LL;  // INT32_MAX  -> max(|x|)
constexpr int64_t P_SENTINEL_NEG_INF = -2147483648LL; // INT32_MIN  -> min(|x|)

constexpr int64_t P_ZERO = 0;
constexpr int64_t P_ONE = 1;
constexpr int64_t P_TWO = 2;
constexpr int64_t P_THREE = 3;

constexpr int64_t DEFAULT_P = 2;
constexpr int64_t SCALAR_SHAPE_DIM_NUM = 1;
constexpr int64_t MAX_RANK = 8;
constexpr int32_t BATCH_INVARIANT_LEVEL = 3;
constexpr uint32_t SIMT_DCACHE_SIZE = 32U * 1024U;

bool IsConcreteShape(const gert::Shape& shape)
{
    int64_t nonZeroDimProduct = 1;
    for (size_t i = 0UL; i < shape.GetDimNum(); i++) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            continue;
        }
        // ReduceSch still derives per-axis products for empty tensors. Bound
        // the product of nonzero dimensions so the check is independent of
        // where a zero dimension appears and those products remain safe.
        if (nonZeroDimProduct > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        nonZeroDimProduct *= dim;
    }
    return true;
}

std::string AxesToString(const gert::TypedContinuousVector<int64_t>* axisListPtr)
{
    std::string res = "[";
    for (size_t i = 0UL; i < axisListPtr->GetSize(); i++) {
        if (i != 0UL) {
            res += ", ";
        }
        res += std::to_string(axisListPtr->GetData()[i]);
    }
    res += "]";
    return res;
}

std::string ShapeToString(const gert::Shape& shape)
{
    std::string res = "[";
    for (size_t i = 0UL; i < shape.GetDimNum(); i++) {
        if (i != 0UL) {
            res += ", ";
        }
        res += std::to_string(shape.GetDim(i));
    }
    res += "]";
    return res;
}

bool ShapeMatches(const gert::Shape& shape, const std::vector<int64_t>& expectedShape)
{
    if (shape.GetDimNum() != expectedShape.size()) {
        return false;
    }
    for (size_t i = 0UL; i < expectedShape.size(); i++) {
        if (shape.GetDim(i) != expectedShape[i]) {
            return false;
        }
    }
    return true;
}

ge::graphStatus ValidateConcreteInputShape(const gert::TilingContext& context, const gert::Shape& originShape,
                                           const gert::Shape& storageShape)
{
    const int64_t logicalRank = static_cast<int64_t>(originShape.GetDimNum());
    OP_CHECK_IF(logicalRank > MAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context.GetNodeName(), "x", std::to_string(logicalRank).c_str(), "The rank of x must be in [0, 8]"),
                return ge::GRAPH_FAILED);

    const bool isValidScalarStorage = logicalRank == 0 && (storageShape.GetDimNum() == 0UL ||
                                                           (storageShape.GetDimNum() == SCALAR_SHAPE_DIM_NUM &&
                                                            storageShape.GetDim(0) == 1));
    const bool isValidTensorStorage = logicalRank > 0 && static_cast<int64_t>(storageShape.GetDimNum()) == logicalRank;
    const auto concreteOriginShape = Ops::NN::OpTiling::EnsureNotScalar(originShape);
    const auto concreteStorageShape = Ops::NN::OpTiling::EnsureNotScalar(storageShape);
    OP_CHECK_IF((!isValidScalarStorage && !isValidTensorStorage) || concreteOriginShape != concreteStorageShape ||
                    !IsConcreteShape(concreteStorageShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context.GetNodeName(), "x", ShapeToString(concreteStorageShape).c_str(),
                    "The storage shape of x must be concrete and equal its logical shape; a scalar may use [] or [1]"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void BuildExpectedOutputShapes(const gert::Shape& xOriginShape, const gert::Shape& xStorageShape,
                               const std::vector<int64_t>& reduceAxis, bool keepdim,
                               std::vector<int64_t>& expectedOriginShape, std::vector<int64_t>& expectedStorageShape)
{
    const int64_t logicalRank = static_cast<int64_t>(xOriginShape.GetDimNum());
    for (int64_t i = 0; i < logicalRank; i++) {
        const bool isReduced = std::find(reduceAxis.begin(), reduceAxis.end(), i) != reduceAxis.end();
        if (isReduced) {
            if (keepdim) {
                expectedOriginShape.push_back(1);
                expectedStorageShape.push_back(1);
            }
        } else {
            expectedOriginShape.push_back(xOriginShape.GetDim(static_cast<size_t>(i)));
            expectedStorageShape.push_back(xStorageShape.GetDim(static_cast<size_t>(i)));
        }
    }
}
} // namespace

template <template <typename, typename, typename> class Dag>
ge::graphStatus LpNormReduceTiling::DoTiling4Dag(const ReduceOpCompileInfo* compileInfo, ReduceOpInputParam& opInput)
{
    // 输出 dtype 与输入一致，归约中间量恒为 float32。
    if (xDtype_ == ge::DT_FLOAT) {
        return Tiling4ReduceOp<typename Dag<float, float, float>::OpDag>(&tilingContext_, opInput, key_.reduceTiling,
                                                                         compileInfo, &tilingData_->reduceTiling);
    }
    if (xDtype_ == ge::DT_BF16) {
        return Tiling4ReduceOp<typename Dag<bfloat16_t, float, bfloat16_t>::OpDag>(
            &tilingContext_, opInput, key_.reduceTiling, compileInfo, &tilingData_->reduceTiling);
    }
    return Tiling4ReduceOp<typename Dag<half, float, half>::OpDag>(&tilingContext_, opInput, key_.reduceTiling,
                                                                   compileInfo, &tilingData_->reduceTiling);
}

ge::graphStatus LpNormReduceTiling::GetAndCheckDtypes()
{
    auto xDesc = tilingContext_.GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, xDesc);
    xDtype_ = xDesc->GetDataType();
    OP_CHECK_IF(xDtype_ != ge::DT_FLOAT && xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE(tilingContext_.GetNodeName(), "x", ToString(xDtype_).c_str(),
                                          "FLOAT, FLOAT16 or BF16"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xDesc->GetFormat().GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    tilingContext_.GetNodeName(), "x",
                    std::to_string(static_cast<int32_t>(xDesc->GetFormat().GetStorageFormat())).c_str(),
                    "The storage format of x must be ND"),
                return ge::GRAPH_FAILED);

    auto yDesc = tilingContext_.GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, yDesc);
    auto yDtype = yDesc->GetDataType();
    OP_CHECK_IF(yDtype != xDtype_,
                OP_LOGE_FOR_INVALID_DTYPE(tilingContext_.GetNodeName(), "y", ToString(yDtype).c_str(),
                                          ToString(xDtype_).c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yDesc->GetFormat().GetStorageFormat() != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    tilingContext_.GetNodeName(), "y",
                    std::to_string(static_cast<int32_t>(yDesc->GetFormat().GetStorageFormat())).c_str(),
                    "The storage format of y must be ND"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::GetAndCheckReduceAxis()
{
    auto xShape = tilingContext_.GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, xShape);
    const auto& xOriginShape = xShape->GetOriginShape();
    const auto& rawXStorageShape = xShape->GetStorageShape();
    if (ValidateConcreteInputShape(tilingContext_, xOriginShape, rawXStorageShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const int64_t logicalRank = static_cast<int64_t>(xOriginShape.GetDimNum());
    const int64_t physicalRank = (logicalRank == 0) ? SCALAR_SHAPE_DIM_NUM : logicalRank;

    auto attrs = tilingContext_.GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, attrs);

    auto axisListPtr = attrs->GetListInt(ATTR_INDEX_AXES);
    // axes 为空列表表示全轴归约, 与 Ascend 910B 内置 lp_norm_reduce.py 的 axes = list(range(no_shape)) 一致
    if (axisListPtr == nullptr || axisListPtr->GetSize() == 0UL) {
        reduceAxis_.resize(physicalRank);
        for (int64_t i = 0; i < physicalRank; i++) {
            reduceAxis_[i] = i;
        }
        return ge::GRAPH_SUCCESS;
    }

    std::set<int64_t> dimSet;
    for (size_t i = 0UL; i < axisListPtr->GetSize(); i++) {
        int64_t dim = axisListPtr->GetData()[i];
        if (dim < -logicalRank || dim >= logicalRank) {
            const std::string reasonMsg = "Each value of attr axes must be in range [-rank(x), rank(x))";
            const std::string axesMsg = AxesToString(axisListPtr);
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(tilingContext_.GetNodeName(), "axes", axesMsg.c_str(),
                                                  reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }
        dim = (dim < 0) ? (dim + logicalRank) : dim;
        // 重复轴去重: 归约同一轴两次与归约一次结果相同
        if (dimSet.insert(dim).second) {
            reduceAxis_.push_back(dim);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::CheckOutputShape()
{
    auto xShape = tilingContext_.GetInputShape(0);
    auto yShape = tilingContext_.GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, yShape);

    const auto& xOriginShape = xShape->GetOriginShape();
    const auto& yOriginShape = yShape->GetOriginShape();
    const auto& rawYStorageShape = yShape->GetStorageShape();
    const auto xStorageShape = Ops::NN::OpTiling::EnsureNotScalar(xShape->GetStorageShape());

    auto attrs = tilingContext_.GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, attrs);
    const bool* keepdimPtr = attrs->GetAttrPointer<bool>(ATTR_INDEX_KEEPDIM);
    const bool keepdim = (keepdimPtr == nullptr) ? false : *keepdimPtr;

    std::vector<int64_t> expectedOriginShape;
    std::vector<int64_t> expectedStorageShape;
    BuildExpectedOutputShapes(xOriginShape, xStorageShape, reduceAxis_, keepdim, expectedOriginShape,
                              expectedStorageShape);
    // GE 将逻辑标量物化为 [] 或 [1] storage，ReduceSch 内部统一按 [1] 处理。
    if (expectedStorageShape.empty()) {
        expectedStorageShape.push_back(1);
    }

    // InferShape 始终产出 canonical rank-0 标量；旧 GEIR/Kernel 直调链可能把同一标量
    // 的 logical/storage shape 都物化为 [1]。两种描述都只有一个元素且 Kernel 行为一致。
    const bool isLogicalScalar = expectedOriginShape.empty();
    const bool isMaterializedScalarOrigin = isLogicalScalar && yOriginShape.GetDimNum() == SCALAR_SHAPE_DIM_NUM &&
                                            yOriginShape.GetDim(0) == 1;
    OP_CHECK_IF(!ShapeMatches(yOriginShape, expectedOriginShape) && !isMaterializedScalarOrigin,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    tilingContext_.GetNodeName(), "y", ShapeToString(yOriginShape).c_str(),
                    "The logical shape of y must match x, axes and keepdim; a scalar may use [] or [1]"),
                return ge::GRAPH_FAILED);

    const bool isValidScalarStorage = isLogicalScalar && (rawYStorageShape.GetDimNum() == 0UL ||
                                                          (rawYStorageShape.GetDimNum() == SCALAR_SHAPE_DIM_NUM &&
                                                           rawYStorageShape.GetDim(0) == 1));
    const bool isValidTensorStorage = !isLogicalScalar && rawYStorageShape.GetDimNum() == expectedStorageShape.size();
    const auto yStorageShape = Ops::NN::OpTiling::EnsureNotScalar(rawYStorageShape);
    OP_CHECK_IF(
        (!isValidScalarStorage && !isValidTensorStorage) || !IsConcreteShape(yStorageShape) ||
            !ShapeMatches(yStorageShape, expectedStorageShape),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            tilingContext_.GetNodeName(), "y", ShapeToString(rawYStorageShape).c_str(),
            "The storage shape of y must be concrete and match x, axes and keepdim; a scalar may use [] or [1]"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::GetAndCheckAttrP()
{
    auto attrs = tilingContext_.GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, attrs);
    // p 是 Int 属性, 一律按整数读取; 不做浮点解析
    const int64_t* pPtr = attrs->GetInt(ATTR_INDEX_P);
    p_ = (pPtr == nullptr) ? DEFAULT_P : *pPtr;
    // epsilon(attr 3) 保留在原型中以对齐 Ascend 910B 内置接口, 但不参与计算, 因此不读取
    OP_CHECK_IF(p_ < P_ZERO && p_ != P_SENTINEL_NEG_INF,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(tilingContext_.GetNodeName(), "p", std::to_string(p_).c_str(),
                                                      "p must be non-negative or INT32_MIN(-inf sentinel)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::CheckEmptyReductionDomain()
{
    if (p_ != P_SENTINEL_POS_INF && p_ != P_SENTINEL_NEG_INF) {
        return ge::GRAPH_SUCCESS;
    }
    auto xShape = tilingContext_.GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, xShape);
    const auto xStorageShape = Ops::NN::OpTiling::EnsureNotScalar(xShape->GetStorageShape());
    for (const int64_t axis : reduceAxis_) {
        OP_CHECK_IF(xStorageShape.GetDim(axis) == 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(tilingContext_.GetNodeName(), "p", std::to_string(p_).c_str(),
                                                          "infinity sentinel cannot reduce over an empty dimension"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::TilingReduce(const ReduceOpCompileInfo* compileInfo)
{
    ReduceOpInputParam opInput;
    // 确定性级别为 3 时开启 batch 一致性归约
    key_.reduceTiling.batchInvariant = (tilingContext_.GetDeterministicLevel() == BATCH_INVARIANT_LEVEL);
    OP_CHECK_IF((ReduceOpTmpl::GetInputParam(&tilingContext_, opInput, 0, key_.reduceTiling) == ge::GRAPH_FAILED),
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to get input x for ReduceOp."), return ge::GRAPH_FAILED);
    opInput.axes = reduceAxis_;

    ge::graphStatus ret = ge::GRAPH_SUCCESS;
    if (p_ == P_SENTINEL_POS_INF) {
        templateNum_ = TEMPLATE_P_INF;
        ret = DoTiling4Dag<LpNormReducePInfDag>(compileInfo, opInput);
    } else if (p_ == P_SENTINEL_NEG_INF) {
        templateNum_ = TEMPLATE_P_NINF;
        ret = DoTiling4Dag<LpNormReducePNInfDag>(compileInfo, opInput);
    } else if (p_ == P_ZERO) {
        templateNum_ = TEMPLATE_P0;
        ret = DoTiling4Dag<LpNormReduceP0Dag>(compileInfo, opInput);
    } else if (p_ == P_ONE) {
        templateNum_ = TEMPLATE_P1;
        ret = DoTiling4Dag<LpNormReduceP1Dag>(compileInfo, opInput);
    } else if (p_ == P_TWO) {
        templateNum_ = TEMPLATE_P2;
        ret = DoTiling4Dag<LpNormReduceP2Dag>(compileInfo, opInput);
    } else if (p_ == P_THREE) {
        templateNum_ = TEMPLATE_P3;
        ret = DoTiling4Dag<LpNormReduceP3Dag>(compileInfo, opInput);
    } else {
        // p >= 4: DAG 内的 SIMT 节点按 int64 指数执行二进制快速幂，无 Power 高阶 API 临时区。
        OP_CHECK_IF(compileInfo->ubSize <= SIMT_DCACHE_SIZE,
                    OP_LOGE(tilingContext_.GetNodeName(), "UB size is too small for the SIMT Data Cache"),
                    return ge::GRAPH_FAILED);
        opInput.reservedSize = std::max(opInput.reservedSize, SIMT_DCACHE_SIZE);
        const uint64_t localMemorySize = compileInfo->ubSize - SIMT_DCACHE_SIZE;
        OP_CHECK_IF(localMemorySize > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE(tilingContext_.GetNodeName(), "Local memory size exceeds uint32 range"),
                    return ge::GRAPH_FAILED);
        const ge::graphStatus dynUbStatus = tilingContext_.SetDynUBufSize(static_cast<uint32_t>(localMemorySize));
        OP_CHECK_IF(dynUbStatus != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_.GetNodeName(), "SetDynUBufSize failed"),
                    return ge::GRAPH_FAILED);
        templateNum_ = TEMPLATE_P_OTHER;
        ret = DoTiling4Dag<LpNormReducePOtherDag>(compileInfo, opInput);
    }

    OP_CHECK_IF((ret == ge::GRAPH_FAILED),
                OP_LOGE(tilingContext_.GetNodeName(), "LpNormReduce tiling for p: %" PRId64 " failed", p_),
                return ge::GRAPH_FAILED);

    key_.templateNum = templateNum_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::SetTilingData()
{
    tilingData_->p = p_;

    auto rawTilingData = tilingContext_.GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, rawTilingData);

    uint64_t tilingKey = 0UL;
    GEN_REDUCE_TILING_KEY(tilingKey, key_.reduceTiling, key_.templateNum);
    OP_LOGI(tilingContext_.GetNodeName(),
            "patternID: %u, loopARCount: %u, loopInnerARCount: %u, isContiguous: %d, batchInvariant: %d, "
            "tilingKey: %" PRIu64 ", templateNum: %u, p: %" PRId64,
            key_.reduceTiling.patternID, key_.reduceTiling.loopARCount, key_.reduceTiling.loopInnerARCount,
            key_.reduceTiling.isContiguous, key_.reduceTiling.batchInvariant, tilingKey, key_.templateNum, p_);
    const auto setTilingKeyStatus = tilingContext_.SetTilingKey(tilingKey);
    OP_CHECK_IF(setTilingKeyStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "SetTilingKey failed, tilingKey=%" PRIu64, tilingKey),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LpNormReduceTiling::RunTiling(const ReduceOpCompileInfo* compileInfo)
{
    tilingData_ = tilingContext_.GetTilingData<LpNormReduceTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(&tilingContext_, tilingData_);

    OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to get or validate input/output dtypes."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAndCheckReduceAxis() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to get or validate reduction axes."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckOutputShape() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to validate the output shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetAndCheckAttrP() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to get or validate attribute p."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckEmptyReductionDomain() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to validate the empty reduction domain."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(TilingReduce(compileInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_.GetNodeName(), "Failed to generate Reduce tiling."), return ge::GRAPH_FAILED);
    return SetTilingData();
}

static ge::graphStatus Tiling4LpNormReduceFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("LpNormReduce", "TilingContext is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Tiling4LpNormReduceFunc starts.");
    auto compileInfo = context->GetCompileInfo<ReduceOpCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    LpNormReduceTiling tiling(*context);
    return tiling.RunTiling(compileInfo);
}

static ge::graphStatus TilingPrepare4LpNormReduce(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("LpNormReduce", "TilingParseContext is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "TilingPrepare4LpNormReduce starts.");
    auto compileInfo = context->GetCompiledInfo<ReduceOpCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->vectorCoreNum == 0UL),
                OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo failed, vectorCoreNum: %" PRIu64,
                        compileInfo->vectorCoreNum),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = 0UL;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(
        ubSize <= CACHE_BUF_SIZE,
        OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo failed, ubSize: %" PRIu64 ", at least: %" PRIu64 ".",
                ubSize, CACHE_BUF_SIZE),
        return ge::GRAPH_FAILED);
    compileInfo->ubSize = ubSize;

    compileInfo->cacheLineSize = Ops::Base::GetCacheLineSize(context);
    OP_CHECK_IF(compileInfo->cacheLineSize == 0UL,
                OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo failed, cacheLineSize: %" PRIu64 ".",
                        compileInfo->cacheLineSize),
                return ge::GRAPH_FAILED);

    compileInfo->ubBlockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(compileInfo->ubBlockSize == 0UL,
                OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo failed, ubBlockSize: %" PRIu64 ".",
                        compileInfo->ubBlockSize),
                return ge::GRAPH_FAILED);

    compileInfo->vRegSize = Ops::Base::GetVRegSize(context);
    OP_CHECK_IF(compileInfo->vRegSize == 0UL,
                OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo failed, vRegSize: %" PRIu64 ".",
                        compileInfo->vRegSize),
                return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(),
            "coreNum: %" PRIu64 ", ubSize: %" PRIu64 ", cacheLineSize: %" PRIu64 ", ubBlockSize: %" PRIu64
            ", vRegSize: %" PRIu64,
            compileInfo->vectorCoreNum, compileInfo->ubSize, compileInfo->cacheLineSize, compileInfo->ubBlockSize,
            compileInfo->vRegSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LpNormReduce)
    .Tiling(Tiling4LpNormReduceFunc)
    .TilingParse<ReduceOpCompileInfo>(TilingPrepare4LpNormReduce);
} // namespace optiling
