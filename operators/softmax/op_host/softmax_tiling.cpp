/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file softmax_tiling.cpp
 * \brief Softmax Tiling 实现 (arch35)
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/op_impl_registry.h"
#include "softmax_tiling_data.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace Ops::Base;

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

struct SoftmaxCompileInfo {
    uint64_t blockSize;
    int32_t coreNum;
    int64_t ubSize;
};

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto compileInfo = static_cast<const SoftmaxCompileInfo*>(context->GetCompileInfo());
    if (compileInfo != nullptr) {
        coreNum = compileInfo->coreNum;
        ubSize = compileInfo->ubSize;
        OP_LOGD(context->GetNodeName(), "Got core num and ub size from compile info: coreNum=%ld, ubSize=%ld", coreNum, ubSize);
        return ge::GRAPH_SUCCESS;
    }

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, int64_t& reduceDim, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    OP_CHECK_IF(
        inputShapeX.GetShapeSize() != outShapeY.GetShapeSize(),
        OP_LOGE(context, "Softmax: shape mismatch: x=%ld, y=%ld",
            inputShapeX.GetShapeSize(), outShapeY.GetShapeSize()),
        return ge::GRAPH_FAILED);

    // 获取 dim 属性
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* dimAttr = attrs->GetListInt(0);
    if (dimAttr == nullptr || dimAttr->GetSize() == 0) {
        reduceDim = -1;
    } else {
        OP_CHECK_IF(dimAttr->GetSize() != 1,
            OP_LOGE(context, "dim attr must have size 1, got %ld", dimAttr->GetSize()),
            return ge::GRAPH_FAILED);
        reduceDim = dimAttr->GetData()[0];
    }

    // 处理负索引
    int64_t rank = inputShapeX.GetDimNum();
    if (reduceDim < 0) {
        reduceDim += rank;
    }
    OP_CHECK_IF(reduceDim < 0 || reduceDim >= rank,
        OP_LOGE(context, "dim out of range: %ld, rank=%ld", reduceDim, rank),
        return ge::GRAPH_FAILED);

    // 计算总的元素数量
    totalIdx = inputShapeX.GetShapeSize();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalIdx;
    int64_t reduceDim;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, reduceDim, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(SoftmaxTilingData), 0, sizeof(SoftmaxTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 获取输入shape
    auto inputX = context->GetInputShape(0);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    int64_t rank = inputShapeX.GetDimNum();

    // 计算 batch_size 和 reduce_size
    int64_t reduceDimSize = inputShapeX.GetDim(reduceDim);
    int64_t batchSize = 1;
    int64_t innerSize = 1;
    for (int64_t i = 0; i < reduceDim; ++i) {
        batchSize *= inputShapeX.GetDim(i);
    }
    for (int64_t i = reduceDim + 1; i < rank; ++i) {
        innerSize *= inputShapeX.GetDim(i);
    }

    // 填充 tiling 参数
    tiling->batch_size = batchSize;
    tiling->reduce_size = reduceDimSize;
    tiling->inner_size = innerSize;
    tiling->block_dim = coreNum;
    tiling->sample_per_core = CeilDiv(batchSize, coreNum);
    tiling->dtype = static_cast<int32_t>(dataType);
    tiling->dtype_size = (dataType == ge::DT_FLOAT) ? TYPE_SIZE : 2;

    context->SetBlockDim(coreNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForSoftmax(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE("TilingPrepareForSoftmax", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "TilingPrepareForSoftmax enter.");

    auto compileInfoPtr = context->GetCompiledInfo<SoftmaxCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr,
        OP_LOGE(context->GetNodeName(), "compileInfoPtr is null"),
        return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr,
        OP_LOGE(context->GetNodeName(), "platformInfoPtr is null"),
        return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfoPtr->coreNum <= 0),
        OP_LOGE(context->GetNodeName(), "Get core num failed, core num: %ld", compileInfoPtr->coreNum),
        return ge::GRAPH_FAILED);

    uint64_t ubSizeTemp = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeTemp);
    compileInfoPtr->ubSize = static_cast<int64_t>(ubSizeTemp);
    OP_CHECK_IF((compileInfoPtr->ubSize <= 0),
        OP_LOGE(context->GetNodeName(), "Get ub size failed, ub size: %ld", compileInfoPtr->ubSize),
        return ge::GRAPH_FAILED);

    compileInfoPtr->blockSize = Ops::Base::GetUbBlockSize(context);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingPrepareForSoftmax);

} // namespace optiling
