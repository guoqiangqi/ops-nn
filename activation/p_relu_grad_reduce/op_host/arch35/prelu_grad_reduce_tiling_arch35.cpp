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
 * \file prelu_grad_reduce_tiling_arch35.cpp
 * \brief tiling for prelu_grad_reduce
 */

#include <vector>
#include "prelu_grad_reduce_tiling_arch35.h"
#include "activation/p_relu_grad_reduce/op_kernel/arch35/prelu_grad_reduce_dag.h"
#include "activation/p_relu_grad_reduce/op_kernel/arch35/prelu_grad_reduce_struct.h"
#include "tiling/tiling_api.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "atvoss/reduce/reduce_tiling.h"
#include "atvoss/reduce/reduce_tiling_data.h"
#include "tiling_base/tiling_util.h"
#include "error_util.h"
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"

using namespace Ops::Base;

namespace optiling
{
static constexpr int32_t SIZE8 = 8;
static constexpr int32_t SIZE4 = 4;
static constexpr int32_t SIZE2 = 2;
static ge::graphStatus DoTiling(gert::TilingContext* context, ReduceOpInputParam& opInput, ReduceTilingKey& key)
{
    ge::graphStatus status = ge::GRAPH_FAILED;

    if (ge::GetSizeByDataType(opInput.inputDtype) == SIZE8) {
        status = Tiling4ReduceOp<PreluGradReduce::PreluGradReduceDag<int64_t, int64_t>::OpDag>(context, opInput, key);
    } else if (ge::GetSizeByDataType(opInput.inputDtype) == SIZE4) {
        status = Tiling4ReduceOp<PreluGradReduce::PreluGradReduceDag<float, float>::OpDag>(context, opInput, key);
    } else if (ge::GetSizeByDataType(opInput.inputDtype) == SIZE2) {
        status = Tiling4ReduceOp<PreluGradReduce::PreluGradReduceDag<half, float>::OpDag>(context, opInput, key);
    }
    OP_TILING_CHECK(
        (status == ge::GRAPH_FAILED),
        VECTOR_INNER_ERR_REPORT_TILIING(
            context->GetNodeName(), "PReluGradReduce Tiling failed, dtype shoude be in (bfloat16/float16/float/int32/int64)"),
        return ge::GRAPH_FAILED);
    return status;
}

static ge::graphStatus Tiling4DslPreluGradReduce(gert::TilingContext* context, const ReduceOpCompileInfo* compileInfo)
{
    OpInfo opInfo(compileInfo->dslCompileInfo.get());
    std::vector<gert::Shape> inputShapes;
    auto inputShape = context->GetInputShape(0);
    inputShapes.push_back(Ops::Base::EnsureNotScalar(inputShape->GetStorageShape()));
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto desc = context->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, desc);
    DataType dataType = desc->GetDataType();
    ge::DataType axesDtype;
    std::vector<int64_t> axes;
    ge::graphStatus status = optiling::ReduceOpTmpl::GetInputDtype(context, 1, axesDtype);
    OP_TILING_CHECK((status == ge::GRAPH_FAILED),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "PreluGradReduce get axes dtype failed"),
                    return ge::GRAPH_FAILED);
    if (axesDtype == ge::DT_INT32) {
        status = optiling::ReduceOpTmpl::GetConstInputData<int32_t>(context, 1, axes);
    } else if (axesDtype == ge::DT_INT64) {
        status = optiling::ReduceOpTmpl::GetConstInputData<int64_t>(context, 1, axes);
    }
    OP_TILING_CHECK((status == ge::GRAPH_FAILED),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "PreluGradReduce get axes const input failed"),
                    return ge::GRAPH_FAILED);
    opInfo.SetInputShape(&inputShapes);
    opInfo.SetInputType(&dataType);
    opInfo.SetAxes(&axes);
    OP_TILING_CHECK(!DoAutoTiling(context, &opInfo),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "Call DoAutoTiling failed."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void GetPreluGradReduceAxes(gert::TilingContext* context, ReduceOpInputParam& opInput)
{
    auto features = context->GetInputShape(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, features);
    auto weight = context->GetInputShape(2);
    OPS_CHECK_NULL_WITH_CONTEXT(context, weight);
    gert::Shape featureShape = Ops::Base::EnsureNotScalar(features->GetStorageShape());
    gert::Shape weightShape = Ops::Base::EnsureNotScalar(weight->GetStorageShape());
    std::vector<int64_t> axes;
    size_t featureDimNum = featureShape.GetDimNum();
    size_t weightDimNum = weightShape.GetDimNum();

    if (weightShape.GetShapeSize() == 1L) {
        for (size_t i = 0; i < featureDimNum; i++) {
            opInput.axes.push_back(i);
        }
    } else if (weightDimNum == featureDimNum - 1 && weightDimNum > 1) {
        opInput.axes.push_back(0);
        for (size_t i = 1; i < featureDimNum; i++) {
            if (featureShape.GetDim(i) != weightShape.GetDim(i) && weightShape.GetDim(i) == 1) {
                opInput.axes.push_back(i);
            }
        }
    } else {
        for (size_t i = 0; i < featureDimNum; i++) {
            opInput.axes.push_back(i);
        }
        if (opInput.axes.size() > 1) {
           opInput.axes.erase(opInput.axes.begin() + 1); 
        }
    }
}

static ge::graphStatus Tiling4PreluGradReduce(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const ReduceOpCompileInfo*>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, compileInfo, ge::GRAPH_FAILED);
    if (!compileInfo->isAscendC) {
        return Tiling4DslPreluGradReduce(context, compileInfo);
    }
    ReduceOpInputParam opInput;
    OP_TILING_CHECK((ReduceOpTmpl::GetInputParam(context, opInput, 2) == ge::GRAPH_FAILED),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "PReluGradReduce get input param failed"),
                    return ge::GRAPH_FAILED);

    GetPreluGradReduceAxes(context, opInput);

    ReduceTilingKey key;
    OP_TILING_CHECK((DoTiling(context, opInput, key) == ge::GRAPH_FAILED),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "DoTiling Failed for PreluGradReduce"),
                    return ge::GRAPH_FAILED);

    const uint64_t tilingKey = GET_TPL_TILING_KEY(key.patternID, key.loopARCount, key.loopInnerARCount);
    OP_LOGI(context->GetNodeName(), "patternID:%u, loopARCount:%u, loopInnerARCount:%u, Tiling Key is:%lu",
            key.patternID, key.loopARCount, key.loopInnerARCount, tilingKey);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4PreluGradReduce(gert::TilingParseContext* context)
{
    return TilingPrepare4ReduceOp(context);
}

IMPL_OP_OPTILING(PReluGradReduce).Tiling(Tiling4PreluGradReduce).TilingParse<ReduceOpCompileInfo>(TilingPrepare4PreluGradReduce);
}  // namespace optiling