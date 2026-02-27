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
 * \file sorted_sparse_segment_mean_grad_tiling.cpp
 * \brief
 */

#include "tiling/tiling_templates_registry.h"
#include "sorted_sparse_segment_mean_grad_tiling_base.h"

using namespace AscendC;
namespace optiling {
constexpr int32_t DEPENDENCY_INPUT_INDEX = 4;

ge::graphStatus Tiling4SortedSparseSegmentMeanGrad(gert::TilingContext* context) 
{
     return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4SortedSparseSegmentMeanGrad(gert::TilingParseContext* context) 
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_LOGE_IF(platformInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "platformInfoPtr is null");

    auto compileInfoPtr = context->GetCompiledInfo<SortedSparseSegmentMeanGradCompileInfo>();
    OP_LOGE_IF(compileInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "compileInfoPtr is null");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNum();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SortedSparseSegmentMeanGrad)
    .Tiling(Tiling4SortedSparseSegmentMeanGrad)
    .TilingParse<SortedSparseSegmentMeanGradCompileInfo>(TilingPrepare4SortedSparseSegmentMeanGrad)
    .TilingInputsDataDependency({DEPENDENCY_INPUT_INDEX});

}  // namespace optiling
 