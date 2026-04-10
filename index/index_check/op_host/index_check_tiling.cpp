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
 * \file index_check_tiling.cpp
 * \brief IndexCheck tiling implementation
 */

#include "op_host/tiling_templates_registry.h"
#include "platform/platform_info.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "register/op_def_registry.h"
#include "index_check_tiling.h"

using namespace ge;
using namespace AscendC;
using Ops::NN::Optiling::TilingRegistry;

namespace {
const std::string OP_NAME = "IndexCheck";
}

namespace optiling {
static void PrintInfo(const IndexCheckTilingData* params)
{
    OP_LOGD(OP_NAME.c_str(), "op [TilingData] : total_elements=%ld.", params->get_total_elements());
    OP_LOGD(OP_NAME.c_str(), "op [TilingData] : core_num=%ld.", params->get_core_num());
    OP_LOGD(OP_NAME.c_str(), "op [TilingData] : elements_per_core=%ld.", params->get_elements_per_core());
    OP_LOGD(OP_NAME.c_str(), "op [TilingData] : former_core_num=%ld.", params->get_former_core_num());
    OP_LOGD(OP_NAME.c_str(), "op [TilingData] : input_dim_num=%ld.", params->get_input_dim_num());
    OP_LOGD(OP_NAME.c_str(), "op [TilingData] : tensors_num=%ld.", params->get_tensors_num());
    for (int64_t i = 0; i < params->get_input_dim_num(); i++) {
        OP_LOGD(OP_NAME.c_str(), "op [TilingData] : dim_bounds[%ld]=%ld.", i, params->get_dim_bounds(i));
    }
}

static ge::graphStatus Tiling4IndexCheck(gert::TilingContext* context)
{
    OP_LOGD(OP_NAME.c_str(), "Tiling4IndexCheck is running.");
    
    auto compile_info = static_cast<const IndexCheckCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    
    auto tiling = context->GetTilingData<IndexCheckTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    // Step 1: Get input tensor shape and calculate dimension bounds
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t inputDimNum = xShape->GetStorageShape().GetDimNum();
    
    // Calculate dimension bounds (dimension size for each dimension)
    int64_t dimBounds[MAX_DIM_NUM] = {0};
    for (int64_t i = 0; i < inputDimNum; i++) {
        dimBounds[i] = xShape->GetStorageShape().GetDim(i);
    }
    
    // Step 2: Get indices list information
    // Input 0 is x, input 1 is aclTensorList containing all index tensors
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto idxInstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxInstanceInfoPtr);
    int64_t tensorsNum = idxInstanceInfoPtr->GetInstanceNum();
    
    OP_CHECK_IF(tensorsNum <= 0, 
                OP_LOGE(context, "tensorsNum must be greater than 0, got %ld", tensorsNum),
                return ge::GRAPH_FAILED);
    
    // Step 3: Get elements per tensor (all tensors have the same shape)
    auto firstIndexShape = context->GetDynamicInputShape(1, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, firstIndexShape);
    int64_t elementsPerTensor = firstIndexShape->GetStorageShape().GetShapeSize();
    
    // Step 4: Distribute work across cores
    // Each core processes the same position range across all tensors
    int64_t coreNum = compile_info->core_num;
    OP_CHECK_IF(coreNum <= 0, 
                OP_LOGE(context, "coreNum must be greater than 0, got %ld", coreNum),
                return ge::GRAPH_FAILED);
    
    // Determine how many cores to use
    // Use all available cores, or fewer if data is small
    int64_t usedCoreNum = std::min(elementsPerTensor, coreNum);
    if (usedCoreNum == 0) {
        usedCoreNum = 1;
    }
    
    // Calculate base elements per core and remainder
    int64_t baseElementsPerCore = elementsPerTensor / usedCoreNum;
    int64_t remainder = elementsPerTensor % usedCoreNum;
    
    // Number of cores that handle one extra element
    int64_t formerCoreNum = remainder;
    // Number of elements for former cores (one extra)
    int64_t formerCoreElements = baseElementsPerCore + 1;
    // Number of elements for tail cores
    int64_t tailCoreElements = baseElementsPerCore;
    
    // Total elements = elements per tensor * number of tensors
    int64_t totalElements = elementsPerTensor * tensorsNum;
    
    // Step 5: Set tiling data
    tiling->set_total_elements(totalElements);
    tiling->set_core_num(usedCoreNum);
    tiling->set_elements_per_core(baseElementsPerCore);
    tiling->set_former_core_num(remainder);
    tiling->set_input_dim_num(inputDimNum);
    tiling->set_tensors_num(tensorsNum);
    
    // Set dimension bounds
    for (int64_t i = 0; i < MAX_DIM_NUM; i++) {
        tiling->set_dim_bounds(i, dimBounds[i]);
    }
    
    // Set block dimension
    context->SetBlockDim(usedCoreNum);
    
    PrintInfo(tiling);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareIndexCheck(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init IndexCheckTiling.");
    auto ci = context->GetCompiledInfo<IndexCheckCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, ci);
    
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ci->core_num = ascendcPlatform.GetCoreNumAiv();
    
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ci->ub_size = ubSize;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4IndexCheck(gert::TilingParseContext* context)
{
    auto compile_info = context->GetCompiledInfo<IndexCheckCompileInfo>();
    OP_CHECK_IF(compile_info == nullptr, OP_LOGE(OP_NAME, "compile_info is nullptr!"), return ge::GRAPH_FAILED);
    
    return TilingPrepareIndexCheck(context);
}

IMPL_OP_OPTILING(IndexCheck)
    .Tiling(Tiling4IndexCheck)
    .TilingParse<IndexCheckCompileInfo>(TilingPrepare4IndexCheck);
} // namespace optiling
