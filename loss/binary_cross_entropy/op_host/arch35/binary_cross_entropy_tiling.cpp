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
 * \file binary_cross_entropy_tiling.cpp
 * \brief binary_cross_entropy source file
 */
#include "binary_cross_entropy_tiling.h"
#include "binary_cross_entropy_tiling_arch35.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace optiling {
bool IsInAxis(std::vector<int64_t>& input, int64_t value) {
  for (size_t i = 0; i < input.size(); i++) {
    if (input[i] == value) {
      return true;
    }
  }
  return false;
}

ge::graphStatus Tiling4BinaryCrossEntropy(gert::TilingContext* context) {
  auto compileInfo = static_cast<const BinaryCrossEntropyCompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
  BinaryCrossEntropyTiling baseOpTiling(context);
  return baseOpTiling.RunTiling(compileInfo);
}

ge::graphStatus TilingPrepare4ReduceOp(gert::TilingParseContext* context, ReduceOpCompileInfo* compileInfo)
{
auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->vectorCoreNum == 0UL),
        OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo Failed, vectorCoreNum:%lu",
                                        compileInfo->vectorCoreNum),
        return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= CACHE_BUF_SIZE,
                    OP_LOGE(context->GetNodeName(),
                                                    "ReduceOp GetHardwareInfo Failed, ubSize:%lu, at least:%lu.",
                                                    compileInfo->ubSize, CACHE_BUF_SIZE),
                    return ge::GRAPH_FAILED);
    compileInfo->ubSize = ubSize;

    compileInfo->cacheLineSize = Ops::Base::GetCacheLineSize(context);
    OP_CHECK_IF(
        compileInfo->cacheLineSize == 0UL,
        OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo Failed, cacheLineSize:%lu.",
                                        compileInfo->cacheLineSize),
        return ge::GRAPH_FAILED);

    compileInfo->ubBlockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(
        compileInfo->ubBlockSize == 0UL,
        OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo Failed, ubBlockSize:%lu.",
                                        compileInfo->ubBlockSize),
        return ge::GRAPH_FAILED);

    compileInfo->vRegSize = Ops::Base::GetVRegSize(context);
    OP_CHECK_IF(
        compileInfo->vRegSize == 0UL,
        OP_LOGE(context->GetNodeName(), "ReduceOp GetHardwareInfo Failed, vRegSize:%lu.",
                                        compileInfo->vRegSize),
        return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "GetCoreNum:%lu, ubSize:%lu, cacheLineSize:%lu, ubBlockSize:%lu, vRegSize:%lu",
            compileInfo->vectorCoreNum, compileInfo->ubSize, compileInfo->cacheLineSize, compileInfo->ubBlockSize,
            compileInfo->vRegSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4BinaryCrossEntropy(gert::TilingParseContext* context) {
  auto compileInfo = context->GetCompiledInfo<BinaryCrossEntropyCompileInfo>();
  OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
  fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
  OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
  
  return TilingPrepare4ReduceOp(context, &compileInfo->opInfo);
}

// register tiling interface of the BinaryCrossEntropy op.
IMPL_OP_OPTILING(BinaryCrossEntropy)
    .Tiling(Tiling4BinaryCrossEntropy)
    .TilingParse<BinaryCrossEntropyCompileInfo>(TilingPrepare4BinaryCrossEntropy);
}  // namespace optiling
