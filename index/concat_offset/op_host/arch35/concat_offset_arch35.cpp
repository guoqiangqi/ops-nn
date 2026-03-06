/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


/*!
 * \file concat_offset_arch35.cpp
 * \brief
 */

#include "concat_offset_arch35.h"
#include "concat_offset_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "error_util.h"

namespace optiling {
static ge::graphStatus Tiling4ConcatOffset(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "ConcatOffsetTiling running begin");
  auto compileInfo = context->GetCompileInfo<ConcatOffsetCompileParams>();
  OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
  if (compileInfo->isAscendc) {
      return ConcatOffsetTilingForAscendC(context);
  }
  const gert::StorageShape* runtime_x_shape_ptr = context->GetDynamicInputShape(1, 0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, runtime_x_shape_ptr);
  const gert::Shape& x_shape = Ops::Base::EnsureNotScalar(runtime_x_shape_ptr->GetStorageShape());

  // set tiling data
  ConcatOffsetTilingParams* tiling_data_ptr = context->GetTilingData<ConcatOffsetTilingParams>();
  OPS_CHECK_NULL_WITH_CONTEXT(context, tiling_data_ptr);
  tiling_data_ptr->input_num = x_shape.GetDimNum() == 0 ? 1 : x_shape.GetDim(0);

  // set block dim = 1
  context->SetBlockDim(1);

  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ConcatOffset(gert::TilingParseContext* context) {
  OP_LOGD(context->GetNodeName(), "TilingPrepareForConcatOffset running begin");
  auto compile_info = GetCompileInfoPtr<ConcatOffsetCompileParams>(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);

  compile_info->isAscendc = Ops::NN::OpTiling::IsRegbaseSocVersion(context);
  if (compile_info->isAscendc) {
    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compile_info->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK((compile_info->core_num <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get core num."), return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compile_info->ubSize = static_cast<int64_t>(ubSize);
    OP_TILING_CHECK((compile_info->ubSize <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get ub size."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
  }

  std::unique_ptr<nlohmann::json> parsed_object_cinfo = GetCompileInfoJson(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, parsed_object_cinfo);
  const nlohmann::json& vars = (*parsed_object_cinfo)["vars"];
  ReadCompileItem(vars, "core_num", compile_info->core_num, 1);

  return ge::GRAPH_SUCCESS;
}

// register tiling interface of the ConcatOffset op.
IMPL_OP_OPTILING(ConcatOffset)
    .TilingInputsDataDependency({0})
    .Tiling(Tiling4ConcatOffset)
    .TilingParse<ConcatOffsetCompileParams>(TilingPrepare4ConcatOffset);
}  // namespace optiling
