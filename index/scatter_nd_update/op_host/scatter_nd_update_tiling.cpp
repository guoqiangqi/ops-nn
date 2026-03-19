/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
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
 * \file scatter_nd_update.cc
 * \brief
 */
#include "scatter_nd_update_tiling.h"
#include "scatter_nd_update_tiling_arch35.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "tiling/tiling_api.h"

namespace optiling {

static ge::graphStatus Tiling4ScatterNdUpdate(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "ScatterNdUpdateTiling running begin");
  OP_LOGD(context->GetNodeName(), "Tiling4ScatterNdAdd running ScatterNdUpdate tiling.");
  ScatterNdUpdateTiling tiling(context);
  return tiling.DoTiling();
}

ge::graphStatus TilingPrepareScatterNdUpdateForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init ScatterNdUpdate Tiling.");
    auto compile_info = reinterpret_cast<ScatterNdUpdateCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compile_info->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compile_info->core_num <= 0),
                    OP_LOGE(context->GetNodeName(), "Failed to core num."),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compile_info->ub_size = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compile_info->ub_size <= 0),
                    OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ScatterNdUpdate(gert::TilingParseContext* context) {
  TilingPrepareScatterNdUpdateForAscendC(context);
  OP_LOGD(context->GetNodeName(), "AscendC TilingPrepare4ScatterNdUpdate success.");
  return ge::GRAPH_SUCCESS;
}

// register tiling interface of the ScatterNdUpdate op.
IMPL_OP_OPTILING(ScatterNdUpdate)
    .Tiling(Tiling4ScatterNdUpdate)
    .TilingParse<ScatterNdUpdateCompileInfo>(TilingPrepare4ScatterNdUpdate);
}  // namespace optiling
