/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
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
 * \file conv3d_backprop_filter_v2_tiling.cc
 * \brief
 */
#include "conv3d_backprop_filter_v2_tiling.h"
#include "arch32/conv3d_backprop_filter_v2_base_tiling.h"

#include <map>
#include <numeric>
#include "register/op_impl_registry.h"
#include "common/op_host/op_tiling/tiling_templates_registry.h"
#include "common/op_host/op_tiling/platform_util.h"

namespace Ops {
namespace NN {
namespace Conv {

// using Conv3DBpFilterV2Tiling = Ops::NN::Conv::Conv3DBackpropFilterV2Tiling;

REGISTER_TILING_TEMPLATE("Conv3DBackpropFilterV2", Conv3DBackpropFilterV2Tiling, 1);

static ge::graphStatus Conv3DBackpropFilterV2TilingFunc(gert::TilingContext *context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingParseForConv3DBackpropFilterV2(gert::TilingParseContext *context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_LOGE_IF(platformInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "platformInfoPtr is null");

    auto compileInfoPtr = context->GetCompiledInfo<Conv3DBackpropV2CompileInfo>();
    OP_LOGE_IF(compileInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "compileInfo is null");

    // 此函数会将platformInfoPtr中的soc_version传递给compileInfoPtr，在tiling中尽量使用compileInfoPtr->soc_version来获取平台信息
    PlatformUtil::ParseRuntimePlatformInfo(*compileInfoPtr, context->GetNodeName(), *platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->core_num = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->shortSocVersion = ascendcPlatform.GetSocVersion();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Conv3DBackpropFilterV2)
    .Tiling(Conv3DBackpropFilterV2TilingFunc)
    .TilingParse<Conv3DBackpropV2CompileInfo>(TilingParseForConv3DBackpropFilterV2);

}  // namespace Conv
}  // namespace NN
}  // namespace Ops
