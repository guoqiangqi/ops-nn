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
 * \file conv_backprop_filter_context_utils.h
 * \brief
 */

#ifndef CONV_BACKPROP_FILTER_CONTEXT_UTILS_H_
#define CONV_BACKPROP_FILTER_CONTEXT_UTILS_H_

#include <exe_graph/runtime/tiling_context.h>
#include "common/op_host/op_tiling/tbe_tiling_api.h"

using namespace optiling;

namespace Ops {
namespace NN {
namespace Conv {

bool SetConv3dBpFilterV2RunInfo(const gert::TilingContext *context, Conv3dBpFilterV2RunInfo &runInfoV2);
}
}
}
#endif // CONV_BACKPROP_FILTER_CONTEXT_UTILS_H_