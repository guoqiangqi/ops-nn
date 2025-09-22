/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_backprop_filter_context_utils.h
 * \brief
 */

#ifndef CONV_BACKPROP_FILTER_CONTEXT_UTILS_H_
#define CONV_BACKPROP_FILTER_CONTEXT_UTILS_H_

#include <exe_graph/runtime/tiling_context.h>
#include "common/op_host/op_tiling/tbe_tiling_api.h"

namespace Ops {
namespace NN {
namespace Conv {
using namespace optiling;
bool SetConv3dBpFilterV2RunInfo(const gert::TilingContext *context, Conv3dBpFilterV2RunInfo &runInfoV2);
}
}
}
#endif // CONV_BACKPROP_FILTER_CONTEXT_UTILS_H_