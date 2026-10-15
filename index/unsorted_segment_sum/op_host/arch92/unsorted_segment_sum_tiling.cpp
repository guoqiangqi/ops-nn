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
 * \file unsorted_segment_sum_tiling.cpp
 * \brief unsorted_segment_sum_tiling
 */

#include "unsorted_segment_sum_tiling.h"
#include "op_host/tiling_templates_registry.h"

using namespace Ops::NN::Optiling;
namespace optiling {
ge::graphStatus Tiling4UnsortedSegmentSumForAscendC(gert::TilingContext* context)
{
    OP_LOGE(context->GetNodeName(), "[USS_DBG] enter tiling entry Tiling4UnsortedSegmentSumForAscendC.");
    auto ret = TilingRegistry::GetInstance().DoTilingImpl(context);
    OP_LOGE(context->GetNodeName(), "[USS_DBG] tiling entry finished, ret: %d, tilingKey: %llu, blockDim: %u.",
            static_cast<int32_t>(ret), context->GetTilingKey(), context->GetBlockDim());
    return ret;
}
} // namespace optiling
