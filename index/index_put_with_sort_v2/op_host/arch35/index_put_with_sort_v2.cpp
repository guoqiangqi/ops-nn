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
 * \file index_put_with_sort_v2.cpp
 * \brief IndexPutWithSortV2 regbase tiling file
 */

#include "op_host/tiling_templates_registry.h"
#include "index_put_with_sort_v2.h"

namespace optiling {

ge::graphStatus Tiling4IndexPutWithSortV2(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling for IndexPutWithSortV2 is running.");
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4IndexPutWithSortV2(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct IndexPutWithSortV2CompileInfo {};
IMPL_OP_OPTILING(IndexPutWithSortV2).Tiling(Tiling4IndexPutWithSortV2).TilingParse<IndexPutWithSortV2CompileInfo>(TilingPrepare4IndexPutWithSortV2);

} // namespace optiling