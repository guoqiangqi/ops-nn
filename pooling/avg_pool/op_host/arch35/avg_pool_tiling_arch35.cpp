/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool.cc
 * \brief tiling function of avg_pool
 */
// #include <map>
// #include <nlohmann/json.hpp>
// #include <string>

// #include "cube_tiling_new.h" // test for delete
// #include "cube_tiling.h"  // test for delete
// #include "error_log.h"
// #include "error_util.h"
// #include "graph/debug/ge_log.h"
// #include "graph/node.h"
// #include "graph/op_desc.h"
// #include "graph/utils/op_desc_utils.h"
// #include "graph/utils/type_utils.h"
// #include "op_log.h"
// #include "op_tiling.h"
// #include "op_tiling_util.h"

#include "register/op_impl_registry.h"
//#include "auto_tiling_context.h"
#include "pooling/avg_pool/op_host/avg_pool_tiling_common.h"
//#include "runtime/runtime2_util.h"

namespace gert {
/**
 * @brief Op tiling compile info parse function of AvgPool (runtime2.0).
 * @param [inout] context
 * @return succeeded or not
 */
ge::graphStatus TilingPrepareForAvgPool(TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Op tiling function of AvgPool (runtime2.0).
 * @param [inout] context
 * @return ucceeded or not
 */
ge::graphStatus TilingForAvgPool(TilingContext* context)
{
    return optiling::Tiling4AvgPoolRegBase(context);
}

// register op tiling interface of AvgPool (runtime2.0)
IMPL_OP_OPTILING(AvgPool).Tiling(TilingForAvgPool).TilingParse<AvgPoolTilingParseInfo>(TilingPrepareForAvgPool);
} // namespace gert
