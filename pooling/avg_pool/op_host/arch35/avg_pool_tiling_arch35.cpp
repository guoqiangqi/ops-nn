/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021. All rights reserved.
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
#include "auto_tiling_context.h"
#include "pooling/avg_pool/op_host/avg_pool_tiling_common.h"
#include "runtime/runtime2_util.h"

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
