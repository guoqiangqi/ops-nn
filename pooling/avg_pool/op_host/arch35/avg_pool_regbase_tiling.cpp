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
 * \file avg_pool_tiling.cpp
 * \brief
 */

#include "tiling/tiling_templates_registry.h"
#include "pooling/avg_pool/op_host/avg_pool_tiling_common.h"

using namespace AscendC;
using optiling::TilingRegistry;
namespace optiling
{

ge::graphStatus Tiling4AvgPoolRegBase(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

}  // namespace optiling