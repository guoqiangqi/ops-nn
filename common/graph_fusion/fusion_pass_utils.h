/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#ifndef OPS_BUILT_IN_FUSION_PASS_COMMON_FUSION_COMMON_UTILS_H_
#define OPS_BUILT_IN_FUSION_PASS_COMMON_FUSION_COMMON_UTILS_H_

#include <set>
#include <string>
#include "platform/soc_spec.h"
#include "runtime/runtime/base.h"

namespace ge {

const std::set<std::string> PLATFORM_A2 = {"Ascend910B"};
const std::set<std::string> PLATFORM_A3 = {"Ascend910_93"};
const std::set<std::string> NPUARCH_310P = {std::to_string(static_cast<uint32_t>(NpuArch::DAV_2002))};
const std::set<std::string> NPUARCH_A2A3 = {std::to_string(static_cast<uint32_t>(NpuArch::DAV_2201))};
const std::set<std::string> NPUARCH_A5 = {std::to_string(static_cast<uint32_t>(NpuArch::DAV_3510))};

NpuArch GetNpuArch();
bool IsRegBase();

} // namespace ge
#endif // OPS_BUILT_IN_FUSION_PASS_COMMON_FUSION_COMMON_UTILS_H_
