/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
#ifndef RUNTIME_KB_RUNTIME_KB_API_H
#define RUNTIME_KB_RUNTIME_KB_API_H

#include <string>
#include "exe_graph/runtime/tiling_context.h"
#include "register/tuning_tiling_registry.h"

namespace RuntimeKb {
bool InitBank(fe::PlatFormInfos *platInfo);
uint32_t QueryBank(const void* src, size_t src_len, const std::string &op_type,
    tuningtiling::TuningTilingDefPtr &tiling);
uint32_t QueryBank(const void *src, size_t src_len, const std::string &op_type, const std::string &soc_version,
    uint32_t core_num, tuningtiling::TuningTilingDefPtr &tiling);
}

#endif