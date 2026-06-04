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

#include "fusion_pass_utils.h"
#include "log/log.h"
#include <cstdlib>
#include <set>

namespace ge {

constexpr size_t NPU_ARCH_VAL_MAX_LEN = 32;

NpuArch GetNpuArch()
{
    char npuArchValStr[NPU_ARCH_VAL_MAX_LEN] = {0};
    if (rtGetSocSpec("version", "NpuArch", npuArchValStr, NPU_ARCH_VAL_MAX_LEN) != RT_ERROR_NONE) {
        OP_LOGW("fusion_pass_utils", "call rtGetSocSpec failed.");
        return NpuArch::DAV_RESV;
    }
    uint32_t npuArchVal = 0;
    try {
        npuArchVal = static_cast<uint32_t>(std::strtoul(npuArchValStr, nullptr, 10));
    } catch (const std::exception& e) {
        OP_LOGW("fusion_pass_utils", "strtoul %s to uint32_t value failed, reason: %s", npuArchValStr, e.what());
        return NpuArch::DAV_RESV;
    }
    OP_LOGI(
        "fusion_pass_utils", "npu arch get from rtGetSocSpec: %s, change to uint32_t: %u", npuArchValStr, npuArchVal);
    return static_cast<NpuArch>(npuArchVal);
}

bool IsRegBase()
{
    static const std::set<NpuArch> supportNpuArchList = {NpuArch::DAV_3510, NpuArch::DAV_5102};
    NpuArch npuArch = GetNpuArch();
    if (supportNpuArchList.count(npuArch) == 0) {
        OP_LOGI("fusion_pass_utils", "npu arch is: %u, not regbase npu arch", npuArch);
        return false;
    }
    return true;
}

} // namespace ge