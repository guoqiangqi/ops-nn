/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fusion_pass_utils.h"
#include "log/log.h"
#include <cstdlib>
#include <set>

namespace ge {

bool IsRegBase()
{
    static const std::set<NpuArch> supportNpuArchList = {NpuArch::DAV_3510, NpuArch::DAV_5102};
    NpuArch npuArch = Ops::Base::GetCurNpuArch();
    if (supportNpuArchList.count(npuArch) == 0) {
        OP_LOGI("fusion_pass_utils", "npu arch is: %u, not regbase npu arch", npuArch);
        return false;
    }
    return true;
}

} // namespace ge