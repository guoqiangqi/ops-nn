/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATMUL_COMMON_OP_HOST_NPU_ARCH_UTIL_H_
#define MATMUL_COMMON_OP_HOST_NPU_ARCH_UTIL_H_

#include <cstdint>

#include "platform/platform_info.h"
#include "platform/soc_spec.h"
#include "tiling/platform/platform_ascendc.h"

namespace ops {

inline bool GetNpuArch(int32_t& npuArch)
{
    auto& manager = fe::PlatformInfoManager::Instance();
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    if (manager.GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) == 0) {
        fe::PlatFormInfos platformInfos;
        fe::OptionalInfos optionalInfos;
        if (manager.GetPlatformInfos(optionalInfo.soc_version, platformInfos, optionalInfos) == 0) {
            const auto arch = platform_ascendc::PlatformAscendC(&platformInfos).GetCurNpuArch();
            if (arch != NpuArch::DAV_RESV) {
                npuArch = static_cast<int32_t>(arch);
                return true;
            }
        }
        npuArch = platformInfo.soc_info.arch_type;
        return true;
    }

    fe::PlatFormInfos platformInfos;
    fe::OptionalInfos optionalInfos;
    if (manager.GetPlatformInfoWithOutSocVersion(platformInfos, optionalInfos) != 0) {
        return false;
    }
    const auto arch = platform_ascendc::PlatformAscendC(&platformInfos).GetCurNpuArch();
    if (arch == NpuArch::DAV_RESV) {
        return false;
    }
    npuArch = static_cast<int32_t>(arch);
    return true;
}

} // namespace ops

#endif // MATMUL_COMMON_OP_HOST_NPU_ARCH_UTIL_H_
