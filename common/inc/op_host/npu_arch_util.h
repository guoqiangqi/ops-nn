/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_HOST_NPU_ARCH_UTIL_H_
#define OP_HOST_NPU_ARCH_UTIL_H_

#include <cstdint>
#include <cstdlib>
#include <string>
#include "log/log.h"
#include "runtime/runtime/base.h"
#include "acl/acl_rt.h"
#include "platform/platform_info.h"

#if defined(__has_include)
#if __has_include("acl/acl_platform.h")
#include "acl/acl_platform.h"
#define OPS_NN_HAS_ACL_PLATFORM_H
#endif
#endif

namespace ops {
namespace npu_arch_detail {

#ifdef OPS_NN_HAS_ACL_PLATFORM_H
using AclPlatformDevInfo = aclplatformDevInfo;
constexpr AclPlatformDevInfo kAclPlatformNpuArch = ACL_PLATFORM_NPU_ARCH;
#else
using AclPlatformDevInfo = int32_t;
constexpr AclPlatformDevInfo kAclPlatformNpuArch = 15;
#endif

} // namespace npu_arch_detail
} // namespace ops

extern "C" aclError aclplatformGetDeviceInfo(ops::npu_arch_detail::AclPlatformDevInfo infoType, char* value,
                                             uint32_t maxLen) __attribute__((weak));

#undef OPS_NN_HAS_ACL_PLATFORM_H

namespace ops {

inline bool GetNpuArch(int32_t& npuArch)
{
    if (aclplatformGetDeviceInfo != nullptr) {
        char buf[64] = {0};
        if (aclplatformGetDeviceInfo(npu_arch_detail::kAclPlatformNpuArch, buf, sizeof(buf)) == ACL_SUCCESS) {
            npuArch = std::atoi(buf);
            return true;
        }
        OP_LOGW("GetNpuArch", "aclplatformGetDeviceInfo failed, fallback to PlatformInfo.");
    }

    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != 0) {
        return false;
    }

    std::string arch;
    if (!platformInfo.GetPlatformRes("version", "NpuArch", arch)) {
        return false;
    }
    npuArch = std::atoi(arch.c_str());
    return true;
}

/**
 * @brief Check if current platform is DAV_3510 arch (covers both Ascend950 and Ascend350).
 *
 * @return true if current platform is DAV_3510, false otherwise or on failure.
 */
inline bool IsDav3510Arch()
{
    constexpr uint32_t kMaxLen = 32;
    char npuArchStr[kMaxLen] = {};
    if (rtGetSocSpec("version", "NpuArch", npuArchStr, kMaxLen) != 0) {
        OP_LOGW("IsDav3510Arch", "rtGetSocSpec failed, cannot get NpuArch.");
        return false;
    }
    OP_LOGD("IsDav3510Arch", "Current NpuArch: %s", npuArchStr);
    return std::string(npuArchStr) == "3510";
}

} // namespace ops

#endif // OP_HOST_NPU_ARCH_UTIL_H_
