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
 * \file fusion_pass_util.h
 * \brief
 */

#ifndef FUSION_PASS_UTIL_H_
#define FUSION_PASS_UTIL_H_

#include "common/inc/error_util.h"
#include "runtime/rt_external_base.h"
#include "platform/soc_spec.h"

namespace Ops {
namespace Base {
namespace FusinonUtil {

constexpr size_t NPU_ARCH_VAL_MAX_LEN = 32;
const static std::set<NpuArch> SUPPORT_NPU_ARCHS = {NpuArch::DAV_3510, NpuArch::DAV_5102};

/**
 * 获取当前芯片架构信息
 */
NpuArch GetCurNpuArch()
{
    char npuArchValStr[NPU_ARCH_VAL_MAX_LEN] = {0};
    if (rtGetSocSpec("version", "NpuArch", npuArchValStr, NPU_ARCH_VAL_MAX_LEN) != RT_ERROR_NONE) {
        OPS_LOG_W("GetNpuArch", "call rtGetSocSpec failed.");
        return NpuArch::DAV_RESV;
    }
    uint32_t npuArchVal = 0;
    try {
        npuArchVal = static_cast<uint32_t>(std::strtoul(npuArchValStr, nullptr, 10));
    } catch (const std::exception& e) {
        OPS_LOG_W("GetNpuArch", "strtoul %s to uint32_t value failed, reason: %s", npuArchValStr, e.what());
        return NpuArch::DAV_RESV;
    }
    OPS_LOG_D("GetNpuArch", "npu arch get from rtGetSocSpec: %s, change to uint32_t: %u", npuArchValStr, npuArchVal);
    return static_cast<NpuArch>(npuArchVal);
}

/**
 * 检查当前芯片架构是否为RegBase
 */
inline static bool IsRegbase()
{
    NpuArch npuArch = GetCurNpuArch();
    return SUPPORT_NPU_ARCHS.find(npuArch) != SUPPORT_NPU_ARCHS.end();
}

inline static bool IsRegbase(NpuArch npuArch)
{
    return SUPPORT_NPU_ARCHS.find(npuArch) != SUPPORT_NPU_ARCHS.end();
}

} // namespace FusinonUtil
} // namespace Base
} // namespace Ops


#endif  // FUSION_PASS_UTIL_H_