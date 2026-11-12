/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_UT_PLATFORM_UTILS_H_
#define OPS_NN_UT_PLATFORM_UTILS_H_

#include <map>
#include <string>

#include "platform/platform_info.h"

namespace Ops::NN::Test {

inline void SetPlatformNpuArch(const std::string& soc, const std::string& arch)
{
    fe::PlatFormInfos platformInfos;
    (void)platformInfos.Init();
    std::map<std::string, std::string> version{{"Short_SoC_version", soc}};
    if (!arch.empty()) {
        version.emplace("NpuArch", arch);
    }
    platformInfos.SetPlatformRes("version", version);
    fe::PlatformInfoManager::Instance().platform_infos_map_[soc] = platformInfos;
    fe::OptionalInfos optionalInfos;
    (void)optionalInfos.Init();
    optionalInfos.SetSocVersion(soc);
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfos);
}

inline void SetPlatformNpuArch(const std::string& soc)
{
    const std::map<std::string, std::string> archBySoc{
        {"Ascend950", "3510"},   {"Ascend350", "3510"},   {"MC62", "5102"},       {"MC62CM12A", "5102"},
        {"Ascend960DT", "9201"}, {"Ascend960PR", "9202"}, {"Ascend910B", "2201"}, {"Ascend910_93", "2201"},
        {"Ascend910", "1001"},   {"Ascend910A", "1001"},  {"Ascend310", "1001"}};
    const auto it = archBySoc.find(soc);
    SetPlatformNpuArch(soc, it == archBySoc.end() ? "" : it->second);
}

} // namespace Ops::NN::Test

#endif // OPS_NN_UT_PLATFORM_UTILS_H_
