/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RMS_NORM_TEST_PLUGIN_H_
#define RMS_NORM_TEST_PLUGIN_H_
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

// 测试专用：每个进程在 GEInitialize 前选定加载状态，此后不卸载注册器。
// 生产 pass 没有测试开关。保存 /proc/self/maps 供审计器核验基线没有链接/加载本插件。
inline void RmsNormLoadTestPlugin(bool enabled, const std::filesystem::path& evidence)
{
    const auto library = std::filesystem::canonical("/proc/self/exe").parent_path() / "librms_norm_fusion.so";
    if (dlopen(library.c_str(), RTLD_NOLOAD | RTLD_NOW) != nullptr) {
        throw std::runtime_error("RMSNorm plugin was already loaded before mode selection");
    }
    if (enabled && dlopen(library.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
        throw std::runtime_error(std::string("Cannot load RMSNorm plugin: ") + dlerror());
    }
    std::ifstream maps("/proc/self/maps");
    std::ofstream snapshot(evidence / "plugin.maps");
    snapshot << maps.rdbuf();
    if (!maps || !snapshot) {
        throw std::runtime_error("Cannot record actual plugin mappings");
    }
    std::ofstream mode(evidence / "plugin.json");
    mode << "{\"enabled\":" << (enabled ? "true" : "false") << "}\n";
    if (!mode)
        throw std::runtime_error("Cannot record plugin mode");
}
#endif
