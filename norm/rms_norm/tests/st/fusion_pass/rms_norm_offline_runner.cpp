/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 无设备离线验证：用正式插件编译同一份共享图，用 GE dump 证明实际改写。
// OM 构建成功只能证明编译链路，不能替代 TTK 的上板数值验证。
#include "../../common/rms_norm_fusion_cases.h"
#include "rms_norm_test_plugin.h"
#include "ge/ge_ir_build.h"
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv)
{
    if (argc != 4 || (std::string(argv[2]) != "0" && std::string(argv[2]) != "1")) {
        std::cerr << "Usage: rms_norm_offline_runner case_name 0|1 model_prefix\n";
        return 2;
    }
    bool initialized = false;
    try {
        const char* soc = std::getenv("RMSNORM_TEST_SOC");
        if (soc == nullptr)
            throw std::runtime_error("RMSNORM_TEST_SOC is required");
        const auto cases = rms_norm_test::ExtendedCases();
        const auto item = std::find_if(cases.begin(), cases.end(), [&](const auto& c) { return c.name == argv[1]; });
        if (item == cases.end())
            throw std::runtime_error("unknown case");
        RmsNormLoadTestPlugin(std::string(argv[2]) == "1", std::filesystem::current_path());
        std::map<ge::AscendString, ge::AscendString> options{{"ge.socVersion", soc}};
        auto status = ge::aclgrphBuildInitialize(options);
        if (status != ge::GRAPH_SUCCESS)
            throw std::runtime_error("GE build initialization failed");
        initialized = true;
        auto graph = rms_norm_test::Build(*item);
        if (!graph)
            throw std::runtime_error("fixture build failed");
        ge::ModelBufferData model{};
        const std::map<ge::AscendString, ge::AscendString> buildOptions;
        status = ge::aclgrphBuildModel(*graph, buildOptions, model);
        if (status != ge::GRAPH_SUCCESS || model.length == 0)
            throw std::runtime_error("OM build failed: " + std::to_string(status));
        status = ge::aclgrphSaveModel(argv[3], model);
        if (status != ge::GRAPH_SUCCESS)
            throw std::runtime_error("OM save failed");
        std::cout << "OM_BYTES " << model.length << '\n';
        // Capture libraries after full compiler initialization to audit exact SDK provenance.
        std::ifstream maps("/proc/self/maps");
        std::ofstream("compiler.maps") << maps.rdbuf();
        ge::aclgrphBuildFinalize();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        if (initialized)
            ge::aclgrphBuildFinalize();
        return 1;
    }
}
