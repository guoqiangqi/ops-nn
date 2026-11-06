/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../op_graph/fusion_pass/rms_norm_fusion_pass.h"
#include "../../common/rms_norm_fusion_graph_builder.h"
#include "ge/ge_api.h"
#include "platform/platform_info.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>

size_t CountNorms(const ge::Graph& graph)
{
    size_t result = 0;
    for (const auto& node : graph.GetAllNodes())
        if (rms_norm_test::Type(node) == "RmsNorm")
            ++result;
    return result;
}

// This checks process-local architecture policy, not A6/MC62 device execution.
int main()
{
    const char* soc = std::getenv("RMSNORM_TEST_SOC");
    if (soc == nullptr)
        return 2;
    const std::map<ge::AscendString, ge::AscendString> options{{"ge.socVersion", soc}};
    if (ge::GEInitialize(options) != ge::SUCCESS)
        return 3;
    auto& manager = fe::PlatformInfoManager::Instance();
    fe::PlatFormInfos platform;
    fe::OptionalInfos optional;
    std::map<std::string, std::string> original;
    if (manager.GetPlatformInfoWithOutSocVersion(platform, optional) != ge::GRAPH_SUCCESS ||
        !platform.GetPlatformRes("version", original))
        return 4;
    const auto originalSoc = optional.GetSocVersion();
    int failed = 0;
    const std::vector<std::pair<std::string, bool>> cases{
        {"3510", true},  {"5102", true},         {"9201", true},   {"9202", true},    {"1001", false}, {"2002", false},
        {"2201", false}, {"3002", false},        {"3003", false},  {"3113", false},   {"3505", false}, {"5162", false},
        {"", false},     {"3510_suffix", false}, {"03510", false}, {"missing", false}};
    ops::RmsNormFusionPass pass;
    for (const auto& item : cases) {
        auto version = original;
        if (item.first == "missing")
            version.erase("NpuArch");
        else
            version["NpuArch"] = item.first;
        platform.SetPlatformRes("version", version);
        if (manager.UpdatePlatformInfos(originalSoc, platform) != ge::GRAPH_SUCCESS) {
            ++failed;
            break;
        }
        auto graph = rms_norm_test::Build(rms_norm_test::Case{});
        const auto count = graph->GetAllNodes().size();
        const auto status = pass.RunGraph(graph);
        const bool ok = item.second ? status == ge::SUCCESS && CountNorms(*graph) == 1 :
                                      status == ge::GRAPH_NOT_CHANGED && CountNorms(*graph) == 0 &&
                                          graph->GetAllNodes().size() == count;
        std::cout << "ARCH " << (item.first.empty() ? "empty" : item.first) << " EXPECT " << item.second << " STATUS "
                  << status << " RESULT " << ok << '\n';
        failed += !ok;
    }
    platform.SetPlatformRes("version", original);
    if (manager.UpdatePlatformInfos(originalSoc, platform) != ge::GRAPH_SUCCESS)
        ++failed;
    fe::OptionalInfos unavailable;
    if (!unavailable.Init())
        return 5;
    unavailable.SetSocVersion("RmsNormUnknownTargetForTest");
    manager.SetOptionalCompilationInfo(unavailable);
    auto unknownGraph = rms_norm_test::Build(rms_norm_test::Case{});
    const auto originalCount = unknownGraph->GetAllNodes().size();
    const auto unavailableStatus = pass.RunGraph(unknownGraph);
    const bool unchanged = unavailableStatus == ge::GRAPH_NOT_CHANGED && CountNorms(*unknownGraph) == 0 &&
                           unknownGraph->GetAllNodes().size() == originalCount;
    std::cout << "PLATFORM unavailable RESULT " << unchanged << '\n';
    failed += !unchanged;
    manager.SetOptionalCompilationInfo(optional);
    auto restoredGraph = rms_norm_test::Build(rms_norm_test::Case{});
    const bool originalEnabled = original["NpuArch"] == "3510" || original["NpuArch"] == "5102" ||
                                 original["NpuArch"] == "9201" || original["NpuArch"] == "9202";
    const auto restoredStatus = pass.RunGraph(restoredGraph);
    const bool restored = restoredStatus == (originalEnabled ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED) &&
                          CountNorms(*restoredGraph) == (originalEnabled ? 1U : 0U);
    std::cout << "PLATFORM restored RESULT " << restored << '\n';
    failed += !restored;
    if (ge::GEFinalize() != ge::SUCCESS)
        ++failed;
    return failed == 0 ? 0 : 1;
}
