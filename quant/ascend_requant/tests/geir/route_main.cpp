/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <map>
#include <memory>
#include <string>

#include "adapter/op_adapter.h"
#include "support/geir_common.h"

int main(int argc, char **argv)
{
    using namespace geir_test;
    if (argc == 2 && std::string(argv[1]) == "--op-type") {
        std::printf("%s\n", adapter::kOpType);
        return 0;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--op-type]\n", argv[0]);
        return 2;
    }

    if (!InitializeGe()) {
        std::fprintf(stderr, "GEInitialize failed\n");
        return 1;
    }
    auto session = std::make_unique<ge::Session>(
        std::map<ge::AscendString, ge::AscendString>{});
    if (session == nullptr) {
        ge::GEFinalize();
        return 1;
    }

    const adapter::Case test_case = adapter::RouteCase();

    constexpr uint32_t graph_id = 1U;
    ge::Graph graph("geir_route");
    adapter::GraphBinding binding =
        adapter::BuildGraph(
            graph, test_case, false, adapter::RouteOutputDType());
    std::printf(
        "GRAPH-ADD mode=route case=%s node=%s gid=%u inputs={%s}\n",
        test_case.id.c_str(), binding.node_name.c_str(), graph_id,
        adapter::FeedText(test_case).c_str());

    const std::map<ge::AscendString, ge::AscendString> options;
    const ge::Status add_status =
        session->AddGraph(graph_id, graph, options);
    if (add_status != ge::SUCCESS) {
        LogRunFailure(
            "route", test_case.id, binding.node_name, graph_id,
            adapter::FeedText(test_case), adapter::MakeExpected(test_case),
            "AddGraph", static_cast<long>(add_status));
        std::printf(
            "ROUTE-PROBE node=%s gid=%u stage=AddGraph status=%u "
            "pipeline=FAIL value=FAIL\n",
            binding.node_name.c_str(), graph_id, add_status);
        session.reset();
        ge::GEFinalize();
        return 1;
    }

    if (!LogShapeInit(test_case.id, adapter::kOutputY, binding.node,
                      adapter::RouteOutputDType())) {
        std::printf(
            "ROUTE-PROBE node=%s gid=%u stage=SHAPE-INIT "
            "pipeline=FAIL value=FAIL\n",
            binding.node_name.c_str(), graph_id);
        session->RemoveGraph(graph_id);
        session.reset();
        ge::GEFinalize();
        return 1;
    }

    const std::vector<ge::Tensor> feeds = adapter::MakeFeeds(test_case);
    const RunOutcome outcome = RunAndCheck(
        session.get(), graph_id, "route", test_case.id, binding.node_name,
        adapter::FeedText(test_case), feeds,
        adapter::MakeExpected(test_case));
    session->RemoveGraph(graph_id);
    std::printf(
                "ROUTE-PROBE node=%s gid=%u pipeline=%s value=%s\n",
                binding.node_name.c_str(), graph_id,
                outcome.pipeline_ok ? "PASS" : "FAIL",
                outcome.value_ok ? "PASS" : "FAIL");

    session.reset();
    ge::GEFinalize();
    return outcome.pipeline_ok ? 0 : 1;
}
