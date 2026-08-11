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
#include <utility>
#include <vector>

#include "adapter/op_adapter.h"
#include "support/geir_common.h"
#include "support/geir_manifest.h"
#include "support/v1_dtype_callback.h"

namespace {

bool RunStatic(ge::Session *session, const geir_test::ManifestCase &record,
               uint32_t graph_id)
{
    using namespace geir_test;
    const adapter::Case test_case = adapter::FromManifest(record);
    ge::Graph graph(("g_" + SafeNodeName(record.id)).c_str());
    adapter::GraphBinding binding =
        adapter::BuildGraph(graph, test_case, false, ge::DT_UNDEFINED);
    std::printf(
        "GRAPH-ADD mode=static case=%s node=%s gid=%u inputs={%s}\n",
        record.id.c_str(), binding.node_name.c_str(), graph_id,
        adapter::FeedText(test_case).c_str());
    const std::map<ge::AscendString, ge::AscendString> options;
    const ge::Status add_status =
        session->AddGraph(graph_id, graph, options);
    if (add_status != ge::SUCCESS) {
        LogRunFailure(
            "static", record.id, binding.node_name, graph_id,
            adapter::FeedText(test_case), adapter::MakeExpected(test_case),
            "AddGraph", static_cast<long>(add_status));
        return false;
    }
    if (!LogShapeInit(record.id, adapter::kOutputY, binding.node,
                      ge::DT_UNDEFINED)) {
        session->RemoveGraph(graph_id);
        return false;
    }
    const std::vector<ge::Tensor> feeds = adapter::MakeFeeds(test_case);
    const RunOutcome outcome = RunAndCheck(
        session, graph_id, "static", record.id, binding.node_name,
        adapter::FeedText(test_case), feeds,
        adapter::MakeExpected(test_case));
    session->RemoveGraph(graph_id);
    return outcome.pipeline_ok && outcome.value_ok;
}

bool RunReject(ge::Session *session, const geir_test::ManifestCase &record,
               uint32_t graph_id)
{
    using namespace geir_test;
    const adapter::Case test_case = adapter::FromManifest(record);
    ge::Graph graph(("g_" + SafeNodeName(record.id)).c_str());
    adapter::GraphBinding binding =
        adapter::BuildGraph(
            graph, test_case, false,
            adapter::RejectOutputDType(test_case));
    std::printf(
        "GRAPH-ADD mode=reject case=%s node=%s gid=%u inputs={%s}\n",
        record.id.c_str(), binding.node_name.c_str(), graph_id,
        adapter::FeedText(test_case).c_str());

    const std::map<ge::AscendString, ge::AscendString> options;
    const ge::Status add_status =
        session->AddGraph(graph_id, graph, options);
    const char *stage = "AddGraph";
    long status = static_cast<long>(add_status);
    if (add_status == ge::SUCCESS) {
        stage = "RunGraph";
        const std::vector<ge::Tensor> feeds =
            adapter::MakeFeeds(test_case);
        std::vector<ge::Tensor> outputs;
        const ge::Status run_status =
            session->RunGraph(graph_id, feeds, outputs);
        status = static_cast<long>(run_status);
        session->RemoveGraph(graph_id);
    }
    const bool pass = status != 0;
    std::printf(
        "GRAPH-REJECT case=%s node=%s inputs=%s actual_stage=%s "
        "status=%ld value=%s\n",
        record.id.c_str(), binding.node_name.c_str(),
        adapter::FeedText(test_case).c_str(), stage, status,
        pass ? "PASS" : "FAIL");
    return pass;
}

struct DynamicGraph {
    uint32_t graph_id = 0U;
    std::string node_name;
    ge::Operator node;
    std::string dtype_signature;
    bool has_run = false;
};

bool RunDynamic(ge::Session *session, const geir_test::ManifestCase &record,
                uint32_t &next_graph_id,
                std::map<std::string, DynamicGraph> &groups)
{
    using namespace geir_test;
    const adapter::Case test_case = adapter::FromManifest(record);
    auto group = groups.find(record.group);
    if (group == groups.end()) {
        DynamicGraph entry;
        entry.graph_id = next_graph_id++;
        entry.dtype_signature = adapter::DTypeSignature(test_case);
        ge::Graph graph(("g_" + record.group).c_str());
        adapter::GraphBinding binding =
            adapter::BuildGraph(graph, test_case, true, ge::DT_UNDEFINED);
        entry.node = binding.node;
        entry.node_name = binding.node_name;
        std::printf(
            "GRAPH-ADD mode=dynamic case=%s node=%s gid=%u "
            "inputs={%s:UNKNOWN_RANK/%s,%s:UNKNOWN_RANK/%s}\n",
            record.id.c_str(), entry.node_name.c_str(), entry.graph_id,
            adapter::kInputX, GeTypeName(ToGeType(record.input0_dtype)),
            adapter::kInputReqScale, GeTypeName(ToGeType(record.input1_dtype)));
        const std::map<ge::AscendString, ge::AscendString> options;
        const ge::Status add_status =
            session->AddGraph(entry.graph_id, graph, options);
        if (add_status != ge::SUCCESS) {
            LogRunFailure(
                "dynamic", record.id, entry.node_name, entry.graph_id,
                adapter::FeedText(test_case),
                adapter::MakeExpected(test_case), "AddGraph",
                static_cast<long>(add_status));
            return false;
        }
        group = groups.emplace(record.group, std::move(entry)).first;
    } else if (group->second.dtype_signature !=
               adapter::DTypeSignature(test_case)) {
        std::fprintf(stderr,
                     "dynamic group %s changed its dtype signature\n",
                     record.group.c_str());
        return false;
    }

    const ge::DataType initial_dtype = group->second.has_run
        ? ToGeType(test_case.expected_dtype) : ge::DT_UNDEFINED;
    if (!LogShapeInit(record.id, adapter::kOutputY,
                      group->second.node, initial_dtype)) {
        return false;
    }
    const std::vector<ge::Tensor> feeds = adapter::MakeFeeds(test_case);
    const RunOutcome outcome = RunAndCheck(
        session, group->second.graph_id, "dynamic", record.id,
        group->second.node_name, adapter::FeedText(test_case), feeds,
        adapter::MakeExpected(test_case));
    group->second.has_run = true;
    return outcome.pipeline_ok && outcome.value_ok;
}

}  // namespace

int main(int argc, char **argv)
{
    using namespace geir_test;
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s test|reject cases.tsv\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    if (mode != "test" && mode != "reject") {
        std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
        return 2;
    }

    std::vector<ManifestCase> cases;
    if (!LoadManifest(argv[2], cases)) {
        return 2;
    }
    if (!InitializeGe()) {
        std::fprintf(stderr, "GEInitialize failed\n");
        return 1;
    }
    auto session = std::make_unique<ge::Session>(
        std::map<ge::AscendString, ge::AscendString>{});

    V1DTypeCallback dtype_callback;
    bool callback_attempted = false;
    uint32_t next_graph_id = 100U;
    std::map<std::string, DynamicGraph> dynamic_groups;
    int total = 0;
    int passed = 0;
    int failed = 0;

    for (const ManifestCase &record : cases) {
        if (mode == "reject" && !HasCapability(record, "reject")) {
            continue;
        }
        ++total;
        bool pass = false;
        if (record.mode == "dtype-callback") {
            const adapter::Case test_case =
                adapter::FromManifest(record);
            if (!callback_attempted) {
                callback_attempted = true;
                dtype_callback.Load(adapter::kOpType);
            }
            const bool callback_pass = dtype_callback.Run(
                record.id, adapter::InputDTypes(test_case),
                adapter::ExpectedOutputDTypes(test_case),
                record.expect_reject);
            if (record.expect_reject) {
                const bool graph_pass =
                    RunReject(session.get(), record, next_graph_id++);
                pass = callback_pass && graph_pass;
            } else {
                pass = callback_pass;
            }
        } else if (record.expect_reject || record.mode == "reject") {
            pass = RunReject(session.get(), record, next_graph_id++);
        } else if (record.mode == "dynamic") {
            pass = RunDynamic(session.get(), record, next_graph_id,
                              dynamic_groups);
        } else {
            pass = RunStatic(session.get(), record, next_graph_id++);
        }
        std::printf("CASE %s %s\n", record.id.c_str(),
                    pass ? "PASS" : "FAIL");
        pass ? ++passed : ++failed;
    }

    for (const auto &group : dynamic_groups) {
        session->RemoveGraph(group.second.graph_id);
    }
    session.reset();
    ge::GEFinalize();
    std::printf("GEIR-SUMMARY total=%d pass=%d fail=%d skip=0\n",
                total, passed, failed);
    return failed == 0 ? 0 : 1;
}
