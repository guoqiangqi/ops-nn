/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// ============================================================================
// L2Normalize L2 负向用例真机验证（GE IR 调用级拒绝断言）
//
// 14 条负向用例（tests/st/testcases/l2_normalize_l2_test_cases.csv）：
//   - axis 越界（正/负/多轴含越界/边界值）×8 → attribute_value_out_of_range
//   - rank=0 / rank=9 ×4 → shape_mismatch
//   - dtype bf16/fp64/int32 ×3 → dtype_not_supported
// 验收语义：非法输入必须被调用链拒绝（AddGraph 或 RunGraph 返回失败）。
// ============================================================================

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph.h"
#include "l2_normalize_proto.h"
#include "tensor.h"

using namespace ge;

namespace {

struct NegCase {
    std::string name;
    std::vector<int64_t> shape;
    ge::DataType dtype; // 输入声明的 dtype（含非法 dtype）
    bool isLegalDtype;
    std::vector<int64_t> axis;
    double eps;
    std::string expectError;
};

std::vector<NegCase> BuildNegCases()
{
    const auto F16 = ge::DT_FLOAT16;
    const auto F32 = ge::DT_FLOAT;
    return {
        {"L2_neg_bc7_axis_oob_pos_2x3_fp16", {2, 3}, F16, true, {2}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_bc8_axis_oob_neg_2x3_fp16", {2, 3}, F16, true, {-3}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_bc9_rank0_scalar_fp16", {}, F16, true, {}, 1e-4, "shape_mismatch"},
        {"L2_neg_bc11_rank9_fp16", {1, 1, 1, 1, 1, 1, 1, 1, 1}, F16, true, {0}, 1e-4, "shape_mismatch"},
        {"L2_neg_bc7_axis_oob_pos_2x3_fp32", {2, 3}, F32, true, {2}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_bc8_axis_oob_neg_2x3_fp32", {2, 3}, F32, true, {-3}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_bc9_rank0_scalar_fp32", {}, F32, true, {}, 1e-4, "shape_mismatch"},
        {"L2_neg_bc11_rank9_fp32", {1, 1, 1, 1, 1, 1, 1, 1, 1}, F32, true, {0}, 1e-4, "shape_mismatch"},
        {"L2_neg_axis_oob_multi_2x3x4", {2, 3, 4}, F16, true, {0, 3}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_axis_eq_rank_2x3x4", {2, 3, 4}, F16, true, {3}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_axis_neg_rankm1_2x3x4", {2, 3, 4}, F16, true, {-4}, 1e-4, "attribute_value_out_of_range"},
        {"L2_neg_dtype_bf16_16x16", {16, 16}, ge::DT_BF16, false, {1}, 1e-4, "dtype_not_supported"},
        {"L2_neg_dtype_fp64_16x16", {16, 16}, ge::DT_DOUBLE, false, {1}, 1e-4, "dtype_not_supported"},
        {"L2_neg_dtype_int32_16x16", {16, 16}, ge::DT_INT32, false, {1}, 1e-4, "dtype_not_supported"},
    };
}

} // namespace

int main(int argc, char* argv[])
{
    // 用法：negative_l2_normalize [out.md] [--case <索引>]
    // 默认（无 --case）：driver 模式——顺序打印全部用例名供 shell 驱动；带 --case 时单用例独立执行
    // （GE 同 Session 多图存在状态污染，负向断言须逐条独立进程执行）
    const std::string outPath = (argc > 1 && std::string(argv[1]).rfind("--", 0) != 0) ? argv[1] : "negative_result.md";
    int caseIdx = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--case" && i + 1 < argc) {
            caseIdx = std::atoi(argv[++i]);
        }
    }
    const auto allCases = BuildNegCases();
    if (caseIdx < 0) {
        // driver 模式：输出用例清单（TSV：索引\t名称），由 run_negative.sh 逐条调起
        for (size_t i = 0; i < allCases.size(); ++i) {
            std::printf("%zu\t%s\t%s\n", i, allCases[i].name.c_str(), allCases[i].expectError.c_str());
        }
        return 0;
    }
    if (caseIdx >= static_cast<int>(allCases.size())) {
        std::fprintf(stderr, "case index out of range: %d\n", caseIdx);
        return 2;
    }
    const NegCase& c = allCases[static_cast<size_t>(caseIdx)];
    std::ofstream out(outPath, std::ios::app);
    FILE* const tee = stdout;

    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::fprintf(tee, "[FATAL] GEInitialize 失败\n");
        return 1;
    }

    int passCnt = 0, failCnt = 0;
    {
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        uint32_t graphId = 200;
        {
            // 输入描述按用例声明的（含非法）dtype 构造
            ge::TensorDesc inDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.dtype);
            inDesc.SetPlacement(ge::kPlacementHost);
            inDesc.SetRealDimCnt(static_cast<int32_t>(c.shape.size()));
            auto dataOp = op::Data("x");
            dataOp.set_attr_index(0);
            dataOp.update_input_desc_x(inDesc);

            auto l2n = op::L2Normalize("l2n");
            l2n.set_input_x(dataOp);
            l2n.set_attr_axis(c.axis);
            l2n.set_attr_eps(static_cast<float>(c.eps));
            ge::TensorDesc outDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.dtype);
            l2n.update_output_desc_y(outDesc);
            ge::Graph graph(c.name.c_str());
            std::vector<ge::Operator> inputs{dataOp};
            std::vector<ge::Operator> outputs{l2n};
            graph.SetInputs(inputs).SetOutputs(outputs);

            std::map<ge::AscendString, ge::AscendString> graphOptions;
            const std::string kind;
            std::string rejectedAt = "-";
            bool rejected = false;
            if (session.AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
                rejected = true;
                rejectedAt = "AddGraph（图/proto 校验拒绝）";
            } else {
                // 输入数据：最小 1 元素（结构非法时内容无意义；空 shape 用 1 字节占位）
                const int64_t numel = [&] {
                    int64_t v = 1;
                    for (int64_t d : c.shape)
                        v *= d;
                    return v;
                }();
                std::vector<uint8_t> bytes(static_cast<size_t>(numel) * 4 + 4, 0);
                ge::TensorDesc feedDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.dtype);
                feedDesc.SetRealDimCnt(static_cast<int32_t>(c.shape.size()));
                std::vector<ge::Tensor> feed;
                feed.emplace_back(feedDesc, bytes.data(), bytes.size());
                std::vector<ge::Tensor> result;
                if (session.RunGraph(graphId, feed, result) != ge::SUCCESS) {
                    rejected = true;
                    rejectedAt = "RunGraph（InferShape/tiling/执行拒绝）";
                }
                session.RemoveGraph(graphId);
            }

            const bool pass = rejected; // 负向语义：被拒绝 = 通过
            pass ? ++passCnt : ++failCnt;
            fprintf(tee, "  [%s] %-38s 拒绝于 %s\n", pass ? "PASS" : "FAIL", c.name.c_str(),
                    rejected ? rejectedAt.c_str() : "未被拒绝（非法输入被接受！）");
            out << "| " << c.name << " | dtype=" << static_cast<int>(c.dtype) << " shape.rank=" << c.shape.size()
                << " axis=" << (c.axis.empty() ? std::string("{}") : std::to_string(c.axis[0]))
                << (c.axis.size() > 1 ? ",.." : "") << " | " << c.expectError << " | "
                << (rejected ? rejectedAt : "**未拒绝**") << " | " << (pass ? "PASS" : "FAIL") << " |\n";
        }
    }
    (void)ge::GEFinalize();

    fprintf(tee, "== 单用例 %s: %s ==\n", c.name.c_str(), failCnt == 0 ? "PASS" : "FAIL");
    return failCnt == 0 ? 0 : 1;
}
