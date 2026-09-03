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
// L2Normalize 设备行为探测战役（spec pending_device_probes，9 条探测用例）
//
// 治理红线（spec math_semantics.applicability.outside_locked_golden_domain）：
//   - 本程序不生成 golden 断言（automatic_golden_generation: forbidden）
//   - 仅记录 Ascend950 设备实际行为：调用成败 + 输出分类统计
//   - 结论写回 REQUIREMENTS 并复审 spec 后才可增加结果断言
//
// 运行：真机 GE IR 构图 + registry invoke（与 tests/st Real 模式同链路）
// ============================================================================

#include <cmath>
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
#include "l2_normalize_proto.h" // 算子自带 REG_OP（与内置基线逐 token 一致，含共存 guard）
#include "tensor.h"

using namespace ge;

namespace {

struct ProbeCase {
    std::string name;
    std::vector<int64_t> shape;
    bool isFp16;
    std::vector<int64_t> axis;
    double eps;            // eps 值（含 NaN/Inf）
    std::string inputKind; // all_nan | mixed_nan | all_pos_inf | all_neg_inf | normal | all_zero
    std::string stimulus;
};

struct OutputStats {
    int64_t nanCount = 0;
    int64_t posInfCount = 0;
    int64_t negInfCount = 0;
    int64_t finiteCount = 0;
    int64_t zeroCount = 0;
    double finiteMin = 0.0;
    double finiteMax = 0.0;
};

double Fp16BitsToDouble(uint16_t h)
{
    // fp16 bit → double（探测分类用，精度足够）
    const uint32_t sign = (h >> 15) & 0x1;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t frac = h & 0x3FF;
    double val;
    if (exp == 0) {
        val = (frac / 1024.0) * 6.103515625e-05; // subnormal
    } else if (exp == 0x1F) {
        val = (frac == 0) ? INFINITY : NAN;
    } else {
        val = std::ldexp(1.0 + frac / 1024.0, static_cast<int>(exp) - 15);
    }
    return sign ? -val : val;
}

void FillInput(const ProbeCase& c, std::vector<float>& f32, std::vector<uint16_t>& f16)
{
    const size_t n = [&] {
        size_t v = 1;
        for (int64_t d : c.shape)
            v *= static_cast<size_t>(d);
        return v;
    }();
    f32.assign(n, 0.0f);
    f16.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        float v = 0.0f;
        if (c.inputKind == "all_nan") {
            v = NAN;
        } else if (c.inputKind == "mixed_nan") {
            v = (i % 4 == 2) ? NAN : (static_cast<float>(i % 7) - 3.0f);
        } else if (c.inputKind == "all_pos_inf") {
            v = INFINITY;
        } else if (c.inputKind == "all_neg_inf") {
            v = -INFINITY;
        } else if (c.inputKind == "normal") {
            v = static_cast<float>(i % 11) - 5.0f;
        } else if (c.inputKind == "all_zero") {
            v = 0.0f;
        }
        f32[i] = v;
        // fp16 bit 打包（探测值域内数值均在 fp16 精确可表示范围或为 NaN/Inf）
        if (std::isnan(v)) {
            f16[i] = 0x7E00;
        } else if (std::isinf(v)) {
            f16[i] = v > 0 ? 0x7C00 : 0xFC00;
        } else {
            // 简单换算（值域整数/零，均精确）
            const float x = v;
            uint16_t bits = 0;
            if (x == 0.0f) {
                bits = (std::signbit(x)) ? 0x8000 : 0x0000;
            } else {
                uint32_t ix;
                std::memcpy(&ix, &x, 4);
                const int32_t e = static_cast<int32_t>((ix >> 23) & 0xFF) - 127 + 15;
                const uint32_t m = (ix & 0x7FFFFF) >> 13;
                if (e <= 0) {
                    bits = 0;
                } else if (e >= 31) {
                    bits = 0x7C00;
                } else {
                    bits = static_cast<uint16_t>(((ix >> 31) << 15) | (e << 10) | m);
                }
            }
            f16[i] = bits;
        }
    }
}

OutputStats ClassifyOutput(const uint8_t* bytes, int64_t numel, bool isFp16)
{
    OutputStats s;
    bool firstFinite = true;
    for (int64_t i = 0; i < numel; ++i) {
        double v;
        if (isFp16) {
            uint16_t h;
            std::memcpy(&h, bytes + i * 2, 2);
            v = Fp16BitsToDouble(h);
        } else {
            float f;
            std::memcpy(&f, bytes + i * 4, 4);
            v = static_cast<double>(f);
        }
        if (std::isnan(v)) {
            ++s.nanCount;
        } else if (std::isinf(v)) {
            if (v > 0)
                ++s.posInfCount;
            else
                ++s.negInfCount;
        } else {
            ++s.finiteCount;
            if (v == 0.0)
                ++s.zeroCount;
            if (firstFinite) {
                s.finiteMin = s.finiteMax = v;
                firstFinite = false;
            } else {
                if (v < s.finiteMin)
                    s.finiteMin = v;
                if (v > s.finiteMax)
                    s.finiteMax = v;
            }
        }
    }
    return s;
}

std::vector<ProbeCase> BuildProbeCases()
{
    return {
        {"probe_empty_tensor_0x4", {0, 4}, true, {1}, 1e-4, "normal", "x.shape=[0,4], axis=[1]（空 Tensor）"},
        {"probe_input_nan_4x64", {4, 64}, false, {1}, 1e-4, "all_nan", "x 全 NaN, eps=1e-4"},
        {"probe_input_nan_mixed_4x64", {4, 64}, false, {1}, 1e-4, "mixed_nan", "x 混合 NaN(1/4)+有限值"},
        {"probe_input_pos_inf_4x64", {4, 64}, false, {1}, 1e-4, "all_pos_inf", "x 全 +Inf"},
        {"probe_input_neg_inf_4x64", {4, 64}, false, {1}, 1e-4, "all_neg_inf", "x 全 -Inf"},
        {"probe_eps_nan_4x64", {4, 64}, false, {1}, NAN, "normal", "eps=NaN, x 有限"},
        {"probe_eps_pos_inf_4x64", {4, 64}, false, {1}, INFINITY, "normal", "eps=+Inf, x 有限"},
        {"probe_eps_neg_inf_4x64", {4, 64}, false, {1}, -INFINITY, "normal", "eps=-Inf, x 有限"},
        {"probe_zero_denominator_4x64", {4, 64}, false, {1}, 0.0, "all_zero", "x 全零, eps=0（零分母）"},
    };
}

} // namespace

int main(int argc, char* argv[])
{
    const std::string outPath = (argc > 1) ? argv[1] : "probe_result.md";
    std::ofstream out(outPath);
    FILE* const tee = stdout;

    fprintf(tee, "== L2Normalize 设备行为探测（spec pending_device_probes，无 golden 断言）==\n");
    out << "# L2Normalize 设备行为探测结果（pending_device_probe 战役）\n\n";
    out << "> 治理：仅记录设备行为，不生成 golden 断言（spec automatic_golden_generation: forbidden）。\n";
    out << "> 运行：真机 GE IR + registry invoke（Ascend950PR，CANN 9.2.0，" << __DATE__ << "）。\n\n";

    auto cases = BuildProbeCases();
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        fprintf(tee, "[FATAL] GEInitialize 失败\n");
        return 1;
    }
    std::map<ge::AscendString, ge::AscendString> sessionOptions;
    ge::Session session(sessionOptions);
    uint32_t graphId = 100;
    bool anySuccess = false;

    out << "| 探测项 | stimulus | 调用结果 | 输出分类（nan/+inf/-inf/finite/zero） | finite 范围 | 结论 |\n";
    out << "|---|---|---|---|---|---|\n";

    for (const auto& c : cases) {
        ++graphId;
        const int64_t numel = [&] {
            int64_t v = 1;
            for (int64_t d : c.shape)
                v *= d;
            return v;
        }();

        std::vector<float> f32;
        std::vector<uint16_t> f16;
        FillInput(c, f32, f16);

        ge::Graph graph(c.name.c_str());
        ge::TensorDesc inDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT);
        inDesc.SetPlacement(ge::kPlacementHost);
        inDesc.SetRealDimCnt(static_cast<int32_t>(c.shape.size()));
        auto dataOp = op::Data("x");
        dataOp.set_attr_index(0);
        dataOp.update_input_desc_x(inDesc);

        auto l2n = op::L2Normalize("l2n");
        l2n.set_input_x(dataOp);
        l2n.set_attr_axis(c.axis);
        l2n.set_attr_eps(static_cast<float>(c.eps));
        ge::TensorDesc outDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT);
        l2n.update_output_desc_y(outDesc);
        std::vector<ge::Operator> inputs{dataOp};
        std::vector<ge::Operator> outputs{l2n};
        graph.SetInputs(inputs).SetOutputs(outputs);

        std::map<ge::AscendString, ge::AscendString> graphOptions;
        if (session.AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
            fprintf(tee, "  [probe] %-34s AddGraph 失败\n", c.name.c_str());
            out << "| " << c.name << " | " << c.stimulus << " | AddGraph 失败 | - | - | 待分析 |\n";
            continue;
        }
        std::vector<ge::Tensor> feed;
        {
            ge::TensorDesc feedDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT);
            feedDesc.SetRealDimCnt(static_cast<int32_t>(c.shape.size()));
            const size_t bytes = static_cast<size_t>(numel) * (c.isFp16 ? 2 : 4);
            const uint8_t* src = c.isFp16 ? reinterpret_cast<const uint8_t*>(f16.data()) :
                                            reinterpret_cast<const uint8_t*>(f32.data());
            feed.emplace_back(feedDesc, const_cast<uint8_t*>(src), bytes);
        }
        std::vector<ge::Tensor> result;
        const bool runOk = session.RunGraph(graphId, feed, result) == ge::SUCCESS;
        session.RemoveGraph(graphId);

        if (!runOk) {
            fprintf(tee, "  [probe] %-34s RunGraph 返回失败（调用被拒绝）\n", c.name.c_str());
            out << "| " << c.name << " | " << c.stimulus
                << " | **调用失败（拒绝执行）** | - | - | 设备拒绝该输入组合 |\n";
            continue;
        }
        anySuccess = true;
        if (result.empty() || result[0].GetData() == nullptr) {
            out << "| " << c.name << " | " << c.stimulus << " | 成功但无输出数据 | - | - | 输出为空 |\n";
            continue;
        }
        const OutputStats st = ClassifyOutput(result[0].GetData(), numel, c.isFp16);
        char cls[128];
        snprintf(cls, sizeof(cls), "%lld/%lld/%lld/%lld/%lld", static_cast<long long>(st.nanCount),
                 static_cast<long long>(st.posInfCount), static_cast<long long>(st.negInfCount),
                 static_cast<long long>(st.finiteCount), static_cast<long long>(st.zeroCount));
        char rng[64];
        if (st.finiteCount > 0) {
            snprintf(rng, sizeof(rng), "[%.6g, %.6g]", st.finiteMin, st.finiteMax);
        } else {
            snprintf(rng, sizeof(rng), "-");
        }
        fprintf(tee, "  [probe] %-34s 调用成功  分类(nan/+inf/-inf/finite/zero)=%s\n", c.name.c_str(), cls);
        out << "| " << c.name << " | " << c.stimulus << " | 成功 | " << cls << " | " << rng
            << " | 已记录（供 REQUIREMENTS 回写） |\n";
    }

    out << "\n> 完成门禁（spec completion_gate）：上述实测结论写回 REQUIREMENTS 并复审 spec "
           "后，方可增加设备结果断言。\n";
    fprintf(tee, "== 探测完成（%zu 条，详见 %s）==\n", cases.size(), outPath.c_str());
    (void)ge::GEFinalize();
    return 0;
}
