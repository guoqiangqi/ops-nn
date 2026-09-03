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
// L2Normalize 已知 rank 动态维真机验证（spec：一进一出 shape/range/dtype 传播）
//
// 5 条 dyn 用例（L1 CSV remark 的 typical/shape_range）：Data desc 含 -1 维，
// feed 实际 typical 数据 → RunGraph 成功 + 输出 shape=输入实际 shape + FP64 golden 比对。
// 每条独立进程（GEInitialize 一次性约束）。
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <cstring>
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

struct DynCase {
    std::string name;
    std::vector<int64_t> dynShape;  // 含 -1 的 desc shape
    std::vector<int64_t> realShape; // typical 实际 shape
    bool isFp16;
    std::vector<int64_t> axis;
    double eps;
};

std::vector<DynCase> BuildDynCases()
{
    return {
        {"dyn_4d_ax01", {-1, 2, 4, 16}, {32, 2, 4, 16}, true, {0, 1}, 1e-4},
        {"dyn_2d_ax01_fp16", {-1, 2}, {1, 2}, true, {0, 1}, 1e-4},
        {"dyn_2d_ax0", {-1, 300}, {100, 300}, false, {0}, 1e-4},
        {"dyn_3d_ax01", {1, 16, -1}, {1, 16, 32}, false, {0, 1}, 1e-4},
        {"dyn_4d_ax0123", {1, 24, 1, -1}, {1, 24, 1, 256}, false, {0, 1, 2, 3}, 1e-4},
    };
}

double Fp16BitsToDouble(uint16_t h)
{
    const uint32_t sign = (h >> 15) & 0x1;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t frac = h & 0x3FF;
    double val;
    if (exp == 0) {
        val = (frac / 1024.0) * 6.103515625e-05;
    } else if (exp == 0x1F) {
        val = (frac == 0) ? INFINITY : NAN;
    } else {
        val = std::ldexp(1.0 + frac / 1024.0, static_cast<int>(exp) - 15);
    }
    return sign ? -val : val;
}

// FP64 canndev 公式 golden（先 max 后 sqrt；通用多维 keepdims 归约）
std::vector<double> Golden(const std::vector<double>& x, const std::vector<int64_t>& shape,
                           const std::vector<int64_t>& axis, double eps)
{
    const int64_t rank = static_cast<int64_t>(shape.size());
    std::vector<char> isRed(static_cast<size_t>(rank), 0);
    for (int64_t a : axis)
        isRed[static_cast<size_t>(a < 0 ? a + rank : a)] = 1;
    std::vector<double> g(x.size());
    // 对每个输出位置（非归约维的组合）：遍历归约维求平方和
    // 通用实现：预计算每个 linear 的槽位（归约维索引剥离）
    std::vector<int64_t> slotOf(x.size());
    std::vector<int64_t> slotShape = shape;
    for (int64_t d = 0; d < rank; ++d) {
        if (isRed[static_cast<size_t>(d)])
            slotShape[static_cast<size_t>(d)] = 1;
    }
    int64_t slotCount = 1;
    for (int64_t d : slotShape)
        slotCount *= d;
    std::vector<double> sum(static_cast<size_t>(slotCount), 0.0);
    {
        std::vector<int64_t> idx(static_cast<size_t>(rank), 0);
        for (size_t linear = 0; linear < x.size(); ++linear) {
            int64_t slot = 0, mul = 1;
            for (int64_t d = rank - 1; d >= 0; --d) {
                if (!isRed[static_cast<size_t>(d)])
                    slot += idx[static_cast<size_t>(d)] * mul;
                mul *= slotShape[static_cast<size_t>(d)];
            }
            slotOf[linear] = slot;
            sum[static_cast<size_t>(slot)] += x[linear] * x[linear];
            for (int64_t d = rank - 1; d >= 0; --d) {
                if (++idx[static_cast<size_t>(d)] < shape[static_cast<size_t>(d)])
                    break;
                idx[static_cast<size_t>(d)] = 0;
            }
        }
    }
    for (size_t linear = 0; linear < x.size(); ++linear) {
        g[linear] = x[linear] / std::sqrt(std::max(sum[static_cast<size_t>(slotOf[linear])], eps));
    }
    return g;
}

} // namespace

int main(int argc, char* argv[])
{
    // 用法：dyn_l2_normalize [out.md] [--case N]（独立进程逐条执行，与 negative 同约定）
    const std::string outPath = (argc > 1 && std::string(argv[1]).rfind("--", 0) != 0) ? argv[1] : "dyn_result.md";
    int caseIdx = -1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--case" && i + 1 < argc)
            caseIdx = std::atoi(argv[++i]);
    }
    const auto all = BuildDynCases();
    if (caseIdx < 0) {
        for (size_t i = 0; i < all.size(); ++i)
            std::printf("%zu\t%s\n", i, all[i].name.c_str());
        return 0;
    }
    if (caseIdx >= static_cast<int>(all.size()))
        return 2;
    const DynCase& c = all[static_cast<size_t>(caseIdx)];
    std::ofstream out(outPath, std::ios::app);

    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::printf("[FATAL] GEInitialize\n");
        return 1;
    }
    int ok = 0;
    {
        std::map<ge::AscendString, ge::AscendString> so;
        ge::Session session(so);
        // 动态维 desc（-1）+ 输出 desc 同样 -1（由算子 InferShape 推导）
        ge::TensorDesc inDesc(ge::Shape(c.dynShape), ge::FORMAT_ND, c.isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT);
        inDesc.SetPlacement(ge::kPlacementHost);
        inDesc.SetRealDimCnt(static_cast<int32_t>(c.dynShape.size()));
        // -1 维配 shape range（GE 动态 shape 编译机制：按范围生成方案，运行时按实际 shape 选择）
        std::vector<std::pair<int64_t, int64_t>> range;
        for (size_t i = 0; i < c.dynShape.size(); ++i) {
            range.emplace_back(c.dynShape[i] < 0 ? std::make_pair<int64_t, int64_t>(1, 4096) :
                                                   std::make_pair(c.dynShape[i], c.dynShape[i]));
        }
        inDesc.SetShapeRange(range);
        auto dataOp = op::Data("x");
        dataOp.set_attr_index(0);
        dataOp.update_input_desc_x(inDesc);
        auto l2n = op::L2Normalize("l2n");
        l2n.set_input_x(dataOp);
        l2n.set_attr_axis(c.axis);
        l2n.set_attr_eps(static_cast<float>(c.eps));
        ge::TensorDesc outDesc(ge::Shape(c.dynShape), ge::FORMAT_ND, c.isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT);
        l2n.update_output_desc_y(outDesc);
        ge::Graph graph(c.name.c_str());
        std::vector<ge::Operator> in{dataOp}, outOp{l2n};
        graph.SetInputs(in).SetOutputs(outOp);
        std::map<ge::AscendString, ge::AscendString> go;
        if (session.AddGraph(1, graph, go) != ge::SUCCESS) {
            std::printf("  [FAIL] %s AddGraph\n", c.name.c_str());
        } else {
            int64_t n = 1;
            for (int64_t d : c.realShape)
                n *= d;
            // 输入数据：确定性 pattern
            std::vector<double> xin(static_cast<size_t>(n));
            std::vector<uint8_t> bytes(static_cast<size_t>(n) * (c.isFp16 ? 2 : 4));
            for (int64_t i = 0; i < n; ++i) {
                const double v = (static_cast<double>(i % 11) - 5.0) / 4.0;
                xin[static_cast<size_t>(i)] = v;
                if (c.isFp16) {
                    const float f = static_cast<float>(v);
                    uint32_t ix;
                    std::memcpy(&ix, &f, 4);
                    const int32_t e = static_cast<int32_t>((ix >> 23) & 0xFF) - 127 + 15;
                    const uint32_t m = (ix & 0x7FFFFF) >> 13;
                    uint16_t bits = 0;
                    if (e <= 0)
                        bits = 0;
                    else if (e >= 31)
                        bits = 0x7C00;
                    else
                        bits = static_cast<uint16_t>(((ix >> 31) << 15) | (e << 10) | m);
                    std::memcpy(bytes.data() + i * 2, &bits, 2);
                } else {
                    const float f = static_cast<float>(v);
                    std::memcpy(bytes.data() + i * 4, &f, 4);
                }
            }
            ge::TensorDesc fd(ge::Shape(c.realShape), ge::FORMAT_ND, c.isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT);
            fd.SetRealDimCnt(static_cast<int32_t>(c.realShape.size()));
            std::vector<ge::Tensor> feed{ge::Tensor(fd, bytes.data(), bytes.size())};
            std::vector<ge::Tensor> result;
            if (session.RunGraph(1, feed, result) != ge::SUCCESS) {
                std::printf("  [FAIL] %s RunGraph\n", c.name.c_str());
            } else {
                const auto os = result[0].GetTensorDesc().GetShape().GetDims();
                bool shapeOk = os.size() == c.realShape.size();
                if (shapeOk) {
                    for (size_t i = 0; i < os.size(); ++i)
                        shapeOk = shapeOk && os[i] == c.realShape[i];
                }
                // golden 比对
                std::vector<double> act(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    if (c.isFp16) {
                        uint16_t h;
                        std::memcpy(&h, result[0].GetData() + i * 2, 2);
                        act[static_cast<size_t>(i)] = Fp16BitsToDouble(h);
                    } else {
                        float f;
                        std::memcpy(&f, result[0].GetData() + i * 4, 4);
                        act[static_cast<size_t>(i)] = f;
                    }
                }
                const auto g = Golden(xin, c.realShape, c.axis, c.eps);
                int64_t matched = 0;
                double maxAbs = 0.0;
                const double rtol = c.isFp16 ? 0.001953125 : 0.0009765625;
                const double atol = rtol;
                for (int64_t i = 0; i < n; ++i) {
                    const double e = std::fabs(act[static_cast<size_t>(i)] - g[static_cast<size_t>(i)]);
                    if (e <= atol + rtol * std::fabs(g[static_cast<size_t>(i)]))
                        ++matched;
                    if (e > maxAbs)
                        maxAbs = e;
                }
                const double ratio = static_cast<double>(matched) / static_cast<double>(n);
                const bool pass = shapeOk && ratio >= 0.99;
                ok = pass ? 1 : 0;
                std::printf(
                    "  [%s] %-18s out.shape=[%s]%s ratio=%.6f maxAbs=%.3e\n", pass ? "PASS" : "FAIL", c.name.c_str(),
                    [&] {
                        std::string s;
                        for (size_t i = 0; i < os.size(); ++i)
                            s += std::to_string(os[i]) + (i + 1 < os.size() ? "," : "");
                        return s;
                    }()
                        .c_str(),
                    shapeOk ? "" : "(SHAPE MISMATCH)", ratio, maxAbs);
                out << "| " << c.name << " | desc=[" <<
                    [&] {
                        std::string s;
                        for (size_t i = 0; i < c.dynShape.size(); ++i)
                            s += std::to_string(c.dynShape[i]) + ",";
                        return s;
                    }()
                    << "] real=[" <<
                    [&] {
                        std::string s;
                        for (size_t i = 0; i < c.realShape.size(); ++i)
                            s += std::to_string(c.realShape[i]) + ",";
                        return s;
                    }()
                    << "] | " << (shapeOk ? "传播正确" : "**shape 不符**") << " | ratio=" << ratio
                    << " maxAbs=" << maxAbs << " | " << (pass ? "PASS" : "FAIL") << " |\n";
            }
            session.RemoveGraph(1);
        }
    }
    (void)ge::GEFinalize();
    std::printf("== 单用例 %s: %s ==\n", c.name.c_str(), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
