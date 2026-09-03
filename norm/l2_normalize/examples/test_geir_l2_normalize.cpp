/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_l2_normalize.cpp
 * \brief GE graph construction sample for L2Normalize (Ascend950PR/DT, arch35, ND format).
 *
 * L2Normalize has no aclnn interface; GE IR graph construction followed by a
 * registry invoke (ge::Session::RunGraph) is the only invocation path:
 *
 *     op::Data(x) -> op::L2Normalize(axis, eps) -> y
 *
 * The sample feeds deterministic input data, runs the graph on the device and
 * verifies the output against a CPU FP64 golden of the canndev formula
 *
 *     y = x / sqrt(max(sum_axis(x^2, keepdims), eps))   (max first, then sqrt)
 *
 * where an empty axis list means no reduction (s = x^2 elementwise).
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "../op_graph/l2_normalize_proto.h"

using namespace ge;
using std::string;
using std::vector;

static const int32_t kFailed = -1;
static const int32_t kSuccess = 0;

// ============================================================================
// fp16 <-> double conversion (IEEE 754 binary16, round-to-nearest-even)
// ============================================================================

static uint16_t DoubleToFp16Bits(double d)
{
    uint64_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000ULL);
    const int32_t expF = static_cast<int32_t>((bits >> 52) & 0x7FFULL);
    const uint64_t frac = bits & 0xFFFFFFFFFFFFFULL;

    if (expF == 0x7FF) { // Inf / NaN
        return frac ? static_cast<uint16_t>(sign | 0x7E00U) : static_cast<uint16_t>(sign | 0x7C00U);
    }
    const int32_t e2 = expF - 1023;
    int32_t eH = e2 + 15;
    if (eH >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00U); // overflow -> Inf
    }
    if (eH <= 0) { // subnormal
        if (e2 < -25) {
            return sign;
        }
        const uint64_t mant = (1ULL << 52) | frac;
        const int32_t shift = 28 - e2;
        uint32_t m;
        if (shift <= 52) {
            const uint64_t half = 1ULL << (shift - 1);
            const uint64_t rem = mant & ((half << 1) - 1);
            m = static_cast<uint32_t>(mant >> shift);
            if (rem > half || (rem == half && (m & 1U))) {
                ++m;
            }
        } else {
            m = (mant > (1ULL << 52)) ? 1U : 0U;
        }
        if (m == 0x400U) {
            return static_cast<uint16_t>(sign | 0x0400U);
        }
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t m10 = static_cast<uint32_t>(frac >> 42);
    const uint64_t half = 1ULL << 41;
    const uint64_t rem = frac & ((half << 1) - 1);
    if (rem > half || (rem == half && (m10 & 1U))) {
        ++m10;
    }
    if (m10 == 0x400U) {
        m10 = 0;
        ++eH;
        if (eH >= 0x1F) {
            return static_cast<uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(eH) << 10) | m10);
}

static double Fp16BitsToDouble(uint16_t h)
{
    const uint64_t sign = (h & 0x8000U) ? 0x8000000000000000ULL : 0ULL;
    const uint32_t e = (h >> 10) & 0x1FU;
    const uint32_t f = h & 0x3FFU;
    uint64_t bits;
    if (e == 0) {
        if (f == 0) {
            bits = sign;
        } else {
            uint32_t m = f;
            int32_t shift = 0;
            while ((m & 0x400U) == 0) {
                m <<= 1;
                ++shift;
            }
            const int32_t expD = -14 - shift + 1023;
            bits = sign | (static_cast<uint64_t>(expD) << 52) | (static_cast<uint64_t>(m & 0x3FFU) << 42);
        }
    } else if (e == 0x1F) {
        bits = sign | 0x7FF0000000000000ULL | (f ? (1ULL << 51) : 0ULL);
    } else {
        bits = sign | (static_cast<uint64_t>(e - 15 + 1023) << 52) | (static_cast<uint64_t>(f) << 42);
    }
    double d;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

// ============================================================================
// CPU FP64 golden: y = x / sqrt(max(sum_axis(x^2, keepdims), eps))
// ============================================================================

static vector<double> GoldenL2Normalize(const vector<double>& x, const vector<int64_t>& shape,
                                        const vector<int64_t>& axis, double eps)
{
    const size_t rank = shape.size();
    size_t n = 1;
    for (int64_t d : shape) {
        n *= static_cast<size_t>(d);
    }
    // normalize axes (negative -> non-negative); empty axis = no reduction
    bool reduced[8] = {false};
    for (int64_t a : axis) {
        reduced[(a < 0) ? static_cast<size_t>(a + static_cast<int64_t>(rank)) : static_cast<size_t>(a)] = true;
    }
    // flat index -> keepdims-reduced flat index (reduced dims collapse to 0)
    auto ReducedIdx = [&](size_t i) {
        size_t rem = i;
        size_t rIdx = 0;
        size_t mul = 1;
        for (size_t d = rank; d-- > 0;) {
            const size_t coord = rem % static_cast<size_t>(shape[d]);
            rem /= static_cast<size_t>(shape[d]);
            if (!reduced[d]) {
                rIdx += coord * mul;
                mul *= static_cast<size_t>(shape[d]);
            }
        }
        return rIdx;
    };
    // per-element denominator source: keepdims-reduced square sum (or x^2 itself)
    vector<double> s(n, 0.0);
    if (axis.empty()) {
        for (size_t i = 0; i < n; ++i) {
            s[i] = x[i] * x[i];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            s[ReducedIdx(i)] += x[i] * x[i];
        }
    }
    vector<double> y(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        y[i] = x[i] / std::sqrt(std::max(s[ReducedIdx(i)], eps));
    }
    return y;
}

// ============================================================================
// Sample cases: fp32 / fp16 single-axis reduction + fp32 empty-axis (no reduction)
// ============================================================================

struct SampleCase {
    string name;
    ge::DataType dtype;
    vector<int64_t> shape;
    vector<int64_t> axis;
    float eps;
};

static const vector<SampleCase>& GetSampleCases()
{
    static const vector<SampleCase> kCases = {
        {"l2_normalize_sample_fp32_4x16_axis_1", ge::DT_FLOAT, {4, 16}, {1}, 1e-4f},
        {"l2_normalize_sample_fp16_4x16_axis_1", ge::DT_FLOAT16, {4, 16}, {1}, 1e-4f},
        {"l2_normalize_sample_fp32_4x16_axis_empty", ge::DT_FLOAT, {4, 16}, {}, 1e-4f},
        {"l2_normalize_sample_fp32_2x3x4_axis_0_2", ge::DT_FLOAT, {2, 3, 4}, {0, 2}, 1e-4f},
    };
    return kCases;
}

// deterministic finite input in [-4.5, 4.5]
static vector<double> GenInput(size_t n)
{
    vector<double> x(n);
    for (size_t i = 0; i < n; ++i) {
        x[i] = static_cast<double>((static_cast<int>((i * 37) % 19)) - 9) * 0.5;
    }
    return x;
}

static int32_t RunCase(const SampleCase& c, ge::Session& session, uint32_t graphId)
{
    const size_t rank = c.shape.size();
    size_t n = 1;
    for (int64_t d : c.shape) {
        n *= static_cast<size_t>(d);
    }
    const size_t elemSize = (c.dtype == ge::DT_FLOAT16) ? 2 : 4;
    const vector<double> x = GenInput(n);

    // ---- GE IR graph: op::Data(x) -> op::L2Normalize(axis, eps) -> y ----
    ge::Graph graph(c.name.c_str());
    ge::TensorDesc inDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.dtype);
    inDesc.SetPlacement(ge::kPlacementHost);
    inDesc.SetRealDimCnt(static_cast<int32_t>(rank));
    auto dataOp = op::Data("x");
    dataOp.set_attr_index(0);
    dataOp.update_input_desc_x(inDesc);

    auto l2n = op::L2Normalize("l2n");
    l2n.set_input_x(dataOp);
    l2n.set_attr_axis(c.axis); // empty vector = default {} (no reduction)
    l2n.set_attr_eps(c.eps);
    ge::TensorDesc outDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.dtype);
    l2n.update_output_desc_y(outDesc);

    graph.SetInputs({dataOp}).SetOutputs({l2n});

    // ---- input tensor (host data, copied to device by GE on RunGraph) ----
    vector<uint8_t> bytes(n * elemSize);
    if (c.dtype == ge::DT_FLOAT16) {
        for (size_t i = 0; i < n; ++i) {
            const uint16_t h = DoubleToFp16Bits(x[i]);
            std::memcpy(bytes.data() + i * 2, &h, 2);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const float f = static_cast<float>(x[i]);
            std::memcpy(bytes.data() + i * 4, &f, 4);
        }
    }
    ge::TensorDesc feedDesc(ge::Shape(c.shape), ge::FORMAT_ND, c.dtype);
    feedDesc.SetRealDimCnt(static_cast<int32_t>(rank));
    ge::Tensor inTensor(feedDesc, bytes.data(), bytes.size());
    vector<ge::Tensor> feed{inTensor};

    // ---- AddGraph + RunGraph (registry invoke) ----
    std::map<ge::AscendString, ge::AscendString> graphOptions;
    if (session.AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
        printf("  [FAIL] %s: AddGraph failed\n", c.name.c_str());
        return kFailed;
    }
    vector<ge::Tensor> result;
    if (session.RunGraph(graphId, feed, result) != ge::SUCCESS) {
        printf("  [FAIL] %s: RunGraph failed (is the operator package deployed?)\n", c.name.c_str());
        session.RemoveGraph(graphId);
        return kFailed;
    }
    session.RemoveGraph(graphId);

    // ---- output structure check: y.shape = x.shape, y.dtype = x.dtype ----
    if (result.size() != 1 || result[0].GetTensorDesc().GetShape().GetShapeSize() != static_cast<int64_t>(n) ||
        result[0].GetTensorDesc().GetDataType() != c.dtype || result[0].GetData() == nullptr) {
        printf("  [FAIL] %s: unexpected output tensor\n", c.name.c_str());
        return kFailed;
    }

    // ---- decode output to double ----
    const uint8_t* outBytes = result[0].GetData();
    vector<double> actual(n);
    for (size_t i = 0; i < n; ++i) {
        if (c.dtype == ge::DT_FLOAT16) {
            uint16_t h;
            std::memcpy(&h, outBytes + i * 2, 2);
            actual[i] = Fp16BitsToDouble(h);
        } else {
            float f;
            std::memcpy(&f, outBytes + i * 4, 4);
            actual[i] = static_cast<double>(f);
        }
    }

    // ---- compare with FP64 golden (mixed tolerance, all elements must match) ----
    const vector<double> golden = GoldenL2Normalize(x, c.shape, c.axis, static_cast<double>(c.eps));
    const double rtol = (c.dtype == ge::DT_FLOAT16) ? 0.001953125 : 0.0009765625;       // 2^-9 / 2^-10
    const double atol = (c.dtype == ge::DT_FLOAT16) ? 0.001953125 : 0.0000152587890625; // 2^-9 / 2^-16
    double maxAbsErr = 0.0;
    bool pass = true;
    for (size_t i = 0; i < n; ++i) {
        const double absErr = std::fabs(actual[i] - golden[i]);
        if (absErr > maxAbsErr) {
            maxAbsErr = absErr;
        }
        if (absErr > atol + rtol * std::fabs(golden[i])) {
            pass = false;
            printf("  [FAIL] %s: mismatch[%zu] actual=%.7g golden=%.7g absErr=%.3e\n", c.name.c_str(), i, actual[i],
                   golden[i], absErr);
        }
    }
    printf("  [%s] %-44s n=%-4zu maxAbsErr=%.3e\n", pass ? "PASS" : "FAIL", c.name.c_str(), n, maxAbsErr);
    return pass ? kSuccess : kFailed;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    printf("============================================================================\n");
    printf("L2Normalize GE IR sample (registry invoke, no aclnn interface)\n");
    printf("formula: y = x / sqrt(max(sum_axis(x^2, keepdims), eps)); empty axis = no reduction\n");
    printf("============================================================================\n");

    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        printf("[FATAL] GEInitialize failed\n");
        return kFailed;
    }
    int32_t passCnt = 0;
    int32_t failCnt = 0;
    {
        std::map<ge::AscendString, ge::AscendString> buildOptions;
        ge::Session session(buildOptions);
        uint32_t graphId = 0;
        for (const auto& c : GetSampleCases()) {
            if (RunCase(c, session, graphId++) == kSuccess) {
                ++passCnt;
            } else {
                ++failCnt;
            }
        }
    } // session destructor
    if (ge::GEFinalize() != ge::SUCCESS) {
        printf("[WARN] GEFinalize failed\n");
    }
    printf("============================================================================\n");
    printf("summary: %d passed / %d failed\n", passCnt, failCnt);
    printf("============================================================================\n");
    return failCnt == 0 ? kSuccess : kFailed;
}
