/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * GE IR 冒烟用例。迭代一：S0~S9（OPTIONAL_MODE=0 / FLOAT32 + 负例）；
 * 迭代二 A1-Main 新增 S10~S15（四模板整合验收）：
 *   0: OneDim   x=[2,3,1,1]  NCHW  R=1（退化为与统计输入同 shape 的一维任务）
 *   1: NDDMA    x=[2,3,4,5]  NCHW  R=20（统计输入沿空间轴广播）
 *   2: NDDMA 5D x=[2,3,2,4,5] NCDHW R=40
 *   3: dynamic  x=[2,2,2,1024] NHWC C*4=4096B（NLast 大 C 阈值命中 DYNAMIC_UB_BRC）
 *   4: scalar   x=[1,1,1,1]  NCHW（OneDim + scalarFlag 最小合法 shape）
 *   5: 负例 gamma-only（期望 Host 返回 null_input，RunGraph 失败）
 *   6: 负例 rank3 x=[2,3,4]（期望 shape_mismatch，RunGraph 失败）
 *   7: 负例 beta-only（期望 null_input）
 *   8: 负例 mean-only（期望 null_input）
 *   9: 负例 variance-only（期望 null_input）
 *  10: mode1 NDDMA NCHW FP32 x=[2,3,20,50] R=1000 gamma/beta B=1 —— 两遍仿射生命周期
 *      哨兵：E=8896 单 tile 3000 元素=47 个 VF chunk，partial 逐 chunk 覆盖 aux1 已消费
 *      区间、aux2 在整 tile 第一遍后才由 gamma 切换为 beta，任一违例即三输出失配；
 *      gamma/beta 逐通道取值互异放大可观测性
 *  11: mode2 dynamic NHWC FP32 x=[2,2,2,1024] —— mean/variance momentum 更新 +
 *      y 侧 sum/square_sum DYNAMIC_UB_BRC（auxSrc 栈头预留 E=7744 实测）
 *  12: mode3 NDDMA NCHW FP16 x=[2,3,4,5] gamma/beta B=1 —— 两遍仿射 + FP16 双向完整
 *      CastTrait（上转 UNPACK_B16、下转仅第二遍 partial+beta 后一次）
 *  13: mode3 dynamic NDHWC FP16 x=[2,2,2,2,1024] —— 两遍仿射 + gamma/beta 经唯一 auxSrc
 *      串行广播复用 + FP16（dynamic E=10368）
 *  14: mode2 OneDim NCHW FP32 R=1 x=[2,3,1,1] —— 标量路径 momentum（mean/variance
 *      经 reserve 标量槽 staging）+ R=1 无偏方差为 0 哨兵
 *  15: mode0 NDDMA NCHW FP32 ±0 位级哨兵：sum=+0/sq=+0/x=-0 → Muls(1)/Adds(0) 未折叠
 *      的行为学证据（y 必须 bitwise +0；若 Adds(0) 折叠则 y=-0 0x80000000）
 * 正向场景与 spec NumPy 公式的 C++ float32 参考实现逐输出比对（混合容差 + 匹配率 + 最大绝对误差）。
 */

#include <iostream>
#include <cmath>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <memory>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "../../op_graph/in_training_update_v2_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::unique_ptr;
using std::vector;

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return string(tmp);
}

// ── spec NumPy 公式的 C++ float32 参考实现（逐输出 golden）────────────────
struct RefOut {
    vector<float> y; // x.dtype 语义（fp16 场景为下转后的值）
    vector<float> batchMean;
    vector<float> batchVar;
    vector<uint16_t> yF16; // fp16 场景：golden y 的 half 位型
};

static float RefClamp(float raw)
{
    if (std::isnan(raw)) {
        return raw; // NaN 保真
    }
    return (raw > 0.0f) ? raw : 0.0f; // 负值/-Inf/±0 → +0
}

static uint16_t F32ToF16Bits(float v)
{
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float F16BitsToF32(uint16_t bits)
{
    _Float16 h;
    memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

struct CaseDef {
    string name;
    vector<int64_t> xShape;
    Format xFormat;
    int64_t n;
    int64_t c;
    int64_t r;
    vector<int64_t> statShape; // T(F)
    bool channelLast;          // NHWC/NDHWC：x 的 (n,c,k) 元素位于 n*R*C + k*C + c
    uint32_t halfGroup;        // 负例：1..4 = gamma/beta/mean/variance 半组
    bool badRank;              // 负例：rank3
    uint32_t mode;             // 0..3 OPTIONAL_MODE（正例）
    bool isFp16;               // x/y dtype
    bool affineB1;             // gamma/beta batch 维 1（沿 N 广播）
    float momentum;
    float epsilon;
};

// x 中 (n, c) 实例第 k 个空间元素的线性下标
static inline int64_t XIndex(const CaseDef& cs, int64_t n, int64_t c, int64_t k)
{
    if (cs.channelLast) {
        return n * cs.c * cs.r + k * cs.c + c;
    }
    return (n * cs.c + c) * cs.r + k;
}

static RefOut ComputeGolden(const CaseDef& cs, const vector<float>& x, const vector<float>& sum,
                            const vector<float>& squareSum, const vector<float>& gamma, const vector<float>& beta,
                            const vector<float>& mean, const vector<float>& variance)
{
    const int64_t nc = cs.n * cs.c;
    const float rF = static_cast<float>(cs.r);
    const float rm1 = rF - 1.0f;
    const bool affine = (cs.mode == 1 || cs.mode == 3);
    const bool state = (cs.mode == 2 || cs.mode == 3);
    RefOut out;
    out.y.resize(x.size());
    out.batchMean.resize(nc);
    out.batchVar.resize(nc);
    if (cs.isFp16) {
        out.yF16.resize(x.size());
    }
    for (int64_t n = 0; n < cs.n; ++n) {
        for (int64_t c = 0; c < cs.c; ++c) {
            const int64_t i = n * cs.c + c;
            const float mu = sum[i] / rF;
            const float t1 = squareSum[i] / rF;
            const float t2 = mu * mu;
            const float raw = t1 - t2;
            const float v = RefClamp(raw);
            const float unbiased = (cs.r == 1) ? 0.0f : (v * rF) / rm1;
            if (state) {
                out.batchMean[i] = cs.momentum * mu + (1.0f - cs.momentum) * mean[i];
                out.batchVar[i] = cs.momentum * unbiased + (1.0f - cs.momentum) * variance[i];
            } else {
                out.batchMean[i] = mu;
                out.batchVar[i] = unbiased;
            }
            const float q = v + cs.epsilon;
            const float s = std::sqrt(q);
            // gamma/beta 的 (n,c) 等效值：B=1 时沿 N 广播
            const int64_t gIdx = cs.affineB1 ? c : i;
            const float g = affine ? gamma[gIdx] : 1.0f;
            const float b = affine ? beta[gIdx] : 0.0f;
            for (int64_t k = 0; k < cs.r; ++k) {
                const int64_t idx = XIndex(cs, n, c, k);
                const float d = x[idx] - mu;
                const float a = affine ? d * g : d * 1.0f;
                const float nn = a / s;
                const float y32 = affine ? nn + b : nn + 0.0f;
                out.y[idx] = y32;
                if (cs.isFp16) {
                    out.yF16[idx] = F32ToF16Bits(y32);
                }
            }
        }
    }
    return out;
}

// 混合容差判定：|a-g| <= atol + rtol*|g|；matched ratio >= 0.99 且 max abs err <= limit
static bool CompareOutputs(const string& name, const float* actual, const vector<float>& golden, size_t num,
                           bool fp16Tol)
{
    const double rtol = fp16Tol ? 0.001953125 : 0.0009765625;
    const double atol = fp16Tol ? 0.001953125 : 0.0000152587890625;
    const double maxAbsLimit = fp16Tol ? 0.1 : 0.01;
    size_t matched = 0;
    double maxAbs = 0.0;
    for (size_t i = 0; i < num; ++i) {
        const double a = static_cast<double>(actual[i]);
        const double g = static_cast<double>(golden[i]);
        if (std::isnan(g) && std::isnan(a)) {
            ++matched;
            continue;
        }
        if (std::isinf(g) && a == g) {
            ++matched;
            continue;
        }
        const double diff = std::fabs(a - g);
        if (diff <= atol + rtol * std::fabs(g)) {
            ++matched;
        }
        if (diff > maxAbs) {
            maxAbs = diff;
        }
    }
    const double ratio = (num == 0) ? 1.0 : static_cast<double>(matched) / static_cast<double>(num);
    const bool pass = (ratio >= 0.99) && (maxAbs <= maxAbsLimit) && !std::isnan(maxAbs);
    printf("  [%s] matched=%zu/%zu ratio=%.4f maxAbsErr=%.8g -> %s\n", name.c_str(), matched, num, ratio, maxAbs,
           pass ? "OK" : "MISMATCH");
    if (!pass) {
        const int64_t printCnt = static_cast<int64_t>(num) < 4 ? static_cast<int64_t>(num) : 4;
        for (int64_t j = 0; j < printCnt; j++) {
            printf("    sample[%ld] actual=%.8g golden=%.8g\n", static_cast<long>(j), actual[j], golden[j]);
        }
    }
    return pass;
}

static CaseDef MakeCase(int scenario)
{
    switch (scenario) {
        case 0:
            return {"OneDim_R1", {2, 3, 1, 1}, FORMAT_NCHW, 2,     3,     1,    {2, 3, 1, 1}, false,
                    0,           false,        0,           false, false, 0.1f, 1.0e-5f};
        case 1:
            return {"NDDMA_NCHW", {2, 3, 4, 5}, FORMAT_NCHW, 2,      3, 20, {2, 3, 1, 1}, false, 0, false, 0,
                    false,        false,        0.1f,        1.0e-5f};
        case 2:
            return {"NDDMA_NCDHW", {2, 3, 2, 4, 5}, FORMAT_NCDHW, 2,      3, 40, {2, 3, 1, 1, 1}, false, 0, false, 0,
                    false,         false,           0.1f,         1.0e-5f};
        case 3:
            return {"DYNAMIC_NHWC", {2, 2, 2, 1024}, FORMAT_NHWC, 2,      1024, 4, {2, 1, 1, 1024}, true, 0, false, 0,
                    false,          false,           0.1f,        1.0e-5f};
        case 4:
            return {"SCALAR_MIN", {1, 1, 1, 1}, FORMAT_NCHW, 1,      1, 1, {1, 1, 1, 1}, false, 0, false, 0,
                    false,        false,        0.1f,        1.0e-5f};
        case 5:
            return {"ERR_GAMMA_ONLY",
                    {2, 3, 4, 5},
                    FORMAT_NCHW,
                    2,
                    3,
                    20,
                    {2, 3, 1, 1},
                    false,
                    1,
                    false,
                    0,
                    false,
                    false,
                    0.1f,
                    1.0e-5f};
        case 7:
            return {"ERR_BETA_ONLY", {2, 3, 4, 5}, FORMAT_NCHW, 2,      3, 20, {2, 3, 1, 1}, false, 2, false, 0,
                    false,           false,        0.1f,        1.0e-5f};
        case 8:
            return {"ERR_MEAN_ONLY", {2, 3, 4, 5}, FORMAT_NCHW, 2,      3, 20, {2, 3, 1, 1}, false, 3, false, 0,
                    false,           false,        0.1f,        1.0e-5f};
        case 9:
            return {"ERR_VARIANCE_ONLY",
                    {2, 3, 4, 5},
                    FORMAT_NCHW,
                    2,
                    3,
                    20,
                    {2, 3, 1, 1},
                    false,
                    4,
                    false,
                    0,
                    false,
                    false,
                    0.1f,
                    1.0e-5f};
        // ── 迭代二 A1-Main：四模板整合冒烟 ──
        case 10: // mode1 NDDMA 多 chunk 两遍仿射生命周期哨兵
            return {"MODE1_NDDMA_2PASS",
                    {2, 3, 20, 50},
                    FORMAT_NCHW,
                    2,
                    3,
                    1000,
                    {2, 3, 1, 1},
                    false,
                    0,
                    false,
                    1,
                    false,
                    true,
                    0.1f,
                    1.0e-5f};
        case 11: // mode2 dynamic：momentum + DYNAMIC_UB_BRC
            return {"MODE2_DYNAMIC_MOM",
                    {2, 2, 2, 1024},
                    FORMAT_NHWC,
                    2,
                    1024,
                    4,
                    {2, 1, 1, 1024},
                    true,
                    0,
                    false,
                    2,
                    false,
                    false,
                    0.3f,
                    1.0e-5f};
        case 12: // mode3 fp16 NDDMA：两遍 + 双向 CastTrait
            return {"MODE3_FP16_NDDMA",
                    {2, 3, 4, 5},
                    FORMAT_NCHW,
                    2,
                    3,
                    20,
                    {2, 3, 1, 1},
                    false,
                    0,
                    false,
                    3,
                    true,
                    true,
                    0.1f,
                    1.0e-5f};
        case 13: // mode3 fp16 dynamic：两遍 + gamma/beta auxSrc 串行复用
            return {"MODE3_FP16_DYNAMIC",
                    {2, 2, 2, 2, 1024},
                    FORMAT_NDHWC,
                    2,
                    1024,
                    8,
                    {2, 1, 1, 1, 1024},
                    true,
                    0,
                    false,
                    3,
                    true,
                    true,
                    0.1f,
                    1.0e-5f};
        case 14: // mode2 OneDim R=1：标量 momentum + 无偏方差 0
            return {"MODE2_ONEDIM_R1",
                    {2, 3, 1, 1},
                    FORMAT_NCHW,
                    2,
                    3,
                    1,
                    {2, 3, 1, 1},
                    false,
                    0,
                    false,
                    2,
                    false,
                    false,
                    0.25f,
                    1.0e-5f};
        case 15: // mode0 ±0 位级哨兵（Muls(1)/Adds(0) 未折叠证据）
            return {"MODE0_NEGZERO_BITS",
                    {2, 3, 4, 5},
                    FORMAT_NCHW,
                    2,
                    3,
                    20,
                    {2, 3, 1, 1},
                    false,
                    0,
                    false,
                    0,
                    false,
                    false,
                    0.1f,
                    1.0e-5f};
        default:
            return {"ERR_RANK3", {2, 3, 4}, FORMAT_NCHW, 2,     3,     4,    {2, 3, 1, 1}, false,
                    0,           true,      0,           false, false, 0.1f, 1.0e-5f};
    }
}

struct InputData {
    vector<float> x;
    vector<float> sum;
    vector<float> squareSum;
    vector<float> gamma;
    vector<float> beta;
    vector<float> mean;
    vector<float> variance;
    vector<uint16_t> xF16;
};

static void GenInputData(const CaseDef& cs, InputData& in)
{
    const int64_t nc = cs.n * cs.c;
    const bool isZeroSentinel = (cs.mode == 0 && cs.name == "MODE0_NEGZERO_BITS");
    in.x.resize(static_cast<size_t>(nc * cs.r));
    for (size_t i = 0; i < in.x.size(); ++i) {
        if (isZeroSentinel) {
            in.x[i] = -0.0f; // x 全 -0：d=x-mu=-0 → Muls(1) 保 -0 → Adds(0) 归一 +0
        } else {
            in.x[i] = static_cast<float>((static_cast<int64_t>(i) * 37) % 199 - 99) / 7.0f;
        }
        if (cs.isFp16) {
            in.xF16.push_back(F32ToF16Bits(in.x[i]));
        }
    }
    in.sum.resize(static_cast<size_t>(nc));
    in.squareSum.resize(static_cast<size_t>(nc));
    in.gamma.assign(static_cast<size_t>(nc), 1.5f);
    in.beta.assign(static_cast<size_t>(nc), 1.5f);
    in.mean.assign(static_cast<size_t>(nc), 1.5f);
    in.variance.assign(static_cast<size_t>(nc), 1.5f);
    for (int64_t n = 0; n < cs.n; ++n) {
        for (int64_t c = 0; c < cs.c; ++c) {
            const int64_t i = n * cs.c + c;
            if (isZeroSentinel) {
                in.sum[i] = 0.0f;       // +0 → mu=+0
                in.squareSum[i] = 0.0f; // +0 → raw=+0 → v=+0
                continue;
            }
            float s = 0.0f;
            float q = 0.0f;
            for (int64_t k = 0; k < cs.r; ++k) {
                const float v = in.x[static_cast<size_t>(XIndex(cs, n, c, k))];
                s += v;
                q += v * v;
            }
            in.sum[i] = s;
            in.squareSum[i] = q;
            // 逐通道互异 gamma/beta/mean/variance：放大两遍生命周期违例的可观测性
            const float cv = 1.0f + 0.25f * static_cast<float>(c);
            in.gamma[i] = 1.0f + 0.5f * static_cast<float>(c % 7);
            in.beta[i] = -2.0f + 0.75f * static_cast<float>(c % 5);
            in.mean[i] = 0.5f * cv;
            in.variance[i] = 2.0f * cv;
        }
    }
}

int main(int argc, char* argv[])
{
    int scenario = 0;
    if (argc > 1) {
        scenario = atoi(argv[1]);
    }
    const CaseDef cs = MakeCase(scenario);
    printf("%s - INFO - scenario=%d (%s)\n", GetTime().c_str(), scenario, cs.name.c_str());

    const char* graph_name = "tc_ge_irrun_in_training_update_v2";
    Graph graph(graph_name);

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: GEInitialize failed\n", GetTime().c_str());
        return FAILED;
    }

    InputData in;
    GenInputData(cs, in);

    vector<ge::Tensor> input;
    vector<Operator> inputs;
    vector<Operator> outputs;

    auto updateOp = op::INTrainingUpdateV2("in_training_update_v2");
    updateOp.set_attr_momentum(cs.momentum);
    updateOp.set_attr_epsilon(cs.epsilon);

    const ge::DataType xDtype = cs.isFp16 ? DT_FLOAT16 : DT_FLOAT;
    auto addData = [&](const string& name, const vector<int64_t>& shape, Format fmt, ge::DataType dt, const void* data,
                       size_t bytes) {
        auto ph = op::Data(("placeholder_" + name).c_str()).set_attr_index(static_cast<int>(inputs.size()));
        TensorDesc desc = TensorDesc(ge::Shape(shape), fmt, dt);
        desc.SetPlacement(ge::kPlacementHost);
        desc.SetFormat(fmt);
        Tensor tensor;
        if (data != nullptr) {
            tensor = Tensor(desc, reinterpret_cast<uint8_t*>(const_cast<void*>(data)), bytes);
        }
        ph.update_input_desc_x(desc);
        ph.update_output_desc_y(desc);
        input.push_back(tensor);
        graph.AddOp(ph);
        inputs.push_back(ph);
        return ph;
    };
    auto wire = [&](const string& name, Operator ph) {
        if (name == "x") {
            updateOp.set_input_x(ph);
        } else if (name == "sum") {
            updateOp.set_input_sum(ph);
        } else if (name == "square_sum") {
            updateOp.set_input_square_sum(ph);
        } else if (name == "gamma") {
            updateOp.set_input_gamma(ph);
        } else if (name == "beta") {
            updateOp.set_input_beta(ph);
        } else if (name == "mean") {
            updateOp.set_input_mean(ph);
        } else if (name == "variance") {
            updateOp.set_input_variance(ph);
        }
    };

    const void* xData = cs.isFp16 ? static_cast<const void*>(in.xF16.data()) : static_cast<const void*>(in.x.data());
    const size_t xBytes = in.x.size() * (cs.isFp16 ? sizeof(uint16_t) : sizeof(float));
    wire("x", addData("x", cs.xShape, cs.xFormat, xDtype, xData, xBytes));
    wire("sum", addData("sum", cs.statShape, FORMAT_ND, DT_FLOAT, in.sum.data(), in.sum.size() * sizeof(float)));
    wire("square_sum", addData("square_sum", cs.statShape, FORMAT_ND, DT_FLOAT, in.squareSum.data(),
                               in.squareSum.size() * sizeof(float)));

    const bool affine = (cs.mode == 1 || cs.mode == 3);
    const bool state = (cs.mode == 2 || cs.mode == 3);
    const int64_t affineBatch = (affine && cs.affineB1) ? 1 : cs.n;
    vector<int64_t> affineShape = cs.statShape;
    affineShape[0] = affineBatch;
    int64_t affineElems = affineBatch;
    for (size_t i = 1; i < affineShape.size(); ++i) {
        affineElems *= affineShape[i];
    }
    if (affine) {
        wire("gamma", addData("gamma", affineShape, FORMAT_ND, DT_FLOAT, in.gamma.data(),
                              static_cast<size_t>(affineElems) * sizeof(float)));
        wire("beta", addData("beta", affineShape, FORMAT_ND, DT_FLOAT, in.beta.data(),
                             static_cast<size_t>(affineElems) * sizeof(float)));
    }
    if (state) {
        wire("mean",
             addData("mean", cs.statShape, FORMAT_ND, DT_FLOAT, in.mean.data(), in.mean.size() * sizeof(float)));
        wire("variance", addData("variance", cs.statShape, FORMAT_ND, DT_FLOAT, in.variance.data(),
                                 in.variance.size() * sizeof(float)));
    }
    // 负例：optional 半组（gamma=1 / beta=2 / mean=3 / variance=4）
    if (cs.halfGroup == 1) {
        wire("gamma",
             addData("gamma", cs.statShape, FORMAT_ND, DT_FLOAT, in.gamma.data(), in.gamma.size() * sizeof(float)));
    } else if (cs.halfGroup == 2) {
        wire("beta",
             addData("beta", cs.statShape, FORMAT_ND, DT_FLOAT, in.gamma.data(), in.gamma.size() * sizeof(float)));
    } else if (cs.halfGroup == 3) {
        wire("mean",
             addData("mean", cs.statShape, FORMAT_ND, DT_FLOAT, in.gamma.data(), in.gamma.size() * sizeof(float)));
    } else if (cs.halfGroup == 4) {
        wire("variance",
             addData("variance", cs.statShape, FORMAT_ND, DT_FLOAT, in.gamma.data(), in.gamma.size() * sizeof(float)));
    }

    TensorDesc yDesc(ge::Shape(cs.xShape), cs.xFormat, xDtype);
    updateOp.update_output_desc_y(yDesc);
    TensorDesc bmDesc(ge::Shape(cs.statShape), cs.xFormat, DT_FLOAT);
    updateOp.update_output_desc_batch_mean(bmDesc);
    updateOp.update_output_desc_batch_variance(bmDesc);
    outputs.push_back(updateOp);
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> build_options = {};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("Create session failed\n");
        GEFinalize();
        return FAILED;
    }
    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: AddGraph failed ret=%u\n", GetTime().c_str(), ret);
        delete session;
        GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: RunGraph start\n", GetTime().c_str());
    vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        const bool expectFail = cs.halfGroup != 0 || cs.badRank;
        if (expectFail) {
            printf("S%d %s: PASS (expected host rejection, RunGraph failed as expected)\n", scenario, cs.name.c_str());
            printf("  error: %s\n", error_msg.GetString());
            delete session;
            GEFinalize();
            return SUCCESS;
        }
        printf("S%d %s: FAIL (RunGraph failed, error: %s)\n", scenario, cs.name.c_str(), error_msg.GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }

    const bool expectFail = cs.halfGroup != 0 || cs.badRank;
    if (expectFail) {
        printf("S%d %s: FAIL (expected host rejection but RunGraph succeeded)\n", scenario, cs.name.c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: RunGraph success\n", GetTime().c_str());
    const RefOut golden = ComputeGolden(cs, in.x, in.sum, in.squareSum, in.gamma, in.beta, in.mean, in.variance);
    bool allPass = true;
    if (output.size() != 3) {
        printf("S%d %s: FAIL (output num=%zu != 3)\n", scenario, cs.name.c_str(), output.size());
        allPass = false;
    } else if (cs.name == "MODE0_NEGZERO_BITS") {
        // ±0 位级哨兵：y 必须 bitwise +0（0x00000000）；Adds(0) 折叠则出现 0x80000000
        const uint32_t* yBits = reinterpret_cast<const uint32_t*>(output[0].GetData());
        size_t badPos = SIZE_MAX;
        for (size_t i = 0; i < golden.y.size(); ++i) {
            if (yBits[i] != 0x00000000u) {
                badPos = i;
                break;
            }
        }
        if (badPos != SIZE_MAX) {
            printf("  [y-bits] FAIL at %zu: 0x%08x (expect 0x00000000; 0x80000000 => Adds(0) folded)\n", badPos,
                   yBits[badPos]);
            allPass = false;
        } else {
            printf("  [y-bits] all %zu elements bitwise +0 (Muls(1)/Adds(0) no-fold evidence) OK\n", golden.y.size());
        }
        const float* bmOut = reinterpret_cast<const float*>(output[1].GetData());
        const float* bvOut = reinterpret_cast<const float*>(output[2].GetData());
        allPass = CompareOutputs("batch_mean", bmOut, golden.batchMean, golden.batchMean.size(), false) && allPass;
        allPass = CompareOutputs("batch_variance", bvOut, golden.batchVar, golden.batchVar.size(), false) && allPass;
    } else {
        if (cs.isFp16) {
            const uint16_t* yOut16 = reinterpret_cast<const uint16_t*>(output[0].GetData());
            vector<float> yActual(golden.y.size());
            vector<float> yGoldenF16(golden.y.size());
            for (size_t i = 0; i < golden.y.size(); ++i) {
                yActual[i] = F16BitsToF32(yOut16[i]);
                yGoldenF16[i] = F16BitsToF32(golden.yF16[i]);
            }
            allPass = CompareOutputs("y(fp16)", yActual.data(), yGoldenF16, yGoldenF16.size(), true) && allPass;
        } else {
            const float* yOut = reinterpret_cast<const float*>(output[0].GetData());
            allPass = CompareOutputs("y", yOut, golden.y, golden.y.size(), false) && allPass;
        }
        const float* bmOut = reinterpret_cast<const float*>(output[1].GetData());
        const float* bvOut = reinterpret_cast<const float*>(output[2].GetData());
        allPass = CompareOutputs("batch_mean", bmOut, golden.batchMean, golden.batchMean.size(), false) && allPass;
        allPass = CompareOutputs("batch_variance", bvOut, golden.batchVar, golden.batchVar.size(), false) && allPass;
    }

    delete session;
    session = nullptr;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("GEFinalize failed\n");
        return FAILED;
    }
    printf("S%d %s: %s\n", scenario, cs.name.c_str(), allPass ? "PASS" : "FAIL");
    return allPass ? SUCCESS : FAILED;
}
