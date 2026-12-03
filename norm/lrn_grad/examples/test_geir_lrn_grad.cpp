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
 * \file test_geir_lrn_grad.cpp
 * \brief LRNGrad GE图调用样例（图模式真机验证）。
 *
 * 构造 grads/x/y -> LRNGrad -> z 的单算子图，覆盖fp32/fp16两种dtype组合
 * （各对应一个kernel二进制）与多个depth_radius桶；golden在host侧按
 * float64公式计算，与device输出比对。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "array_ops.h"
#include "../op_graph/lrn_grad_proto.h"

#define FAILED (-1)
#define SUCCESS 0

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

using namespace ge;
using std::string;
using std::vector;

namespace {
std::string GetGeError()
{
    const AscendString errorMessage = GEGetErrorMsgV2();
    return errorMessage.GetString() == nullptr ? "" : errorMessage.GetString();
}

uint32_t GetDataTypeSize(DataType dt)
{
    return (dt == DT_FLOAT16) ? 2U : 4U;
}

void Fp32ToFp16(const vector<float>& src, vector<uint16_t>& dst)
{
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&src[i]);
        const uint16_t sign = (raw >> 16) & 0x8000;
        const uint16_t exp = (raw >> 23) & 0xff;
        const uint32_t mant = raw & 0x7fffff;
        if (exp == 0 || exp < 102) { // |v| < 2^-24：舍入后必为0（含subnormal舍入）
            dst[i] = sign;
        } else if (exp < 113) { // subnormal：fp16非规格化 m16 = (2^23+mant) >> (126-exp)
            dst[i] = sign | static_cast<uint16_t>((mant | 0x800000) >> (126 - exp));
        } else if (exp > 142) { // |v| >= 65520：饱和为inf
            dst[i] = sign | 0x7c00;
        } else {
            dst[i] = sign | static_cast<uint16_t>((exp - 112) << 10) | static_cast<uint16_t>(mant >> 13);
        }
    }
}

float Fp16ToFp32(uint16_t v)
{
    const uint32_t sign = (v >> 15) & 1;
    const uint32_t exp = (v >> 10) & 0x1f;
    const uint32_t mant = v & 0x3ff;
    uint32_t f32;
    if (exp == 0) { // subnormal/zero：先按位拼成float subnormal再乘2^112还原 mant*2^-24
        const uint32_t subBits = (sign << 31) | (mant << 13);
        float sub = *reinterpret_cast<const float*>(&subBits);
        return sub * 5192296858534826255070579291589694976.0f; // 2^112
    } else if (exp == 31) {
        f32 = (sign << 31) | 0x7f800000 | (mant << 13);
    } else {
        f32 = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    return *reinterpret_cast<float*>(&f32);
}

// LRNGrad golden：D_j = bias + alpha*sum_{k in W(j)} x_k^2；
// z_j = g_j*D_j^(-beta) - 2*alpha*beta*x_j*sum_{k in W(j)} y_k*g_k/D_k（NCHW）
vector<double> LrnGradGolden(const vector<double>& g, const vector<double>& x, const vector<double>& y,
                             int64_t n, int64_t c, int64_t hw, int64_t radius, double bias, double alpha, double beta)
{
    vector<double> d(static_cast<size_t>(n * c * hw), 0.0);
    for (int64_t i = 0; i < n * c * hw; i++) {
        const int64_t pos = i % hw;
        const int64_t ch = (i / hw) % c;
        double sumSq = 0.0;
        for (int64_t k = std::max<int64_t>(0, ch - radius); k <= std::min<int64_t>(c - 1, ch + radius); k++) {
            const double xv = x[static_cast<size_t>((i / (c * hw)) * c * hw + k * hw + pos)];
            sumSq += xv * xv;
        }
        d[i] = bias + alpha * sumSq;
    }
    vector<double> z(static_cast<size_t>(n * c * hw), 0.0);
    for (int64_t i = 0; i < n * c * hw; i++) {
        const int64_t pos = i % hw;
        const int64_t ch = (i / hw) % c;
        double cross = 0.0;
        for (int64_t k = std::max<int64_t>(0, ch - radius); k <= std::min<int64_t>(c - 1, ch + radius); k++) {
            const size_t idx = static_cast<size_t>((i / (c * hw)) * c * hw + k * hw + pos);
            cross += y[idx] * g[idx] / d[idx];
        }
        z[i] = g[i] * std::pow(d[i], -beta) - 2.0 * alpha * beta * x[i] * cross;
    }
    return z;
}

struct TestCase {
    string name;
    vector<int64_t> shape; // NCHW
    int64_t depthRadius;
    double bias;
    double alpha;
    double beta;
    DataType dtype;
    double relTol;
};
} // namespace

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    const TestCase cases[] = {
        {"tiny_single_task_fp32", {1, 7, 2, 4}, 2, 1.0, 0.1, 0.75, DT_FLOAT, 1e-4},
        {"tiny_fp16", {1, 7, 1, 5}, 2, 1.0, 0.1, 0.75, DT_FLOAT16, 1e-2},
        {"alexnet_norm2_fp32", {1, 256, 13, 13}, 2, 2.0, 1e-4, 0.75, DT_FLOAT, 1e-4},
        {"alexnet_norm2_fp16", {1, 256, 13, 13}, 2, 2.0, 1e-4, 0.75, DT_FLOAT16, 1e-2},
        {"googlenet_norm1_fp32", {1, 64, 56, 56}, 2, 1.0, 1e-4, 0.75, DT_FLOAT, 1e-4},
        {"tf_default_radius5_fp32", {2, 40, 5, 7}, 5, 1.0, 1.0, 0.5, DT_FLOAT, 1e-4},
        {"radius0_fp16", {1, 33, 2, 9}, 0, 1.0, 0.25, 0.75, DT_FLOAT16, 1e-2},
        {"channel_tail_fp32", {2, 37, 3, 21}, 2, 1.0, 0.25, 0.75, DT_FLOAT, 1e-4},
    };

    printf("[LRNGrad] start GE initialize\n");
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "6"}, {"ge.graphRunMode", "1"}};
    CHECK_RET(ge::GEInitialize(globalOptions) == SUCCESS,
              printf("[LRNGrad] ERROR - GEInitialize failed: %s\n", GetGeError().c_str()); return FAILED);
    printf("[LRNGrad] GEInitialize success\n");

    std::map<ge::AscendString, ge::AscendString> sessionOptions = {};
    ge::Session* session = new ge::Session(sessionOptions);
    CHECK_RET(session != nullptr, ge::GEFinalize(); return FAILED);

    int passed = 0;
    int failed = 0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const auto& tc = cases[ci];
        const int64_t n = tc.shape[0];
        const int64_t c = tc.shape[1];
        const int64_t hw = tc.shape[2] * tc.shape[3];
        const int64_t elemCount = n * c * hw;
        printf("\n=== Case %zu: %s | shape=(%ld,%ld,%ld,%ld) r=%ld dtype=%d ===\n", ci, tc.name.c_str(), n, c,
               tc.shape[2], tc.shape[3], tc.depthRadius, static_cast<int>(tc.dtype));

        // 输入：x随机，y = LRN(x)，grads随机（幅度与典型训练场景相当）
        vector<double> xd(static_cast<size_t>(elemCount));
        vector<double> yd(static_cast<size_t>(elemCount));
        vector<double> gd(static_cast<size_t>(elemCount));
        srand(42);
        for (int64_t i = 0; i < elemCount; i++) {
            xd[i] = -2.0 + 4.0 * rand() / RAND_MAX;
            gd[i] = -0.5 + 1.0 * rand() / RAND_MAX;
        }
        for (int64_t i = 0; i < elemCount; i++) {
            const int64_t pos = i % hw;
            const int64_t ch = (i / hw) % c;
            double sumSq = 0.0;
            for (int64_t k = std::max<int64_t>(0, ch - tc.depthRadius);
                 k <= std::min<int64_t>(c - 1, ch + tc.depthRadius); k++) {
                const double xv = xd[static_cast<size_t>((i / (c * hw)) * c * hw + k * hw + pos)];
                sumSq += xv * xv;
            }
            const double d = tc.bias + tc.alpha * sumSq;
            yd[i] = xd[i] * std::pow(d, -tc.beta);
        }
        const vector<double> golden = LrnGradGolden(gd, xd, yd, n, c, hw, tc.depthRadius, tc.bias, tc.alpha, tc.beta);

        // 构图：grads/x/y -> LRNGrad -> z
        Graph graph("lrn_grad_graph");
        TensorDesc inDesc(ge::Shape(tc.shape), FORMAT_NCHW, tc.dtype);
        inDesc.SetPlacement(ge::kPlacementHost);
        inDesc.SetFormat(FORMAT_NCHW);

        auto gradsData = op::Data("grads");
        gradsData.set_attr_index(0);
        gradsData.update_input_desc_x(inDesc);
        gradsData.update_output_desc_y(inDesc);
        auto xData = op::Data("x");
        xData.set_attr_index(1);
        xData.update_input_desc_x(inDesc);
        xData.update_output_desc_y(inDesc);
        auto yData = op::Data("y");
        yData.set_attr_index(2);
        yData.update_input_desc_x(inDesc);
        yData.update_output_desc_y(inDesc);

        TensorDesc outDesc(ge::Shape(tc.shape), FORMAT_NCHW, tc.dtype);
        outDesc.SetPlacement(ge::kPlacementHost);
        outDesc.SetFormat(FORMAT_NCHW);

        auto lrnGradOp = op::LRNGrad("lrn_grad");
        lrnGradOp.set_input_grads(gradsData);
        lrnGradOp.set_input_x(xData);
        lrnGradOp.set_input_y(yData);
        lrnGradOp.set_attr_depth_radius(tc.depthRadius);
        lrnGradOp.set_attr_bias(static_cast<float>(tc.bias));
        lrnGradOp.set_attr_alpha(static_cast<float>(tc.alpha));
        lrnGradOp.set_attr_beta(static_cast<float>(tc.beta));
        lrnGradOp.update_input_desc_grads(inDesc);
        lrnGradOp.update_input_desc_x(inDesc);
        lrnGradOp.update_input_desc_y(inDesc);
        lrnGradOp.update_output_desc_z(outDesc);

        graph.AddOp(gradsData);
        graph.AddOp(xData);
        graph.AddOp(yData);
        graph.AddOp(lrnGradOp);
        vector<Operator> graphInputs{gradsData, xData, yData};
        vector<Operator> graphOutputs{lrnGradOp};
        graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

        // 准备输入张量数据
        const uint32_t elemSize = GetDataTypeSize(tc.dtype);
        const size_t dataLen = static_cast<size_t>(elemCount) * elemSize;
        vector<uint8_t> gradsBuf(dataLen, 0);
        vector<uint8_t> xBuf(dataLen, 0);
        vector<uint8_t> yBuf(dataLen, 0);
        if (tc.dtype == DT_FLOAT16) {
            vector<uint16_t> tmp;
            Fp32ToFp16(vector<float>(gd.begin(), gd.end()), tmp);
            std::memcpy(gradsBuf.data(), tmp.data(), dataLen);
            Fp32ToFp16(vector<float>(xd.begin(), xd.end()), tmp);
            std::memcpy(xBuf.data(), tmp.data(), dataLen);
            Fp32ToFp16(vector<float>(yd.begin(), yd.end()), tmp);
            std::memcpy(yBuf.data(), tmp.data(), dataLen);
        } else {
            std::memcpy(gradsBuf.data(), gd.data(), dataLen);
            std::memcpy(xBuf.data(), xd.data(), dataLen);
            std::memcpy(yBuf.data(), yd.data(), dataLen);
        }
        Tensor gradsTensor(inDesc, gradsBuf.data(), dataLen);
        Tensor xTensor(inDesc, xBuf.data(), dataLen);
        Tensor yTensor(inDesc, yBuf.data(), dataLen);
        vector<Tensor> inputs{gradsTensor, xTensor, yTensor};

        const uint32_t graphId = static_cast<uint32_t>(ci);
        std::map<AscendString, AscendString> graphOptions = {};
        if (session->AddGraph(graphId, graph, graphOptions) != SUCCESS) {
            printf("  FAIL: AddGraph failed: %s\n", GetGeError().c_str());
            failed++;
            continue;
        }
        vector<Tensor> outputs;
        const Status runRet = session->RunGraph(graphId, inputs, outputs);
        if (runRet != SUCCESS || outputs.empty()) {
            printf("  FAIL: RunGraph failed (ret=%d): %s\n", runRet, GetGeError().c_str());
            failed++;
            continue;
        }

        // 校验输出shape/dtype后与golden比对
        {
            const TensorDesc& gotDesc = outputs[0].GetTensorDesc();
            if (gotDesc.GetDataType() != tc.dtype || gotDesc.GetShape().GetShapeSize() != elemCount) {
                printf("  FAIL: output desc mismatch (dtype=%d size=%ld want=%ld)\n",
                       static_cast<int>(gotDesc.GetDataType()), gotDesc.GetShape().GetShapeSize(), elemCount);
                failed++;
                continue;
            }
        }
        const uint8_t* rawData = outputs[0].GetData();
        vector<double> got(static_cast<size_t>(elemCount), 0.0);
        if (tc.dtype == DT_FLOAT16) {
            const uint16_t* fp16 = reinterpret_cast<const uint16_t*>(rawData);
            for (int64_t i = 0; i < elemCount; i++) {
                got[i] = static_cast<double>(Fp16ToFp32(fp16[i]));
            }
        } else {
            const float* fp32 = reinterpret_cast<const float*>(rawData);
            for (int64_t i = 0; i < elemCount; i++) {
                got[i] = static_cast<double>(fp32[i]);
            }
        }

        int mismatches = 0;
        double maxRel = 0.0;
        for (int64_t i = 0; i < elemCount; i++) {
            const double absErr = std::abs(got[i] - golden[i]);
            // 分母下限取fp16最小规格化数(2^-14)：subnormal区间的相对量化误差按绝对精度衡量
            const double denom = std::max(std::abs(golden[i]), (tc.dtype == DT_FLOAT16) ? 6.103515625e-05 : 1e-6);
            const double relErr = absErr / denom;
            if (relErr > maxRel) {
                maxRel = relErr;
            }
            if (relErr > tc.relTol) {
                if (mismatches < 3) {
                    printf("  mism[%ld]: exp=%.6f act=%.6f rel=%.2e\n", i, golden[i], got[i], relErr);
                }
                mismatches++;
            }
        }

        if (mismatches == 0) {
            printf("  PASS (maxRelErr=%.2e)\n", maxRel);
            passed++;
        } else {
            printf("  FAIL: %d/%ld mismatches (maxRelErr=%.2e)\n", mismatches, elemCount, maxRel);
            failed++;
        }
    }

    printf("\n=== LRNGrad GEIR result: %d PASS, %d FAIL ===\n", passed, failed);
    delete session;
    ge::GEFinalize();
    return (failed == 0) ? SUCCESS : FAILED;
}
