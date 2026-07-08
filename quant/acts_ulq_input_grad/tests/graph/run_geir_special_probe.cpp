/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file run_geir_special_probe.cpp
 * \brief ActsULQInputGrad 定向 GROUND-TRUTH 探针（spec 契约矛盾裁决）。
 *
 * 目的：真机 NPU 观测 y_grad = +inf/-inf/nan、两掩码全 1（透传）时，
 *       算子输出到底是 IEEE 透传（inf/-inf/nan）还是硬件饱和（+65504/-65504）。
 *       这是 ground-truth 采集，不做 golden 比对，如实打印 NPU 输出原始 fp16 bit/值。
 *
 * 关键点：绝不复用 FloatToHalf（那个 codec 在编码时把 inf 饱和成 0x7BFF），
 *        本探针为 fp16 输入直接注入 IEEE 原始 bit：
 *          +inf = 0x7C00, -inf = 0xFC00, nan = 0x7E00, +100 = 0x5640, -100 = 0xD640
 *        输出侧直接读取原始 uint16 bit 并同时打印 IEEE 解码值，不做任何饱和处理。
 *
 * 用例：
 *   K2 (fp16 y_grad + fp16 mask -> fp16), shape [8]
 *     y_grad = [+inf,-inf,nan,+inf,-inf,nan,100,-100], mask_min=全1, mask_max=全1
 *   K4 (fp32 y_grad + fp32 mask -> fp32), shape [8]  对照组
 *     y_grad = [+inf,-inf,nan,+inf,-inf,nan,100,-100], mask_min=全1, mask_max=全1
 *
 * 运行环境：NPU / Real（GEInitialize + Session::RunGraph 真机执行，禁止 mock）。
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <map>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"

#include "acts_ulq_input_grad_proto.h"

using namespace ge;
using std::string;
using std::vector;

#define FAILED (-1)
#define SUCCESS 0

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S", localtime(&timep));
    return tmp;
}

// IEEE-754 half(uint16) -> float, 忠实解码（inf/nan 原样透出，绝不饱和）。
static float HalfBitsToFloat(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t man = (h & 0x03FFu);
    uint32_t f;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((man & 0x0400u) == 0) { man <<= 1; exp--; }
            man &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (man << 13);  // inf / nan 原样
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, sizeof(out));
    return out;
}

static string HalfClassify(uint16_t h)
{
    uint16_t exp = (h & 0x7C00u) >> 10;
    uint16_t man = (h & 0x03FFu);
    bool neg = (h & 0x8000u) != 0;
    if (exp == 0x1F) {
        if (man == 0) return neg ? "-inf(IEEE)" : "+inf(IEEE)";
        return "nan(IEEE)";
    }
    if (h == 0x7BFF) return "+65504(fp16 max, SATURATED)";
    if (h == 0xFBFF) return "-65504(fp16 max, SATURATED)";
    return "finite";
}

static string F32Classify(float v)
{
    if (std::isnan(v)) return "nan(IEEE)";
    if (std::isinf(v)) return v < 0 ? "-inf(IEEE)" : "+inf(IEEE)";
    return "finite";
}

int main(int argc, char* argv[])
{
    const char* logPath = (argc > 1) ? argv[1] : "./results/geir_special_probe.log";
    FILE* logfp = fopen(logPath, "w");
    auto emit = [&](const string& s) {
        printf("%s\n", s.c_str());
        if (logfp) { fprintf(logfp, "%s\n", s.c_str()); fflush(logfp); }
    };

    const int64_t N = 8;
    vector<int64_t> shape = {N};

    // ---- 输入原始 bit / 值 ----
    // fp16 IEEE 原始 bit（严禁经过饱和 codec）
    // idx: 0:+inf 1:-inf 2:nan 3:+inf 4:-inf 5:nan 6:+100 7:-100
    uint16_t ygHalf[N] = {0x7C00, 0xFC00, 0x7E00, 0x7C00, 0xFC00, 0x7E00, 0x5640, 0xD640};
    const char* ygDesc[N] = {"+inf", "-inf", "nan", "+inf", "-inf", "nan", "+100", "-100"};
    // fp32 IEEE 值
    float ygF32[N];
    ygF32[0] = INFINITY; ygF32[1] = -INFINITY; ygF32[2] = NAN;
    ygF32[3] = INFINITY; ygF32[4] = -INFINITY; ygF32[5] = NAN;
    ygF32[6] = 100.0f;   ygF32[7] = -100.0f;

    emit(GetTime() + " [PROBE] ActsULQInputGrad fp16 inf/nan passthrough GROUND-TRUTH probe");
    emit("goal: resolve spec contract (fp16 inf/nan -> IEEE passthrough OR hw saturation 65504?)");
    emit("masks: clamp_min_mask=ALL 1, clamp_max_mask=ALL 1 (passthrough, signal=1)");
    emit("y_grad = [+inf,-inf,nan,+inf,-inf,nan,+100,-100]");
    emit("NOTE: raw IEEE fp16 bits injected directly (NOT via saturating codec). No golden compare.");
    emit("proto: op_graph/acts_ulq_input_grad_proto.h  vendor: acts_ulq_input_grad_custom");

    std::map<AscendString, AscendString> globalOpts = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"},
    };
    Status ret = ge::GEInitialize(globalOpts);
    if (ret != SUCCESS) {
        AscendString em = ge::GEGetErrorMsgV2();
        emit("FATAL: GEInitialize failed ret=" + std::to_string(ret) + " msg=" + (em.GetString() ? em.GetString() : ""));
        if (logfp) fclose(logfp);
        return FAILED;
    }
    emit("GEInitialize success (runtime backend = NPU/Real)");

    // ================= K2: fp16 + fp16 -> fp16 =================
    int k2fail = 0;
    {
        emit("");
        emit("===== K2 (fp16 y_grad + fp16 mask -> fp16), shape [8] =====");
        TensorDesc ygD(Shape(shape), FORMAT_ND, DT_FLOAT16);
        TensorDesc mnD(Shape(shape), FORMAT_ND, DT_FLOAT16);
        ygD.SetRealDimCnt(1); mnD.SetRealDimCnt(1);

        auto pYg = op::Data("y_grad_ph").set_attr_index(0);
        auto pMn = op::Data("clamp_min_mask_ph").set_attr_index(1);
        auto pMx = op::Data("clamp_max_mask_ph").set_attr_index(2);
        pYg.update_input_desc_x(ygD); pYg.update_output_desc_y(ygD);
        pMn.update_input_desc_x(mnD); pMn.update_output_desc_y(mnD);
        pMx.update_input_desc_x(mnD); pMx.update_output_desc_y(mnD);

        auto node = op::ActsULQInputGrad("acts_ulq_input_grad_k2");
        node.set_input_y_grad(pYg);
        node.set_input_clamp_min_mask(pMn);
        node.set_input_clamp_max_mask(pMx);
        node.update_input_desc_y_grad(ygD);
        node.update_input_desc_clamp_min_mask(mnD);
        node.update_input_desc_clamp_max_mask(mnD);
        TensorDesc outD(Shape(shape), FORMAT_ND, DT_FLOAT16);
        node.update_output_desc_x_grad(outD);

        Graph graph("g_k2_probe");
        std::vector<Operator> ins{pYg, pMn, pMx};
        std::vector<Operator> outs{node};
        graph.SetInputs(ins).SetOutputs(outs);

        // 输入 tensor：y_grad 用原始 fp16 bit，mask 全 1（fp16 1.0 = 0x3C00）
        vector<uint8_t> ygRaw(N * 2), mnRaw(N * 2), mxRaw(N * 2);
        for (int64_t i = 0; i < N; ++i) {
            __builtin_memcpy(ygRaw.data() + i * 2, &ygHalf[i], 2);
            uint16_t one = 0x3C00;  // fp16 1.0
            __builtin_memcpy(mnRaw.data() + i * 2, &one, 2);
            __builtin_memcpy(mxRaw.data() + i * 2, &one, 2);
        }
        Tensor tYg(ygD, ygRaw.data(), ygRaw.size());
        Tensor tMn(mnD, mnRaw.data(), mnRaw.size());
        Tensor tMx(mnD, mxRaw.data(), mxRaw.size());
        std::vector<Tensor> feeds{tYg, tMn, tMx};

        std::map<AscendString, AscendString> gopts;
        Session* session = new (std::nothrow) Session(gopts);
        uint32_t gid = 0;
        ret = session->AddGraph(gid, graph, gopts);
        if (ret != SUCCESS) {
            AscendString em = ge::GEGetErrorMsgV2();
            emit("K2 AddGraph FAIL ret=" + std::to_string(ret) + " " + (em.GetString() ? em.GetString() : ""));
            k2fail = 1;
        } else {
            std::vector<Tensor> outT;
            ret = session->RunGraph(gid, feeds, outT);
            if (ret != SUCCESS || outT.empty()) {
                AscendString em = ge::GEGetErrorMsgV2();
                emit("K2 RunGraph FAIL ret=" + std::to_string(ret) + " " + (em.GetString() ? em.GetString() : ""));
                k2fail = 1;
            } else {
                uint8_t* od = outT[0].GetData();
                emit("K2 [NPU/Real] RunGraph OK. Raw fp16 output (masks all 1, expect passthrough of y_grad):");
                emit("  idx | y_grad_in | out_hex | out_val      | classification");
                for (int64_t i = 0; i < N; ++i) {
                    uint16_t ob;
                    __builtin_memcpy(&ob, od + i * 2, 2);
                    float ov = HalfBitsToFloat(ob);
                    char buf[256];
                    snprintf(buf, sizeof(buf), "   %lld  | %-9s | 0x%04X  | %-12.6g | %s",
                             (long long)i, ygDesc[i], ob, ov, HalfClassify(ob).c_str());
                    emit(buf);
                }
            }
        }
        delete session;
    }

    // ================= K4: fp32 + fp32 -> fp32 (对照) =================
    int k4fail = 0;
    {
        emit("");
        emit("===== K4 (fp32 y_grad + fp32 mask -> fp32), shape [8] (control) =====");
        TensorDesc ygD(Shape(shape), FORMAT_ND, DT_FLOAT);
        TensorDesc mnD(Shape(shape), FORMAT_ND, DT_FLOAT);
        ygD.SetRealDimCnt(1); mnD.SetRealDimCnt(1);

        auto pYg = op::Data("y_grad_ph4").set_attr_index(0);
        auto pMn = op::Data("clamp_min_mask_ph4").set_attr_index(1);
        auto pMx = op::Data("clamp_max_mask_ph4").set_attr_index(2);
        pYg.update_input_desc_x(ygD); pYg.update_output_desc_y(ygD);
        pMn.update_input_desc_x(mnD); pMn.update_output_desc_y(mnD);
        pMx.update_input_desc_x(mnD); pMx.update_output_desc_y(mnD);

        auto node = op::ActsULQInputGrad("acts_ulq_input_grad_k4");
        node.set_input_y_grad(pYg);
        node.set_input_clamp_min_mask(pMn);
        node.set_input_clamp_max_mask(pMx);
        node.update_input_desc_y_grad(ygD);
        node.update_input_desc_clamp_min_mask(mnD);
        node.update_input_desc_clamp_max_mask(mnD);
        TensorDesc outD(Shape(shape), FORMAT_ND, DT_FLOAT);
        node.update_output_desc_x_grad(outD);

        Graph graph("g_k4_probe");
        std::vector<Operator> ins{pYg, pMn, pMx};
        std::vector<Operator> outs{node};
        graph.SetInputs(ins).SetOutputs(outs);

        vector<uint8_t> ygRaw(N * 4), mnRaw(N * 4), mxRaw(N * 4);
        for (int64_t i = 0; i < N; ++i) {
            __builtin_memcpy(ygRaw.data() + i * 4, &ygF32[i], 4);
            float one = 1.0f;
            __builtin_memcpy(mnRaw.data() + i * 4, &one, 4);
            __builtin_memcpy(mxRaw.data() + i * 4, &one, 4);
        }
        Tensor tYg(ygD, ygRaw.data(), ygRaw.size());
        Tensor tMn(mnD, mnRaw.data(), mnRaw.size());
        Tensor tMx(mnD, mxRaw.data(), mxRaw.size());
        std::vector<Tensor> feeds{tYg, tMn, tMx};

        std::map<AscendString, AscendString> gopts;
        Session* session = new (std::nothrow) Session(gopts);
        uint32_t gid = 0;
        ret = session->AddGraph(gid, graph, gopts);
        if (ret != SUCCESS) {
            AscendString em = ge::GEGetErrorMsgV2();
            emit("K4 AddGraph FAIL ret=" + std::to_string(ret) + " " + (em.GetString() ? em.GetString() : ""));
            k4fail = 1;
        } else {
            std::vector<Tensor> outT;
            ret = session->RunGraph(gid, feeds, outT);
            if (ret != SUCCESS || outT.empty()) {
                AscendString em = ge::GEGetErrorMsgV2();
                emit("K4 RunGraph FAIL ret=" + std::to_string(ret) + " " + (em.GetString() ? em.GetString() : ""));
                k4fail = 1;
            } else {
                uint8_t* od = outT[0].GetData();
                emit("K4 [NPU/Real] RunGraph OK. Raw fp32 output (masks all 1, expect passthrough of y_grad):");
                emit("  idx | y_grad_in | out_hex     | out_val      | classification");
                for (int64_t i = 0; i < N; ++i) {
                    uint32_t ob;
                    __builtin_memcpy(&ob, od + i * 4, 4);
                    float ov;
                    __builtin_memcpy(&ov, od + i * 4, 4);
                    char buf[256];
                    snprintf(buf, sizeof(buf), "   %lld  | %-9s | 0x%08X  | %-12.6g | %s",
                             (long long)i, ygDesc[i], ob, ov, F32Classify(ov).c_str());
                    emit(buf);
                }
            }
        }
        delete session;
    }

    emit("");
    emit("========================================");
    emit(string("PROBE DONE [NPU/Real]  k2_err=") + std::to_string(k2fail) + " k4_err=" + std::to_string(k4fail));
    emit("This probe records NPU ground truth only; no pass/fail verdict on values.");
    emit("========================================");

    ge::GEFinalize();
    if (logfp) fclose(logfp);
    return (k2fail || k4fail) ? FAILED : SUCCESS;
}
