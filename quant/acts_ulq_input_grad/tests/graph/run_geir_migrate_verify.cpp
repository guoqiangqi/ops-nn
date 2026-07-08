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
 * \file run_geir_migrate_verify.cpp
 * \brief ActsULQInputGrad 迁移后 GE IR (GEIR) 图模式通路真机验收 harness（迁移任务 Step 6）。
 *
 * 目标：在迁移后的 ops-nn 工程位置验证 GEIR 通路——用迁移后的 REG_OP proto 构造
 *      ge::op::ActsULQInputGrad 图节点，经 GE 编译（触发 REG_OP/InferShape/InferDataType）
 *      在 NPU 真机执行，输出与 torch/CPU golden 逐元素比对。
 *
 * 覆盖 4 组合法 dtype（TilingKey）× 2 组代表性 shape（均 <1e7 元素）：
 *   K1 fp16 + bool  -> fp16
 *   K2 fp16 + fp16  -> fp16
 *   K3 fp32 + bool  -> fp32
 *   K4 fp32 + fp32  -> fp32
 *   shapes: {2,3}(n=6)  {32,3,5,5}(n=2400)
 *
 * 公式（与 tests/assets/golden.py 的 torch 拼接一致）：
 *   signal = clamp_min_mask * clamp_max_mask   (掩码 cast 到 y_grad dtype，严格 {0,1})
 *   x_grad = y_grad * signal
 *   fp16：Ascend 硬件带符号饱和（输出 cast 回 fp16）；fp32：严格 IEEE。
 *
 * 精度容差（任务指定「双千双万」）：fp16 rtol/atol = 1e-3，fp32 rtol/atol = 1e-4。
 *
 * 运行环境：NPU / Real（GEInitialize + Session::RunGraph 真机执行，禁止 mock）。
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <ctime>
#include <random>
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

#include "fp16_util.h"
// 迁移后的算子原型（REG_OP(ActsULQInputGrad)），提供 op::ActsULQInputGrad 构图 builder。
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

static uint32_t DtypeSize(int dt)
{
    switch (dt) {
        case (int)DT_FLOAT: return 4;
        case (int)DT_FLOAT16: return 2;
        case (int)DT_BOOL: return 1;
        default: return 0;
    }
}

static void EncodeScalar(int dt, float v, uint8_t* dst)
{
    if (dt == (int)DT_FLOAT) {
        __builtin_memcpy(dst, &v, 4);
    } else if (dt == (int)DT_FLOAT16) {
        uint16_t h = FloatToHalf(v);
        __builtin_memcpy(dst, &h, 2);
    } else {  // DT_BOOL
        dst[0] = (v != 0.0f) ? 1 : 0;
    }
}

static float DecodeScalar(int dt, const uint8_t* src)
{
    if (dt == (int)DT_FLOAT) {
        float v;
        __builtin_memcpy(&v, src, 4);
        return v;
    } else if (dt == (int)DT_FLOAT16) {
        uint16_t h;
        __builtin_memcpy(&h, src, 2);
        return HalfToFloat(h);
    } else {  // DT_BOOL
        return src[0] ? 1.0f : 0.0f;
    }
}

static Tensor MakeTensor(const vector<int64_t>& shape, int dt, const vector<float>& hostVals)
{
    TensorDesc desc(Shape(shape), FORMAT_ND, (DataType)dt);
    desc.SetRealDimCnt(static_cast<int64_t>(shape.size()));
    uint32_t esz = DtypeSize(dt);
    size_t n = hostVals.size();
    vector<uint8_t> raw(n * esz);
    for (size_t i = 0; i < n; ++i) {
        EncodeScalar(dt, hostVals[i], raw.data() + i * esz);
    }
    return Tensor(desc, raw.data(), raw.size());
}

// CPU golden，一个元素（合法 fp16/fp32 输出通路），对齐 golden.py 语义。
static float GoldenElem(int yGradDt, float yGrad, float minMask, float maxMask)
{
    float signal = minMask * maxMask;
    float xGrad = yGrad * signal;
    if (yGradDt == (int)DT_FLOAT16) {
        uint16_t h = FloatToHalf(xGrad);  // fp16 硬件饱和 codec
        return HalfToFloat(h);
    }
    return xGrad;  // fp32 IEEE
}

struct CaseSpec {
    string cid;
    string key;         // K1..K4
    int ygDt;
    int mnDt;           // == mxDt
    int outDt;
    vector<int64_t> shape;
};

struct CaseResult {
    string cid;
    string key;
    string verdict;     // PASS / FAIL / ERROR
    int64_t n;
    int64_t mismatches;
    double maxAbsErr;
    double maxRelErr;
    double rtol;
    string note;
};

static void BuildGraph(const CaseSpec& sc,
                       const vector<float>& yg, const vector<float>& mn, const vector<float>& mx,
                       Graph& graph, std::vector<Tensor>& feeds)
{
    auto pYg = op::Data("y_grad_ph").set_attr_index(0);
    auto pMn = op::Data("clamp_min_mask_ph").set_attr_index(1);
    auto pMx = op::Data("clamp_max_mask_ph").set_attr_index(2);

    TensorDesc ygDesc(Shape(sc.shape), FORMAT_ND, (DataType)sc.ygDt);
    TensorDesc mnDesc(Shape(sc.shape), FORMAT_ND, (DataType)sc.mnDt);
    TensorDesc mxDesc(Shape(sc.shape), FORMAT_ND, (DataType)sc.mnDt);
    ygDesc.SetRealDimCnt((int64_t)sc.shape.size());
    mnDesc.SetRealDimCnt((int64_t)sc.shape.size());
    mxDesc.SetRealDimCnt((int64_t)sc.shape.size());
    pYg.update_input_desc_x(ygDesc);
    pYg.update_output_desc_y(ygDesc);
    pMn.update_input_desc_x(mnDesc);
    pMn.update_output_desc_y(mnDesc);
    pMx.update_input_desc_x(mxDesc);
    pMx.update_output_desc_y(mxDesc);

    auto node = op::ActsULQInputGrad("acts_ulq_input_grad_0");
    node.set_input_y_grad(pYg);
    node.set_input_clamp_min_mask(pMn);
    node.set_input_clamp_max_mask(pMx);
    node.update_input_desc_y_grad(ygDesc);
    node.update_input_desc_clamp_min_mask(mnDesc);
    node.update_input_desc_clamp_max_mask(mxDesc);
    TensorDesc outDesc(Shape(sc.shape), FORMAT_ND, (DataType)sc.outDt);
    node.update_output_desc_x_grad(outDesc);

    std::vector<Operator> inputs{pYg, pMn, pMx};
    std::vector<Operator> outputs{node};
    graph.SetInputs(inputs).SetOutputs(outputs);

    feeds.clear();
    feeds.push_back(MakeTensor(sc.shape, sc.ygDt, yg));
    feeds.push_back(MakeTensor(sc.shape, sc.mnDt, mn));
    feeds.push_back(MakeTensor(sc.shape, sc.mnDt, mx));
}

static CaseResult RunCase(const CaseSpec& sc, unsigned seed, FILE* logfp)
{
    CaseResult cr;
    cr.cid = sc.cid; cr.key = sc.key;
    cr.mismatches = 0; cr.maxAbsErr = 0; cr.maxRelErr = 0; cr.rtol = 0;

    auto emit = [&](const string& s) {
        printf("%s\n", s.c_str());
        if (logfp) { fprintf(logfp, "%s\n", s.c_str()); fflush(logfp); }
    };

    int64_t n = 1;
    for (int64_t d : sc.shape) n *= d;
    cr.n = n;

    // --- 输入生成 ---
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dv(-8.0f, 8.0f);
    std::bernoulli_distribution bm(0.5);
    vector<float> yg(n), mn(n), mx(n);
    for (int64_t i = 0; i < n; ++i) {
        yg[i] = dv(rng);
        mn[i] = bm(rng) ? 1.0f : 0.0f;
        mx[i] = bm(rng) ? 1.0f : 0.0f;
    }

    string shapeStr;
    for (size_t i = 0; i < sc.shape.size(); ++i) {
        shapeStr += (i ? "x" : "") + std::to_string(sc.shape[i]);
    }

    Graph graph((string("g_") + sc.cid).c_str());
    std::vector<Tensor> feeds;
    BuildGraph(sc, yg, mn, mx, graph, feeds);

    std::map<AscendString, AscendString> graphOpts;
    Session* session = new (std::nothrow) Session(graphOpts);
    if (session == nullptr) {
        cr.verdict = "ERROR"; cr.note = "create session failed";
        emit(cr.cid + " ERROR: create session failed");
        return cr;
    }
    uint32_t graphId = 0;
    Status ret = session->AddGraph(graphId, graph, graphOpts);
    if (ret != SUCCESS) {
        AscendString em = ge::GEGetErrorMsgV2();
        string msg = em.GetString() ? em.GetString() : "";
        delete session;
        cr.verdict = "FAIL";
        cr.note = "AddGraph ret=" + std::to_string(ret) + " " + msg;
        emit(cr.cid + " RESULT: FAIL [NPU/Real] AddGraph(compile: REG_OP/InferShape/InferDataType) ret=" +
             std::to_string(ret) + " " + msg);
        return cr;
    }
    emit(cr.cid + " [NPU/Real] " + sc.key + " shape=" + shapeStr + " n=" + std::to_string(n) +
         " ygDt=" + std::to_string(sc.ygDt) + " maskDt=" + std::to_string(sc.mnDt) +
         " (AddGraph OK: REG_OP + InferShape/InferDataType passed at compile)");

    std::vector<Tensor> outTensors;
    ret = session->RunGraph(graphId, feeds, outTensors);
    if (ret != SUCCESS) {
        AscendString em = ge::GEGetErrorMsgV2();
        string msg = em.GetString() ? em.GetString() : "";
        delete session;
        cr.verdict = "FAIL";
        cr.note = "RunGraph ret=" + std::to_string(ret) + " " + msg;
        emit(cr.cid + " RESULT: FAIL [NPU/Real] RunGraph ret=" + std::to_string(ret) + " " + msg);
        return cr;
    }
    if (outTensors.empty()) {
        delete session;
        cr.verdict = "FAIL"; cr.note = "no output tensor";
        emit(cr.cid + " RESULT: FAIL [NPU/Real] no output tensor");
        return cr;
    }

    // --- 输出 shape/dtype 校验（InferShape/InferDataType 结果） ---
    Tensor& ot = outTensors[0];
    int64_t outShapeSize = ot.GetTensorDesc().GetShape().GetShapeSize();
    int outTensorDt = (int)ot.GetTensorDesc().GetDataType();
    if (outShapeSize != n) {
        emit(cr.cid + " WARN: output ShapeSize=" + std::to_string(outShapeSize) +
             " != expected " + std::to_string(n));
    }

    // --- 逐元素 golden 比对 ---
    uint8_t* outData = ot.GetData();
    uint32_t oesz = DtypeSize(sc.outDt);
    double rtol, atol;
    if (sc.outDt == (int)DT_FLOAT16) { rtol = 1e-3; atol = 1e-3; }   // 双千
    else { rtol = 1e-4; atol = 1e-4; }                              // 双万
    cr.rtol = rtol;

    int64_t mismatches = 0;
    double maxAbsErr = 0.0, maxRelErr = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        float ygRef = (sc.ygDt == (int)DT_FLOAT16) ? HalfToFloat(FloatToHalf(yg[i])) : yg[i];
        float gold = GoldenElem(sc.outDt, ygRef, mn[i], mx[i]);
        float act = DecodeScalar(sc.outDt, outData + i * oesz);
        if (std::isnan(gold) && std::isnan(act)) continue;
        double absErr = std::fabs((double)act - (double)gold);
        double denom = std::fabs((double)gold) + 1e-12;
        double relErr = absErr / denom;
        if (!std::isnan(absErr) && absErr > maxAbsErr) maxAbsErr = absErr;
        if (!std::isnan(relErr) && relErr > maxRelErr) maxRelErr = relErr;
        bool bad;
        if (std::isnan(gold) || std::isnan(act)) {
            bad = !(std::isnan(gold) && std::isnan(act));
        } else if (std::isinf(gold) || std::isinf(act)) {
            bad = !(gold == act);
        } else {
            bad = absErr > atol + rtol * std::fabs((double)gold);
        }
        if (bad) {
            if (mismatches < 5) {
                char buf[256];
                snprintf(buf, sizeof(buf),
                         "  mismatch[%lld] yg=%.6g mn=%.0f mx=%.0f gold=%.6g act=%.6g absErr=%.3e",
                         (long long)i, ygRef, mn[i], mx[i], gold, act, absErr);
                emit(buf);
            }
            mismatches++;
        }
    }
    delete session;

    cr.mismatches = mismatches;
    cr.maxAbsErr = maxAbsErr;
    cr.maxRelErr = maxRelErr;
    char sbuf[320];
    snprintf(sbuf, sizeof(sbuf),
             "%s %s outDt=%d outShapeSize=%lld n=%lld mismatches=%lld maxAbsErr=%.3e maxRelErr=%.3e rtol=%.3e",
             cr.cid.c_str(), sc.key.c_str(), outTensorDt, (long long)outShapeSize,
             (long long)n, (long long)mismatches, maxAbsErr, maxRelErr, rtol);
    emit(sbuf);
    if (mismatches == 0) {
        cr.verdict = "PASS";
        emit(cr.cid + " RESULT: PASS [NPU/Real]");
    } else {
        cr.verdict = "FAIL";
        emit(cr.cid + " RESULT: FAIL [NPU/Real]");
    }
    return cr;
}

static string JsonEscape(const string& s)
{
    string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

int main(int argc, char* argv[])
{
    const char* logPath = (argc > 1) ? argv[1] : "./results/geir_migrate_verify.log";
    const char* jsonPath = (argc > 2) ? argv[2] : "./results/geir_migrate_verify_result.json";
    FILE* logfp = fopen(logPath, "w");

    auto emit = [&](const string& s) {
        printf("%s\n", s.c_str());
        if (logfp) { fprintf(logfp, "%s\n", s.c_str()); fflush(logfp); }
    };

    // --- 4 dtype 组 × 2 代表性 shape = 8 用例 ---
    vector<CaseSpec> cases = {
        {"K1_2x3",       "K1", (int)DT_FLOAT16, (int)DT_BOOL,    (int)DT_FLOAT16, {2, 3}},
        {"K1_32x3x5x5",  "K1", (int)DT_FLOAT16, (int)DT_BOOL,    (int)DT_FLOAT16, {32, 3, 5, 5}},
        {"K2_2x3",       "K2", (int)DT_FLOAT16, (int)DT_FLOAT16, (int)DT_FLOAT16, {2, 3}},
        {"K2_32x3x5x5",  "K2", (int)DT_FLOAT16, (int)DT_FLOAT16, (int)DT_FLOAT16, {32, 3, 5, 5}},
        {"K3_2x3",       "K3", (int)DT_FLOAT,   (int)DT_BOOL,    (int)DT_FLOAT,   {2, 3}},
        {"K3_32x3x5x5",  "K3", (int)DT_FLOAT,   (int)DT_BOOL,    (int)DT_FLOAT,   {32, 3, 5, 5}},
        {"K4_2x3",       "K4", (int)DT_FLOAT,   (int)DT_FLOAT,   (int)DT_FLOAT,   {2, 3}},
        {"K4_32x3x5x5",  "K4", (int)DT_FLOAT,   (int)DT_FLOAT,   (int)DT_FLOAT,   {32, 3, 5, 5}},
    };

    emit(GetTime() + " [XIR] ActsULQInputGrad MIGRATION GEIR real-NPU verify start (ops-nn location)");
    emit("proto: op_graph/acts_ulq_input_grad_proto.h  vendor: acts_ulq_input_grad_custom");
    emit("tolerance: fp16 rtol/atol=1e-3 (双千), fp32 rtol/atol=1e-4 (双万)");
    emit("cases: 4 dtype groups (K1..K4) x 2 shapes {2,3}/{32,3,5,5}");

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

    std::vector<CaseResult> results;
    unsigned seed = 12345;
    int pass = 0, fail = 0;
    for (const auto& sc : cases) {
        CaseResult cr = RunCase(sc, seed++, logfp);
        if (cr.verdict == "PASS") pass++;
        else fail++;
        results.push_back(cr);
    }

    // ---- JSON ----
    FILE* jf = fopen(jsonPath, "w");
    if (jf) {
        fprintf(jf, "{\n");
        fprintf(jf, "  \"operator\": \"ActsULQInputGrad\",\n");
        fprintf(jf, "  \"stage\": \"migration-step6-geir\",\n");
        fprintf(jf, "  \"mode\": \"graph(GE-IR)\",\n");
        fprintf(jf, "  \"run_environment\": \"NPU/Real\",\n");
        fprintf(jf, "  \"proto\": \"op_graph/acts_ulq_input_grad_proto.h\",\n");
        fprintf(jf, "  \"total\": %d,\n", (int)results.size());
        fprintf(jf, "  \"pass\": %d,\n", pass);
        fprintf(jf, "  \"fail\": %d,\n", fail);
        fprintf(jf, "  \"cases\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const CaseResult& c = results[i];
            fprintf(jf,
                "    {\"cid\": \"%s\", \"key\": \"%s\", \"verdict\": \"%s\", \"n\": %lld, "
                "\"mismatches\": %lld, \"maxAbsErr\": %.6e, \"maxRelErr\": %.6e, \"rtol\": %.6e, \"note\": \"%s\"}%s\n",
                c.cid.c_str(), c.key.c_str(), c.verdict.c_str(), (long long)c.n,
                (long long)c.mismatches, c.maxAbsErr, c.maxRelErr, c.rtol,
                JsonEscape(c.note).c_str(), (i + 1 < results.size()) ? "," : "");
        }
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
    }

    emit("========================================");
    char sum[512];
    snprintf(sum, sizeof(sum),
        "SUMMARY [NPU/Real]: total=%d pass=%d fail=%d", (int)results.size(), pass, fail);
    emit(sum);
    emit(string("JSON result: ") + jsonPath);
    bool overall = (fail == 0);
    emit(overall ? "OVERALL: PASS" : "OVERALL: FAIL");
    emit("========================================");

    ge::GEFinalize();
    if (logfp) fclose(logfp);
    return overall ? SUCCESS : FAILED;
}
