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
 * \file test_geir_lp_norm_reduce_dyn.cpp
 * \brief probe_geir_dyn Part 2 —— GEIR 动态图 InferShape/InferDataType 显式看护
 *
 * 与 Part 1（TTK geir -c/-d 双腿，只回传输出字节流）互补：本程序直接断言
 * RunGraph 返回的 output TensorDesc 的 shape/dtype（TTK 通路不做显式 rank/dims 校验）。
 *
 * 用法（每场景独立进程 —— GEInitialize 单次约束，ttk-devops 踩坑 14）:
 *   ./test_geir_lp_norm_reduce_dyn <mode> <scenario_id> [output_bin]
 *     mode: const | dynamic   （const=静态 desc 构图；dynamic=desc 全 -1 + ge.compile_dynamic_mode=1）
 *     scenario_id: 0-7
 *     output_bin: 可选，输出张量原始字节落盘路径（供 const/dynamic 逐字节一致性比对）
 *
 * 8 场景与 cases/probe_geir_dyn_lp_norm_reduce.csv 一一对应:
 *   s0 [2,3]  axes={}  keepdim=false -> []      (axes 空→全轴, 0 维标量)
 *   s1 [2,3]  axes={}  keepdim=true  -> [1,1]   (keepdim 语义)
 *   s2 [2,3]  axes=[-1] keepdim=false -> [2]    (负轴归一 -1+rank)
 *   s3 [2,3]  axes=[-1] keepdim=true  -> [2,1]  (负轴归一 + keepdim)
 *   s4 [2,3]  axes=[1]  keepdim=false -> [2]    (正轴, 与 s2 等价性对照)
 *   s5 [2,3]  axes=[1]  keepdim=true  -> [2,1]  (正轴 + keepdim)
 *   s6 [2,3,4] axes=[0] keepdim=true  -> [1,3,4](3D 非尾轴归约)
 *   s7 [2,3,4] axes={}  keepdim=false -> []     (3D 全轴 -> 0 维)
 *
 * PASS 判定（6 项全过，对齐 ttk-devops geir-testing-guide）:
 *   1) GEInitialize 成功  2) AddGraph 成功  3) RunGraph 成功
 *   4) 输出数量 == 1      5) 输出 dtype == DT_FLOAT16（InferDataType: y.dtype=x.dtype）
 *   6) 输出 shape == 期望（InferShape: axes 空→全轴/负轴归一/keepdim 语义）
 *   另加精度: FP16 atol=rtol=1e-3 vs host golden（fp32 累加 + RNT cast 回 fp16）
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <math.h>
#include <string>
#include <vector>

#include "graph.h"
#include "graph/operator_reg.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"

// Data 算子内联注册（TTK geir 模板同款，避免依赖 deprecated 的 array_ops.h）
namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

#include "../../../op_graph/lp_norm_reduce_proto.h" // 主线 REG_OP(LpNormReduce)，单一事实源

#define FAILED 1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

// ==================== FP16 转换（IEEE 754 round-to-nearest-even，无外部依赖） ====================
static uint16_t Fp32ToFp16Bits(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) { // NaN/Inf
        return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
    }
    if (exp >= 0x1F) { // overflow -> inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) { // subnormal or zero
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        man |= 0x800000u; // implicit 1
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t sub = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u))) {
            sub += 1u;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        h += 1u; // RNE 进位（可能进位到 exp，IEEE 定义下自然溢出为 inf）
    }
    return h;
}

static float Fp16BitsToFp32(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else { // subnormal
            uint32_t m = man;
            int32_t e = -1;
            while (!(m & 0x400u)) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(127 - 15 + e + 1) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        out = sign | 0x7F800000u | (man << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

// ==================== 场景表（与 cases/probe_geir_dyn_lp_norm_reduce.csv 一致） ====================
struct Scenario {
    const char* name;
    vector<int64_t> xShape;
    vector<int64_t> axes; // 空 = 不设置（走 REG_OP 默认 {}，与 TTK CSV 行为一致）
    bool keepdim;
    vector<int64_t> expectShape; // InferShape 期望输出
    const char* rule;            // 看护的推导规则
};

static const Scenario kScenarios[] = {
    {"axes_empty_keep0_2d", {2, 3}, {}, false, {}, "axes空->全轴,keepdim=false->0维标量"},
    {"axes_empty_keep1_2d", {2, 3}, {}, true, {1, 1}, "axes空->全轴,keepdim=true->全维保留1"},
    {"axes_neg1_keep0_2d", {2, 3}, {-1}, false, {2}, "负轴归一-1+rank=1,归约维删除"},
    {"axes_neg1_keep1_2d", {2, 3}, {-1}, true, {2, 1}, "负轴归一+keepdim保留为1"},
    {"axes_pos1_keep0_2d", {2, 3}, {1}, false, {2}, "正轴[1]等价[-1](负轴归一对照)"},
    {"axes_pos1_keep1_2d", {2, 3}, {1}, true, {2, 1}, "正轴+keepdim,等价[-1]+keepdim"},
    {"axes0_keep1_3d", {2, 3, 4}, {0}, true, {1, 3, 4}, "3D非尾轴[0]归约,keepdim保留"},
    {"axes_empty_keep0_3d", {2, 3, 4}, {}, false, {}, "3D全轴归约->0维标量"},
};
static const int kScenarioCount = static_cast<int>(sizeof(kScenarios) / sizeof(kScenarios[0]));

static string ShapeToString(const vector<int64_t>& v)
{
    string s = "[";
    for (size_t i = 0; i < v.size(); i++) {
        s += std::to_string(v[i]);
        if (i + 1 < v.size()) {
            s += ",";
        }
    }
    return s + "]";
}

// ==================== host golden：y = sum(|x|^p)，fp32 域累加（spec accumulator_dtype） ====================
// 逐元素 golden（返回与输出元素一一对应的 fp32 数组，最终由调用方按 fp16 容差比对）
static vector<float> ComputeGoldenPerElement(const vector<float>& xf, const vector<int64_t>& xShape,
                                             const vector<int64_t>& rawAxes, int64_t p, bool keepdim)
{
    const int64_t rank = static_cast<int64_t>(xShape.size());
    vector<int64_t> normAxes;
    if (rawAxes.empty()) {
        for (int64_t i = 0; i < rank; i++) {
            normAxes.push_back(i);
        }
    } else {
        for (int64_t a : rawAxes) {
            const int64_t n = (a < 0) ? (a + rank) : a;
            bool dup = false;
            for (int64_t e : normAxes) {
                if (e == n) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                normAxes.push_back(n);
            }
        }
    }
    // 输出行主序 shape 与坐标映射（keepdim=false 删除归约维；true 保留为 1）。
    // 坐标映射（修复版）：归约维在输出中的坐标恒为 0（keepdim=true 占位维），
    // 保留维坐标 = 该输入维的当前索引；keepdim=false 时输出维 = 保留维紧凑排列。
    vector<int64_t> outShape;
    vector<size_t> outDimToInDim; // 每个输出维对应的输入维下标
    vector<bool> outDimIsReduce;  // 该输出维是否为归约占位维（keepdim=true）
    for (int64_t i = 0; i < rank; i++) {
        bool isReduce = false;
        for (int64_t a : normAxes) {
            if (a == i) {
                isReduce = true;
                break;
            }
        }
        if (isReduce) {
            if (keepdim) {
                outShape.push_back(1);
                outDimToInDim.push_back(static_cast<size_t>(i));
                outDimIsReduce.push_back(true);
            }
        } else {
            outShape.push_back(xShape[static_cast<size_t>(i)]);
            outDimToInDim.push_back(static_cast<size_t>(i));
            outDimIsReduce.push_back(false);
        }
    }
    vector<int64_t> outStrides;
    int64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(outShape.size()) - 1; i >= 0; i--) {
        outStrides.insert(outStrides.begin(), stride);
        stride *= outShape[static_cast<size_t>(i)];
    }
    vector<float> acc(static_cast<size_t>(stride), 0.0f);
    vector<int64_t> idx(static_cast<size_t>(rank), 0);
    for (size_t linear = 0; linear < xf.size(); linear++) {
        int64_t outIdx = 0;
        for (size_t d = 0; d < outStrides.size(); d++) {
            const int64_t coord = outDimIsReduce[d] ? 0 : idx[outDimToInDim[d]];
            outIdx += coord * outStrides[d];
        }
        acc[static_cast<size_t>(outIdx)] += powf(fabsf(xf[linear]), static_cast<float>(p));
        for (int64_t d = rank - 1; d >= 0; d--) {
            idx[static_cast<size_t>(d)] += 1;
            if (idx[static_cast<size_t>(d)] < xShape[static_cast<size_t>(d)]) {
                break;
            }
            idx[static_cast<size_t>(d)] = 0;
        }
    }
    return acc;
}

// ==================== 主流程 ====================
int main(int argc, char* argv[])
{
    if (argc < 3) {
        fprintf(stderr, "[PROBE-GEIR] usage: %s <const|dynamic> <scenario_id 0-%d> [output_bin]\n", argv[0],
                kScenarioCount - 1);
        return FAILED;
    }
    const string mode = argv[1];
    if (mode != "const" && mode != "dynamic") {
        fprintf(stderr, "[PROBE-GEIR] invalid mode: %s (expect const|dynamic)\n", mode.c_str());
        return FAILED;
    }
    const bool isDynamic = (mode == "dynamic");
    const int scenarioId = atoi(argv[2]);
    if (scenarioId < 0 || scenarioId >= kScenarioCount) {
        fprintf(stderr, "[PROBE-GEIR] invalid scenario_id: %d\n", scenarioId);
        return FAILED;
    }
    const char* outBin = (argc >= 4) ? argv[3] : nullptr;
    const Scenario& sc = kScenarios[scenarioId];
    const int64_t p = 2; // P2（TemplateNum=2，平方和路径），任务指定
    const float epsilon = 1.0e-12f;

    // ---- 输入数据：确定性 pattern（fp16 域内可精确表示的 0.25 步进） ----
    size_t total = 1;
    for (int64_t d : sc.xShape) {
        total *= static_cast<size_t>(d);
    }
    vector<uint16_t> xHalf(total);
    vector<float> xF32(total);
    for (size_t i = 0; i < total; i++) {
        const float v = static_cast<float>(static_cast<int64_t>((i * 37 + 11) % 17) - 8) * 0.25f;
        xHalf[i] = Fp32ToFp16Bits(v);
        xF32[i] = Fp16BitsToFp32(xHalf[i]);
    }

    printf("[PROBE-GEIR] scenario=%d name=%s mode=%s x=%s axes=%s keepdim=%s expect_y=%s rule=%s\n", scenarioId,
           sc.name, mode.c_str(), ShapeToString(sc.xShape).c_str(), ShapeToString(sc.axes).c_str(),
           sc.keepdim ? "true" : "false", ShapeToString(sc.expectShape).c_str(), sc.rule);

    // ---- GEInitialize（全局选项对齐 TTK geir 模板） ----
    map<AscendString, AscendString> globalOptions;
    globalOptions["ge.exec.deviceId"] = "0";
    globalOptions["ge.graphRunMode"] = "1";
    if (GEInitialize(globalOptions) != SUCCESS) {
        printf("[PROBE-GEIR] result=FAIL stage=GEInitialize\n");
        return FAILED;
    }

    // ---- 构图 ----
    Graph graph("lp_norm_reduce_geir_dyn");
    // desc shape：const=具体；dynamic=全 -1（ori_shape 同步 -1，对齐 TTK graph_builder：
    // 算子 InferShape 的 GetInputShape 读 origin shape，编译期应看到未知维度）
    vector<int64_t> inDescShape = isDynamic ? vector<int64_t>(sc.xShape.size(), -1) : sc.xShape;

    auto dataNode = op::Data("placeholder0").set_attr_index(0);
    TensorDesc inDesc(ge::Shape(inDescShape), FORMAT_ND, DT_FLOAT16);
    inDesc.SetOriginFormat(FORMAT_ND);
    inDesc.SetOriginShape(ge::Shape(inDescShape));
    dataNode.update_input_desc_x(inDesc);
    dataNode.update_output_desc_y(inDesc);
    graph.AddOp(dataNode);

    // 输入 Tensor（喂给 RunGraph 的实际数据）：desc 用具体 shape（对齐 TTK LoadInputFromFile）
    TensorDesc tensorDesc(ge::Shape(sc.xShape), FORMAT_ND, DT_FLOAT16);
    Tensor inTensor(tensorDesc, reinterpret_cast<uint8_t*>(xHalf.data()),
                    static_cast<uint32_t>(total * sizeof(uint16_t)));

    auto opNode = op::LpNormReduce("lpNormReduce1");
    opNode.set_input_x(dataNode);
    opNode.set_attr_p(p);
    if (!sc.axes.empty()) {
        opNode.set_attr_axes(sc.axes); // axes 空 -> 走 REG_OP 默认 {}（与 TTK CSV 行为一致）
    }
    opNode.set_attr_keepdim(sc.keepdim);
    opNode.set_attr_epsilon(epsilon);
    // 输出 desc：const=具体期望；dynamic=期望 rank 的 -1 序列（rank0 -> 空 shape）
    vector<int64_t> outDescShape;
    if (isDynamic) {
        outDescShape.assign(sc.expectShape.size(), -1);
    } else {
        outDescShape = sc.expectShape;
    }
    TensorDesc outDesc(ge::Shape(outDescShape), FORMAT_ND, DT_FLOAT16);
    outDesc.SetOriginFormat(FORMAT_ND);
    outDesc.SetOriginShape(ge::Shape(outDescShape));
    opNode.update_output_desc_y(outDesc);

    graph.SetInputs({dataNode}).SetOutputs({opNode});

    // ---- Session（动态腿加 ge.compile_dynamic_mode=1，对齐 TTK graph_builder build_options） ----
    map<AscendString, AscendString> buildOptions;
    buildOptions["ge.exec.deviceId"] = "0";
    buildOptions["ge.jit_compile"] = "1";
    if (isDynamic) {
        buildOptions["ge.compile_dynamic_mode"] = "1";
    }
    Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("[PROBE-GEIR] result=FAIL stage=NewSession\n");
        GEFinalize();
        return FAILED;
    }
    const uint32_t graphId = 0;
    if (session->AddGraph(graphId, graph) != SUCCESS) {
        AscendString err = GEGetErrorMsgV2();
        printf("[PROBE-GEIR] result=FAIL stage=AddGraph error=%s\n", err.GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }

    vector<ge::Tensor> outputs;
    if (session->RunGraph(graphId, {inTensor}, outputs) != SUCCESS) {
        AscendString err = GEGetErrorMsgV2();
        printf("[PROBE-GEIR] result=FAIL stage=RunGraph error=%s\n", err.GetString());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("[PROBE-GEIR] RunGraph success, output count=%zu\n", outputs.size());

    // ---- 校验 4: 输出数量 ----
    bool ok = (outputs.size() == 1);
    if (!ok) {
        printf("[PROBE-GEIR] result=FAIL check=output_count expect=1 actual=%zu\n", outputs.size());
    }

    const char* dtypeStr = "n/a";
    string dtypeHolder;
    string shapeStr = "n/a";
    string precStr = "n/a";
    if (ok) {
        const ge::Tensor& y = outputs[0];
        // ---- 校验 5: InferDataType（y.dtype == x.dtype == DT_FLOAT16） ----
        const DataType outDtype = y.GetTensorDesc().GetDataType();
        if (outDtype == DT_FLOAT16) {
            dtypeStr = "DT_FLOAT16";
        } else {
            dtypeHolder = "UNEXPECTED(" + std::to_string(static_cast<int>(outDtype)) + ")";
            dtypeStr = dtypeHolder.c_str();
        }
        // ---- 校验 6: InferShape（shape == 期望，含 rank） ----
        const ge::Shape outShape = y.GetTensorDesc().GetShape();
        vector<int64_t> actual(outShape.GetDimNum());
        for (size_t i = 0; i < actual.size(); i++) {
            actual[i] = outShape.GetDim(i);
        }
        shapeStr = ShapeToString(actual);
        const bool dtypeOk = (outDtype == DT_FLOAT16);
        const bool shapeOk = (actual == sc.expectShape);
        // ---- 精度：FP16 atol/rtol 1e-3 vs host golden ----
        bool precOk = false;
        double maxAbsErr = -1.0;
        size_t matched = 0;
        size_t expectNum = 1;
        for (int64_t d : sc.expectShape) {
            expectNum *= static_cast<size_t>(d);
        }
        const size_t gotBytes = y.GetSize();
        const uint16_t* yHalf = reinterpret_cast<const uint16_t*>(y.GetData());
        if (!dtypeOk || !shapeOk) {
            printf("[PROBE-GEIR] result=FAIL check=%s dtype=%s(expect DT_FLOAT16) shape=%s(expect %s)\n",
                   dtypeOk ? "InferShape" : "InferDataType", dtypeStr, shapeStr.c_str(),
                   ShapeToString(sc.expectShape).c_str());
        } else if (gotBytes != expectNum * sizeof(uint16_t) || yHalf == nullptr) {
            printf("[PROBE-GEIR] result=FAIL check=output_bytes expect=%zu actual=%zu\n", expectNum * sizeof(uint16_t),
                   gotBytes);
        } else {
            const vector<float> golden = ComputeGoldenPerElement(xF32, sc.xShape, sc.axes, p, sc.keepdim);
            const float atol = 1e-3f;
            const float rtol = 1e-3f;
            for (size_t i = 0; i < expectNum; i++) {
                const float out = Fp16BitsToFp32(yHalf[i]);
                const float gold = golden[i];
                const float err = fabsf(out - gold);
                if (err > maxAbsErr) {
                    maxAbsErr = err;
                }
                if (err <= atol + rtol * fabsf(gold)) {
                    matched++;
                }
            }
            precOk = (matched == expectNum);
            char buf[256];
            snprintf(buf, sizeof(buf), "matched=%zu/%zu max_abs_err=%.6f (atol=rtol=1e-3)", matched, expectNum,
                     maxAbsErr);
            precStr = buf;
            if (!precOk) {
                printf("[PROBE-GEIR] result=FAIL check=precision %s\n", precStr.c_str());
            }
        }
        ok = dtypeOk && shapeOk && precOk;

        // ---- 输出字节落盘（const/dynamic 逐字节一致性比对用） ----
        if (outBin != nullptr && yHalf != nullptr && gotBytes > 0) {
            std::ofstream f(outBin, std::ios::binary);
            f.write(reinterpret_cast<const char*>(yHalf), static_cast<std::streamsize>(gotBytes));
        }
    }

    if (ok) {
        printf("[PROBE-GEIR] out_dtype=%s out_shape=%s precision %s\n", dtypeStr, shapeStr.c_str(), precStr.c_str());
        printf("[PROBE-GEIR] result=PASS scenario=%d mode=%s\n", scenarioId, mode.c_str());
    }

    delete session;
    GEFinalize();
    return ok ? SUCCESS : FAILED;
}
