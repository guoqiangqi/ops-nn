/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/**
 * @file run_benchmark.cpp
 * @brief DynamicAUGRUGrad NPU标杆执行器：读取CPU标杆生成的*.inputs.bin，
 * 构图执行并全量比对*.golden.bin（7个输出逐元素）。
 *
 * 用法：./run_benchmark <case_dir> [case_name_prefix]
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../../op_graph/dynamic_augru_grad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;

namespace {

constexpr uint32_t MAGIC = 0x41554752U;

struct FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;    // 0=fp32, 1=fp16
    uint32_t reserved;
    int64_t T, B, I, H;
    int64_t zrh;
    int64_t hasSeqLen;
};

bool ReadFileAll(const std::string& path, std::vector<uint8_t>& buf)
{
    FILE* fp = fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    buf.resize(static_cast<size_t>(sz));
    size_t rd = fread(buf.data(), 1, buf.size(), fp);
    fclose(fp);
    return rd == buf.size();
}

uint16_t FloatToHalfBits(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFU;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float HalfBitsToFloat(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x3FFU;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int32_t e = 127 - 15 + 1;
            while ((mant & 0x400U) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFU;
            bits = sign | (static_cast<uint32_t>(e) << 23) | (mant << 13);
        }
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

struct CaseResult {
    std::string name;
    int64_t totalDiff = 0;
    int64_t totalElems = 0;
    bool ok = false;
};

CaseResult RunOneCase(const std::string& dir, const std::string& name, double rtol, double atol)
{
    CaseResult res;
    res.name = name;

    std::vector<uint8_t> inBuf;
    if (!ReadFileAll(dir + "/" + name + ".inputs.bin", inBuf)) {
        printf("[ERROR] read inputs of %s failed\n", name.c_str());
        return res;
    }
    std::vector<uint8_t> goldBuf;
    if (!ReadFileAll(dir + "/" + name + ".golden.bin", goldBuf)) {
        printf("[ERROR] read golden of %s failed\n", name.c_str());
        return res;
    }
    if (inBuf.size() < sizeof(FileHeader) || goldBuf.size() < sizeof(FileHeader)) {
        return res;
    }
    FileHeader hdr;
    memcpy(&hdr, inBuf.data(), sizeof(hdr));
    FileHeader ghdr;
    memcpy(&ghdr, goldBuf.data(), sizeof(ghdr));
    if (hdr.magic != MAGIC || ghdr.magic != MAGIC) {
        printf("[ERROR] bad magic in %s\n", name.c_str());
        return res;
    }

    const int64_t T = hdr.T, B = hdr.B, I = hdr.I, H = hdr.H;
    const int64_t threeH = 3 * H;
    const bool isHalf = (hdr.dtype == 1U);
    const DataType dtype = isHalf ? DT_FLOAT16 : DT_FLOAT;
    const uint32_t elemSize = isHalf ? 2U : 4U;

    // 解析输入（顺序与gen_cases写入一致）
    const uint8_t* p = inBuf.data() + sizeof(FileHeader);
    size_t remain = inBuf.size() - sizeof(FileHeader);
    auto take = [&](size_t bytes) {
        const uint8_t* q = p;
        if (bytes > remain) {
            remain = 0;
            p = inBuf.data() + inBuf.size();
            return q;
        }
        p += bytes;
        remain -= bytes;
        return q;
    };
    const size_t tbh = static_cast<size_t>(T * B * H);
    const size_t tbi = static_cast<size_t>(T * B * I);
    const size_t bh = static_cast<size_t>(B * H);
    const size_t ih = static_cast<size_t>(I * threeH);
    const size_t hh = static_cast<size_t>(H * threeH);
    const uint8_t* xD = take(tbi * elemSize);
    const uint8_t* wiD = take(ih * elemSize);
    const uint8_t* whD = take(hh * elemSize);
    const uint8_t* attD = take(tbh * elemSize);
    const uint8_t* yD = take(tbh * elemSize);
    const uint8_t* initHD = take(bh * elemSize);
    const uint8_t* hD = take(tbh * elemSize);
    const uint8_t* dyD = take(tbh * elemSize);
    const uint8_t* dhD = take(bh * elemSize);
    const uint8_t* upD = take(tbh * elemSize);
    const uint8_t* uaD = take(tbh * elemSize);
    const uint8_t* rsD = take(tbh * elemSize);
    const uint8_t* ngD = take(tbh * elemSize);
    const uint8_t* hnD = take(tbh * elemSize);
    const uint8_t* seqD = (hdr.hasSeqLen == 1) ? take(static_cast<size_t>(B) * 4U) : nullptr;

    // 构图
    Graph graph("augru_grad_bench");
    std::vector<ge::Tensor> inputs;
    auto makeInput = [&](const char* n, const std::vector<int64_t>& shape, const uint8_t* data) {
        auto node = op::Data(n);
        TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
        desc.SetRealDimCnt(shape.size());
        size_t elemNum = 1;
        for (auto d : shape) {
            elemNum *= static_cast<size_t>(d);
        }
        Tensor t(desc, const_cast<uint8_t*>(data), elemNum * elemSize);
        node.update_input_desc_x(t.GetTensorDesc());
        node.update_output_desc_y(t.GetTensorDesc());
        graph.AddOp(node);
        inputs.push_back(t);
        return node;
    };
    auto xNode = makeInput("x", {T, B, I}, xD);
    auto wiNode = makeInput("wi", {I, threeH}, wiD);
    auto whNode = makeInput("wh", {H, threeH}, whD);
    auto attNode = makeInput("att", {T, B, H}, attD);
    auto yNode = makeInput("y", {T, B, H}, yD);
    auto initHNode = makeInput("init_h", {B, H}, initHD);
    auto hNode = makeInput("h", {T, B, H}, hD);
    auto dyNode = makeInput("dy", {T, B, H}, dyD);
    auto dhNode = makeInput("dh", {B, H}, dhD);
    auto upNode = makeInput("update", {T, B, H}, upD);
    auto uaNode = makeInput("update_att", {T, B, H}, uaD);
    auto rsNode = makeInput("reset", {T, B, H}, rsD);
    auto ngNode = makeInput("new", {T, B, H}, ngD);
    auto hnNode = makeInput("hidden_new", {T, B, H}, hnD);

    auto op1 = op::DynamicAUGRUGrad("augru_grad_op");
    op1.set_input_x(xNode);
    op1.set_input_weight_input(wiNode);
    op1.set_input_weight_hidden(whNode);
    op1.set_input_weight_att(attNode);
    op1.set_input_y(yNode);
    op1.set_input_init_h(initHNode);
    op1.set_input_h(hNode);
    op1.set_input_dy(dyNode);
    op1.set_input_dh(dhNode);
    op1.set_input_update(upNode);
    op1.set_input_update_att(uaNode);
    op1.set_input_reset(rsNode);
    op1.set_input_new(ngNode);
    op1.set_input_hidden_new(hnNode);
    std::vector<op::Data> inNodes = {xNode, wiNode, whNode, attNode, yNode, initHNode, hNode, dyNode, dhNode,
                                     upNode, uaNode, rsNode, ngNode, hnNode};
    if (seqD != nullptr) {
        auto seqNode = op::Data("seq_length");
        TensorDesc desc(ge::Shape({B}), FORMAT_ND, DT_INT32);
        desc.SetRealDimCnt(1);
        Tensor t(desc, const_cast<uint8_t*>(seqD), static_cast<size_t>(B) * 4U);
        seqNode.update_input_desc_x(t.GetTensorDesc());
        seqNode.update_output_desc_y(t.GetTensorDesc());
        graph.AddOp(seqNode);
        inputs.push_back(t);
        op1.set_input_seq_length(seqNode);
        inNodes.push_back(seqNode);
    }
    // mask占位：不接（可选输入缺省）

    TensorDesc dwiD(ge::Shape({I, threeH}), FORMAT_ND, dtype);
    TensorDesc dwhD(ge::Shape({H, threeH}), FORMAT_ND, dtype);
    TensorDesc dbD(ge::Shape({threeH}), FORMAT_ND, dtype);
    TensorDesc dxD(ge::Shape({T, B, I}), FORMAT_ND, dtype);
    TensorDesc dhpD(ge::Shape({B, H}), FORMAT_ND, dtype);
    TensorDesc dwaD(ge::Shape({T, B}), FORMAT_ND, dtype);
    op1.update_output_desc_dw_input(dwiD);
    op1.update_output_desc_dw_hidden(dwhD);
    op1.update_output_desc_db_input(dbD);
    op1.update_output_desc_db_hidden(dbD);
    op1.update_output_desc_dx(dxD);
    op1.update_output_desc_dh_prev(dhpD);
    op1.update_output_desc_dw_att(dwaD);
    op1.set_attr_direction("UNIDIRECTIONAL");
    op1.set_attr_cell_depth(1);
    op1.set_attr_keep_prob(-1.0);
    op1.set_attr_cell_clip(-1.0);
    op1.set_attr_num_proj(0);
    op1.set_attr_time_major(true);
    op1.set_attr_gate_order(hdr.zrh == 1 ? "zrh" : "rzh");
    op1.set_attr_reset_after(true);

    std::vector<Operator> graphInputs;
    for (auto& n : inNodes) {
        graphInputs.push_back(n);
    }
    graph.SetInputs(graphInputs).SetOutputs({op1});

    std::map<AscendString, AscendString> buildOptions = {};
    ge::Session* session = new Session(buildOptions);
    if (session == nullptr) {
        return res;
    }
    uint32_t graphId = 0;
    if (session->AddGraph(graphId, graph, buildOptions) != SUCCESS) {
        printf("[%s] AddGraph failed\n", name.c_str());
        delete session;
        return res;
    }
    std::vector<ge::Tensor> outputs;
    // 首跑+10轮计时（端到端，含host开销；kernel纯时间需msprof）
    auto t0 = std::chrono::high_resolution_clock::now();
    if (session->RunGraph(graphId, inputs, outputs) != SUCCESS) {
        printf("[%s] RunGraph failed\n", name.c_str());
        ge::AscendString errMsg = ge::GEGetErrorMsgV2();
        printf("  err: %s\n", std::string(errMsg.GetString()).c_str());
        delete session;
        return res;
    }
    {
        constexpr int32_t iters = 10;
        auto ta = std::chrono::high_resolution_clock::now();
        for (int32_t i = 0; i < iters; i++) {
            std::vector<ge::Tensor> tmpOut;
            (void)session->RunGraph(graphId, inputs, tmpOut);
        }
        auto tb = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(tb - ta).count() / iters;
        printf("  [%s] perf: %.3f ms/graph (end-to-end avg of %d)\n", name.c_str(), ms, iters);
    }
    delete session;
    if (outputs.size() != 7) {
        printf("[%s] output num=%zu\n", name.c_str(), outputs.size());
        return res;
    }

    // golden解析与比对（golden落盘已按dtype）
    const uint8_t* g = goldBuf.data() + sizeof(FileHeader);
    const char* names[7] = {"dw_input", "dw_hidden", "db_input", "db_hidden", "dx", "dh_prev", "dw_att"};
    const size_t outSizes[7] = {ih, hh, static_cast<size_t>(threeH), static_cast<size_t>(threeH), tbi, bh,
                                static_cast<size_t>(T * B)};
    if (getenv("AUGRU_RAWDUMP") != nullptr) {
        // 原始转储模式：打印dx前640个元素（诊断用，不做比对）
        const uint8_t* got = outputs[4].GetData();
        for (size_t e = 0; e < static_cast<size_t>(640) && e < tbi; e++) {
            float gv;
            if (isHalf) {
                uint16_t h1;
                memcpy(&h1, got + e * 2U, 2U);
                gv = HalfBitsToFloat(h1);
            } else {
                memcpy(&gv, got + e * 4U, 4U);
            }
            printf("RAW %zu %f\n", e, gv);
        }
        res.ok = true;
        return res;
    }
    int64_t totalDiff = 0;
    int64_t totalElems = 0;
    for (int i = 0; i < 7; i++) {
        const uint8_t* got = outputs[static_cast<size_t>(i)].GetData();
        const uint8_t* exp = g;
        g += outSizes[static_cast<size_t>(i)] * elemSize;
        int64_t diffCnt = 0;
        for (size_t e = 0; e < outSizes[static_cast<size_t>(i)]; e++) {
            float gv;
            float ev;
            if (isHalf) {
                uint16_t h1;
                uint16_t h2;
                memcpy(&h1, got + e * 2U, 2U);
                memcpy(&h2, exp + e * 2U, 2U);
                gv = HalfBitsToFloat(h1);
                ev = HalfBitsToFloat(h2);
            } else {
                memcpy(&gv, got + e * 4U, 4U);
                memcpy(&ev, exp + e * 4U, 4U);
            }
            double diff = std::fabs(static_cast<double>(gv) - static_cast<double>(ev));
            if (diff > atol + rtol * std::fabs(static_cast<double>(ev))) {
                if (diffCnt < 400) {
                    printf("  [%s][%s] idx=%zu got=%f exp=%f\n", name.c_str(), names[i], e, gv, ev);
                }
                diffCnt++;
            }
        }
        printf("  [%s][%s] diff=%lld/%zu\n", name.c_str(), names[i], (long long)diffCnt,
               outSizes[static_cast<size_t>(i)]);
        totalDiff += diffCnt;
        totalElems += static_cast<int64_t>(outSizes[static_cast<size_t>(i)]);
    }
    res.totalDiff = totalDiff;
    res.totalElems = totalElems;
    res.ok = (totalDiff == 0);
    return res;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 2) {
        printf("usage: %s <case_dir> [prefix]\n", argv[0]);
        return FAILED;
    }
    std::string dir = argv[1];
    std::string prefix = (argc > 2) ? argv[2] : "";

    // 读用例元数据（容差）
    std::map<std::string, std::pair<double, double>> tols;
    {
        std::vector<uint8_t> meta;
        if (ReadFileAll(dir + "/cases.meta", meta)) {
            std::string text(reinterpret_cast<const char*>(meta.data()), meta.size());
            size_t pos = 0;
            while (pos < text.size()) {
                size_t eol = text.find('\n', pos);
                if (eol == std::string::npos) {
                    eol = text.size();
                }
                std::string line = text.substr(pos, eol - pos);
                pos = eol + 1;
                if (line.empty()) {
                    continue;
                }
                size_t sp = line.find(' ');
                if (sp == std::string::npos) {
                    continue;
                }
                std::string cname = line.substr(0, sp);
                double rtol = 2e-2;
                double atol = 2e-2;
                sscanf(line.c_str() + sp, "rtol=%lf atol=%lf", &rtol, &atol);
                tols[cname] = {rtol, atol};
            }
        }
    }

    // 枚举用例（cases.meta顺序）
    std::vector<std::string> caseNames;
    for (const auto& kv : tols) {
        if (prefix.empty() || kv.first.find(prefix) == 0) {
            caseNames.push_back(kv.first);
        }
    }

    printf("Initialize ge...\n");
    std::map<AscendString, AscendString> globalOptions = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}, {"ge.jit_compile", "0"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        printf("GEInitialize failed\n");
        return FAILED;
    }

    int failed = 0;
    int64_t totalElems = 0;
    int64_t totalDiff = 0;
    for (const auto& cname : caseNames) {
        double rtol = 2e-2;
        double atol = 2e-2;
        auto it = tols.find(cname);
        if (it != tols.end()) {
            rtol = it->second.first;
            atol = it->second.second;
        }
        CaseResult r = RunOneCase(dir, cname, rtol, atol);
        totalElems += r.totalElems;
        totalDiff += r.totalDiff;
        printf("==== %-24s %s (diff=%lld/%lld)\n", cname.c_str(), r.ok ? "PASSED" : "FAILED",
               (long long)r.totalDiff, (long long)r.totalElems);
        if (!r.ok) {
            failed++;
        }
    }

    ge::GEFinalize();
    printf("\nSummary: %zu cases, %d failed, total elements checked=%lld, total diff=%lld\n", caseNames.size(),
           failed, (long long)totalElems, (long long)totalDiff);
    return failed == 0 ? SUCCESS : FAILED;
}
