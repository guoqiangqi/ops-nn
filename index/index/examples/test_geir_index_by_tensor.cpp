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
 * \file test_geir_index_by_tensor.cpp
 * \brief IndexByTensor 图模式（GEIR）用例 —— 用于 T-B「改写前后逐位一致」验收
 *
 * 用法：test_geir_index_by_tensor <scenario> [dtype_idx]
 *   scenario 0 : 连续被索引轴   x[2,3,4,5] mask={0,1,1,0} -> y[2,2,3,5]（广播 shape 原位插入）
 *   scenario 1 : 非连续被索引轴 x[2,3,4,5] mask={1,0,1,0} -> y[2,3,3,5]（广播 shape 整体前置）
 *   dtype_idx  : 0=float32 1=float16 2=int64 3=int32 4=bool 5=uint8 6=int8（缺省 0）
 *                —— 覆盖 spec.yaml dtype_policy.supported_combinations 的全部 7 种
 *
 * 本用例做两件事：
 *   1) 与 host 侧 golden 逐位比对（golden 按 spec.yaml outputs[y].shape_rule 与 §4.2.4 取数公式实现）；
 *   2) 把全部输出值按固定格式打到 stdout（"OUT[i]=<bits>"），供外部驱动脚本在
 *      「融合 Pass 开」与「融合 Pass 关」两次运行之间做逐位 diff —— 这才是 T-B 的等价性证据。
 *
 * 输入数据全部确定性构造（x = 0,1,2,...；indices 固定表），保证两次运行输入完全一致。
 */

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

// 用 CANN built-in 的 selection.h 取 REG_OP(IndexByTensor)。
// 不要引仓内 op_nn_proto_extend.h —— 它与 built-in 的 array_ops.h 会撞 REG_OP 类重定义
// （GatherShapes / NonZeroWithValue 等，实测编译失败）。
#include "selection.h"

namespace {
constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr uint32_t kDeviceId = 0;

// 固定输入规格（两个场景共用），与 TEST.md §4 的 T-B 用例矩阵一致
const std::vector<int64_t> kXShape = {2, 3, 4, 5};
const std::vector<int64_t> kIdxShape = {2, 3};
// 两个索引张量的取值必须对**两个 scenario 都合法**（越界是 UB，不作为用例）：
//   scenario 0 mask={0,1,1,0}: idx0 -> axis1(dim=3), idx1 -> axis2(dim=4)
//   scenario 1 mask={1,0,1,0}: idx0 -> axis0(dim=2), idx1 -> axis2(dim=4)
// 故 idx0 取值须 < min(3,2)=2，idx1 取值须 < 4。
// 初版曾把 idx0 写成 {0,1,2,2,1,0}，值 2 在 scenario 1 下越界 axis0(dim=2)；
// 设备对越界返回 0，host golden 却按越界地址算期望值 -> 30/90 元素失配。
// 这不是算子错，是用例数据错（也顺带印证了"越界=UB、不报错"）。
const std::vector<int64_t> kIdx0 = {0, 1, 1, 0, 1, 0};
const std::vector<int64_t> kIdx1 = {1, 0, 2, 3, 2, 1};

// ---- dtype 参数化：覆盖 spec 的 7 种登记面 --------------------------------------------------
struct DtInfo {
    ge::DataType ge;
    int size;
    const char* name;
};
const DtInfo kDts[] = {
    {ge::DT_FLOAT, 4, "float32"}, {ge::DT_FLOAT16, 2, "float16"}, {ge::DT_INT64, 8, "int64"},
    {ge::DT_INT32, 4, "int32"},   {ge::DT_BOOL, 1, "bool"},       {ge::DT_UINT8, 1, "uint8"},
    {ge::DT_INT8, 1, "int8"},
};
constexpr int kDtCount = static_cast<int>(sizeof(kDts) / sizeof(kDts[0]));

// float32 -> float16 位转换（本用例取值均为小整数 |v| < 2048，fp16 可精确表示）
uint16_t F32ToF16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t man = x & 0x7FFFFFU;
    if (((x >> 23) & 0xFFU) == 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
}

// 把"第 v 个元素"编码成目标 dtype 的字节；golden 与输入用同一函数，保证可逐位比对
void EncodeVal(int dtIdx, int64_t v, uint8_t* out)
{
    switch (dtIdx) {
        case 0: {
            float t = static_cast<float>(v);
            std::memcpy(out, &t, 4);
            break;
        }
        case 1: {
            uint16_t t = F32ToF16(static_cast<float>(v));
            std::memcpy(out, &t, 2);
            break;
        }
        case 2: {
            int64_t t = v;
            std::memcpy(out, &t, 8);
            break;
        }
        case 3: {
            int32_t t = static_cast<int32_t>(v);
            std::memcpy(out, &t, 4);
            break;
        }
        case 4: {
            uint8_t t = (v % 2 != 0) ? 1 : 0;
            std::memcpy(out, &t, 1);
            break;
        } // bool: 取奇偶，避免全 1
        case 5: {
            uint8_t t = static_cast<uint8_t>(v % 251);
            std::memcpy(out, &t, 1);
            break;
        }
        default: {
            int8_t t = static_cast<int8_t>(v % 127);
            std::memcpy(out, &t, 1);
            break;
        }
    }
}
int g_dtIdx = 0;

std::string GetTime()
{
    time_t now;
    time(&now);
    char buf[64] = {0};
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", localtime(&now));
    return buf;
}

std::vector<int64_t> MaskOf(int scenario)
{
    // scenario 0 连续；scenario 1 非连续
    return (scenario == 0) ? std::vector<int64_t>{0, 1, 1, 0} : std::vector<int64_t>{1, 0, 1, 0};
}

int64_t NumElem(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s) {
        n *= d;
    }
    return n;
}

// 按当前 dtype 构造 x：第 i 个元素编码 i 本身，输出值即可读作"取自 x 的哪个线性下标"
ge::Tensor BuildXTensor(const std::vector<int64_t>& shape)
{
    const DtInfo& dt = kDts[g_dtIdx];
    const int64_t n = NumElem(shape);
    std::vector<uint8_t> buf(static_cast<size_t>(n) * dt.size);
    for (int64_t i = 0; i < n; ++i) {
        EncodeVal(g_dtIdx, i, buf.data() + static_cast<size_t>(i) * dt.size);
    }
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dt.ge);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(shape.size());
    return ge::Tensor(desc, buf.data(), buf.size());
}

ge::Tensor BuildInt64Tensor(const std::vector<int64_t>& shape, const std::vector<int64_t>& values)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_INT64);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(shape.size());
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(int64_t));
}

// 按 spec.yaml outputs[y].shape_rule 计算期望 shape
std::vector<int64_t> ExpectShape(const std::vector<int64_t>& mask)
{
    std::vector<int64_t> p;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] == 1) {
            p.push_back(static_cast<int64_t>(i));
        }
    }
    const int64_t k = static_cast<int64_t>(p.size());
    std::vector<int64_t> u;
    for (size_t i = 0; i < kXShape.size(); ++i) {
        bool indexed = false;
        for (auto ax : p) {
            if (ax == static_cast<int64_t>(i)) {
                indexed = true;
            }
        }
        if (!indexed) {
            u.push_back(kXShape[i]);
        }
    }
    const int64_t start = ((p[k - 1] - p[0] + 1) == k) ? p[0] : 0;
    std::vector<int64_t> out(u.begin(), u.begin() + start);
    out.insert(out.end(), kIdxShape.begin(), kIdxShape.end());
    out.insert(out.end(), u.begin() + start, u.end());
    return out;
}

// 按 §4.2.4 元素级取数公式在 host 侧算 golden，返回每个输出元素取自 x 的**线性下标**（与 dtype 无关）
std::vector<int64_t> GoldenSrcIdx(const std::vector<int64_t>& mask)
{
    std::vector<int64_t> p;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] == 1) {
            p.push_back(static_cast<int64_t>(i));
        }
    }
    const int64_t k = static_cast<int64_t>(p.size());
    std::vector<int64_t> uAx;
    for (size_t i = 0; i < kXShape.size(); ++i) {
        bool indexed = false;
        for (auto ax : p) {
            if (ax == static_cast<int64_t>(i)) {
                indexed = true;
            }
        }
        if (!indexed) {
            uAx.push_back(static_cast<int64_t>(i));
        }
    }
    const int64_t start = ((p[k - 1] - p[0] + 1) == k) ? p[0] : 0;

    const std::vector<int64_t> outShape = ExpectShape(mask);
    const int64_t outN = NumElem(outShape);
    const int64_t bN = NumElem(kIdxShape);

    // x 的行主序 stride
    std::vector<int64_t> xStride(kXShape.size(), 1);
    for (int64_t i = static_cast<int64_t>(kXShape.size()) - 2; i >= 0; --i) {
        xStride[i] = xStride[i + 1] * kXShape[i + 1];
    }
    // out 的行主序 stride
    std::vector<int64_t> oStride(outShape.size(), 1);
    for (int64_t i = static_cast<int64_t>(outShape.size()) - 2; i >= 0; --i) {
        oStride[i] = oStride[i + 1] * outShape[i + 1];
    }

    std::vector<int64_t> g(outN, 0);
    for (int64_t o = 0; o < outN; ++o) {
        // 拆出 out 的多维坐标
        std::vector<int64_t> oc(outShape.size());
        int64_t rem = o;
        for (size_t d = 0; d < outShape.size(); ++d) {
            oc[d] = rem / oStride[d];
            rem = rem % oStride[d];
        }
        // out 坐标 = [U(<start)] ++ [B] ++ [U(>=start)]
        const int64_t bBeg = start;
        const int64_t bEnd = start + static_cast<int64_t>(kIdxShape.size());
        int64_t bLinear = 0;
        for (int64_t d = bBeg; d < bEnd; ++d) {
            bLinear = bLinear * kIdxShape[d - bBeg] + oc[d];
        }
        if (bLinear >= bN) {
            bLinear = bN - 1;
        }
        // 构造 x 坐标
        std::vector<int64_t> xc(kXShape.size(), 0);
        for (int64_t j = 0; j < k; ++j) {
            const int64_t v = (j == 0) ? kIdx0[bLinear] : kIdx1[bLinear];
            const int64_t d = kXShape[p[j]];
            xc[p[j]] = (v >= 0) ? v : (v + d);
        }
        int64_t uIdx = 0;
        for (int64_t d = 0; d < static_cast<int64_t>(outShape.size()); ++d) {
            if (d >= bBeg && d < bEnd) {
                continue;
            }
            xc[uAx[uIdx]] = oc[d];
            ++uIdx;
        }
        int64_t xLinear = 0;
        for (size_t d = 0; d < kXShape.size(); ++d) {
            xLinear += xc[d] * xStride[d];
        }
        g[o] = xLinear;
    }
    return g;
}

int CreateGraph(int scenario, std::vector<ge::Tensor>& inputs, std::vector<ge::Operator>& graphInputs,
                std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    const std::vector<int64_t> mask = MaskOf(scenario);

    // x：确定性填充（第 i 个元素编码 i），便于把输出直接读成"取自 x 的哪个线性下标"
    ge::Tensor xTensor = BuildXTensor(kXShape);
    auto dataX = ge::op::Data("x").set_attr_index(0);
    dataX.update_input_desc_x(xTensor.GetTensorDesc());
    dataX.update_output_desc_y(xTensor.GetTensorDesc());
    graph.AddOp(dataX);

    ge::Tensor i0Tensor = BuildInt64Tensor(kIdxShape, kIdx0);
    auto dataI0 = ge::op::Data("indices0").set_attr_index(1);
    dataI0.update_input_desc_x(i0Tensor.GetTensorDesc());
    dataI0.update_output_desc_y(i0Tensor.GetTensorDesc());
    graph.AddOp(dataI0);

    ge::Tensor i1Tensor = BuildInt64Tensor(kIdxShape, kIdx1);
    auto dataI1 = ge::op::Data("indices1").set_attr_index(2);
    dataI1.update_input_desc_x(i1Tensor.GetTensorDesc());
    dataI1.update_output_desc_y(i1Tensor.GetTensorDesc());
    graph.AddOp(dataI1);

    auto op = ge::op::IndexByTensor("index_by_tensor");
    op.set_input_x(dataX);
    op.create_dynamic_input_indices(2);
    op.set_dynamic_input_indices(0, dataI0);
    op.set_dynamic_input_indices(1, dataI1);
    op.set_attr_indices_mask(mask);

    inputs.push_back(xTensor);
    inputs.push_back(i0Tensor);
    inputs.push_back(i1Tensor);
    graphInputs.push_back(dataX);
    graphInputs.push_back(dataI0);
    graphInputs.push_back(dataI1);
    graphOutputs.push_back(op);
    return kSuccess;
}

int CheckOutput(int scenario, const std::vector<ge::Tensor>& outputs)
{
    if (outputs.size() != 1) {
        std::cerr << "Unexpected output count: " << outputs.size() << std::endl;
        return kFailed;
    }
    const std::vector<int64_t> mask = MaskOf(scenario);
    const std::vector<int64_t> expShape = ExpectShape(mask);

    const auto& t = outputs[0];
    const auto actShape = t.GetTensorDesc().GetShape().GetDims();
    std::cout << "SHAPE=";
    for (size_t i = 0; i < actShape.size(); ++i) {
        std::cout << actShape[i] << (i + 1 == actShape.size() ? "" : ",");
    }
    std::cout << std::endl;

    if (actShape != expShape) {
        std::cerr << "Shape mismatch. expected=[";
        for (auto d : expShape) {
            std::cerr << d << ",";
        }
        std::cerr << "]" << std::endl;
        return kFailed;
    }

    const int64_t n = t.GetTensorDesc().GetShape().GetShapeSize();
    const DtInfo& dt = kDts[g_dtIdx];
    const auto* raw = reinterpret_cast<const uint8_t*>(t.GetData());
    const std::vector<int64_t> src = GoldenSrcIdx(mask);
    if (static_cast<int64_t>(src.size()) != n) {
        std::cerr << "Golden size mismatch: " << src.size() << " vs " << n << std::endl;
        return kFailed;
    }

    // 逐位打印（供开/关 Pass 两次运行做 diff），同时与 host golden 逐字节比对
    int mismatched = 0;
    std::vector<uint8_t> exp(dt.size);
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* got = raw + static_cast<size_t>(i) * dt.size;
        std::cout << "OUT[" << i << "]=";
        for (int b = dt.size - 1; b >= 0; --b) {
            static const char* kHex = "0123456789abcdef";
            std::cout << kHex[(got[b] >> 4) & 0xF] << kHex[got[b] & 0xF];
        }
        std::cout << std::endl;
        EncodeVal(g_dtIdx, src[i], exp.data());
        if (std::memcmp(got, exp.data(), dt.size) != 0) {
            if (mismatched < 10) {
                std::cerr << "Value mismatch at " << i << " (src idx " << src[i] << ")" << std::endl;
            }
            ++mismatched;
        }
    }
    if (mismatched != 0) {
        std::cerr << "Total mismatched elements: " << mismatched << " / " << n << std::endl;
        return kFailed;
    }
    return kSuccess;
}
} // namespace

int main(int argc, char** argv)
{
    const int scenario = (argc > 1) ? std::atoi(argv[1]) : 0;
    g_dtIdx = (argc > 2) ? std::atoi(argv[2]) : 0;
    if ((scenario != 0 && scenario != 1) || g_dtIdx < 0 || g_dtIdx >= kDtCount) {
        std::cerr << "usage: test_geir_index_by_tensor <0|1> [dtype_idx 0..6]" << std::endl;
        return kFailed;
    }
    std::cout << GetTime() << " - INFO - Start IndexByTensor GEIR example, scenario=" << scenario
              << (scenario == 0 ? " (contiguous)" : " (non-contiguous)") << ", dtype=" << kDts[g_dtIdx].name
              << std::endl;

    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", std::to_string(kDeviceId).c_str()},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return kFailed;
    }

    ge::Graph graph("index_by_tensor_graph");
    std::vector<ge::Tensor> inputs;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    if (CreateGraph(scenario, inputs, graphInputs, graphOutputs, graph) != kSuccess) {
        ge::GEFinalize();
        return kFailed;
    }
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    std::map<ge::AscendString, ge::AscendString> sessionOptions;
    ge::Session session(sessionOptions);
    if (session.AddGraph(0, graph) != ge::SUCCESS) {
        std::cerr << "AddGraph failed" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    std::vector<ge::Tensor> outputs;
    if (session.RunGraph(0, inputs, outputs) != ge::SUCCESS) {
        std::cerr << "RunGraph failed" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    const int ret = CheckOutput(scenario, outputs);
    ge::GEFinalize();
    if (ret != kSuccess) {
        std::cout << "RESULT=FAIL" << std::endl;
        return kFailed;
    }
    std::cout << "RESULT=PASS" << std::endl;
    std::cout << GetTime() << " - INFO - IndexByTensor GEIR example success" << std::endl;
    return kSuccess;
}
