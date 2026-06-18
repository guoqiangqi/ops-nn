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
// 图模式 (GE IR) 调用示例 — ApplyAdamWithAmsgradV2（参考）
//   11 输入：var/m/v/vhat（state）+ beta1_power/beta2_power/lr/beta1/beta2/epsilon（标量[1]）+ grad
//   4 输出：var_out/m_out/v_out/vhat_out（inplace 更新 var/m/v/vhat），fp32 示例。
//   说明：本算子推荐使用 aclnn 两段式接入（test_aclnn_*，真机验证通过）。图模式 4 输出
//   in-place 优化器算子的 IR order 校验对 CANN runtime 兼容性敏感，仅作 GE IR 接入结构参考。
// ============================================================================

#include <iostream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <ctime>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/apply_adam_with_amsgrad_v2_proto.h"

#define FAILED -1
#define SUCCESS 0
using namespace ge;

std::string GetTime()
{
    time_t t; time(&t); char buf[64];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S,000", localtime(&t));
    return buf;
}

// 全 value 的 fp32 Data 输入；同时塞进 feed tensor 列表
static op::Data MakeData(const std::string& name, int idx, const std::vector<int64_t>& shape, float value,
                         std::vector<Tensor>& feeds, std::vector<float>& store)
{
    int64_t size = 1; for (auto d : shape) size *= d;
    store.assign(size, value);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    auto d = op::Data(name); d.set_attr_index(idx); d.update_input_desc_x(desc); d.update_output_desc_y(desc);
    Tensor t(desc, reinterpret_cast<uint8_t*>(store.data()), size * sizeof(float));
    feeds.push_back(t);
    return d;
}

int main(int argc, char* argv[])
{
    Graph graph("apply_adam_with_amsgrad_v2_graph");
    std::map<AscendString, AscendString> globalOpt = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOpt) != SUCCESS) { printf("%s GEInitialize failed\n", GetTime().c_str()); return FAILED; }

    std::vector<int64_t> shape = {8}, s1 = {1};
    std::vector<float> svar, sm, sv, svh, sg, b1p, b2p, lr, b1, b2, eps;
    std::vector<Tensor> in;
    auto var = MakeData("var", 0, shape, 1.0f, in, svar);   auto m = MakeData("m", 1, shape, 0.5f, in, sm);
    auto vv = MakeData("v", 2, shape, 0.25f, in, sv);       auto vhat = MakeData("vhat", 3, shape, 0.2f, in, svh);
    auto cb1p = MakeData("b1p", 4, s1, 0.9f, in, b1p);      auto cb2p = MakeData("b2p", 5, s1, 0.99f, in, b2p);
    auto clr = MakeData("lr", 6, s1, 0.01f, in, lr);        auto cb1 = MakeData("b1", 7, s1, 0.9f, in, b1);
    auto cb2 = MakeData("b2", 8, s1, 0.999f, in, b2);       auto ceps = MakeData("eps", 9, s1, 1e-8f, in, eps);
    auto grad = MakeData("grad", 10, shape, 0.1f, in, sg);

    auto op1 = op::ApplyAdamWithAmsgradV2("ams1");
    op1.set_input_var(var).set_input_m(m).set_input_v(vv).set_input_vhat(vhat)
       .set_input_beta1_power(cb1p).set_input_beta2_power(cb2p).set_input_lr(clr)
       .set_input_beta1(cb1).set_input_beta2(cb2).set_input_epsilon(ceps).set_input_grad(grad);

    std::vector<Operator> inputs;
    inputs.push_back(var); inputs.push_back(m); inputs.push_back(vv); inputs.push_back(vhat);
    inputs.push_back(cb1p); inputs.push_back(cb2p); inputs.push_back(clr); inputs.push_back(cb1);
    inputs.push_back(cb2); inputs.push_back(ceps); inputs.push_back(grad);
    std::vector<Operator> outputs;
    outputs.push_back(op1);
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> buildOpt;
    Session* session = new Session(buildOpt);
    if (session == nullptr) { printf("%s create session failed\n", GetTime().c_str()); GEFinalize(); return FAILED; }
    uint32_t graphId = 0;
    std::map<AscendString, AscendString> graphOpt;
    if (session->AddGraph(graphId, graph, graphOpt) != SUCCESS) { printf("%s AddGraph failed\n", GetTime().c_str()); delete session; GEFinalize(); return FAILED; }
    std::vector<Tensor> out;
    if (session->RunGraph(graphId, in, out) != SUCCESS) { printf("%s RunGraph failed\n", GetTime().c_str()); delete session; GEFinalize(); return FAILED; }
    printf("%s RunGraph success, outputs=%zu\n", GetTime().c_str(), out.size());
    if (!out.empty()) {
        float* vp = reinterpret_cast<float*>(out[0].GetData());
        if (vp) printf("var_out[0..1] = %f, %f\n", vp[0], vp[1]);
    }
    delete session; GEFinalize();
    return SUCCESS;
}
