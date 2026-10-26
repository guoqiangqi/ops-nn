/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * DepthwiseConv2D 单算子离线模型(.om)生成工具 —— OM 一致性比对用。
 *
 * 用途：分别在「原代码环境」（编译态走 RT1.0）与「我们的RT2.0环境」（canndev 宏隔离包
 * + ops-nn vendor 包，编译态走我们迁移的 infershape）下执行本工具，对产出的 .om 做逐字节
 * 比对，验证迁移不改变编译产物。
 *
 * 场景覆盖（镜像 ST 用例 + TTK 无法注入的 padding 三层私有属性场景）：
 *   1 basic_nchw_fp16      基础 NCHW（全场景 fp16：规避离线 GeGenerator 的 trans_Cast 信息缺失，
 *                          与迁移无关的工具链限制；OM 比对变量是 infershape 提供方）
 *   2 nhwc_hwcn_fp16       NHWC+HWCN 排布
 *   3 stride2_pad          stride=2 + 对称 padding
 *   4 bias_fp16            带 bias
 *   5 dilation2            dilation=2
 *   6 same_padding         padding="SAME" 覆盖 pads
 *   7 valid_override_pads  padding="VALID" 覆盖非零 pads
 *   8 private_padding      _padding={2,2,2,2} 覆盖非零 pads
 *
 * 用法：./test_omgen_depthwise_conv2d <输出目录> [socVersion，默认 Ascend950]
 */

#include <iostream>
#include <stdint.h>
#include <cstdio>
#include <sys/stat.h>
#include <vector>
#include <string>
#include <map>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "array_ops.h"

#include "../op_graph/depthwise_conv2d_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;

static std::string GetTime()
{
    time_t t = time(nullptr);
    char buf[32] = {0};
    struct tm tmNow;
    localtime_r(&t, &tmNow);
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tmNow);
    return buf;
}

struct OmScenario {
    const char* name;
    std::vector<int64_t> xShape;
    std::vector<int64_t> wShape;
    bool hasBias;
    std::vector<int64_t> biasShape;
    ge::Format xFmt;
    ge::Format wFmt;
    const char* dataFormat;
    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    std::vector<int64_t> pads;
    const char* paddingAttr;                    // nullptr = 不设置, "SAME"/"VALID"
    const std::vector<int64_t>* privatePadding; // nullptr = 不设置 _padding
    DataType dtype;
    std::vector<int64_t> yShape; // 期望输出shape（与TTK一致：desc用真实shape）
    bool expectFail = false;     // true = 期望编译失败（RT1.0 同款行为的回归探测）
};

static Operator MakeDataNode(const char* name, const std::vector<int64_t>& shape, ge::Format fmt, DataType dt)
{
    auto data = op::Data(name);
    TensorDesc desc = TensorDesc(ge::Shape(shape), fmt, dt);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(fmt);
    desc.SetOriginFormat(fmt);
    (void)data.update_input_desc_x(desc);
    (void)data.update_output_desc_y(desc);
    return data;
}

static int BuildGraph(const OmScenario& s, Graph& graph)
{
    std::vector<Operator> inputs;
    std::vector<Operator> outputs;

    auto depthwise = op::DepthwiseConv2D(s.name);

    auto xNode = MakeDataNode("x_input", s.xShape, s.xFmt, s.dtype);
    auto wNode = MakeDataNode("w_input", s.wShape, s.wFmt, s.dtype);
    inputs.push_back(xNode);
    inputs.push_back(wNode);

    TensorDesc xDesc = TensorDesc(ge::Shape(s.xShape), s.xFmt, s.dtype);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(s.xFmt);
    xDesc.SetOriginFormat(s.xFmt);
    depthwise.set_input_x(xNode);
    (void)depthwise.update_input_desc_x(xDesc);

    TensorDesc wDesc = TensorDesc(ge::Shape(s.wShape), s.wFmt, s.dtype);
    wDesc.SetPlacement(ge::kPlacementHost);
    wDesc.SetFormat(s.wFmt);
    wDesc.SetOriginFormat(s.wFmt);
    depthwise.set_input_filter(wNode);
    (void)depthwise.update_input_desc_filter(wDesc);

    if (s.hasBias) {
        auto bNode = MakeDataNode("bias_input", s.biasShape, ge::FORMAT_ND, s.dtype);
        inputs.push_back(bNode);
        TensorDesc bDesc = TensorDesc(ge::Shape(s.biasShape), ge::FORMAT_ND, s.dtype);
        bDesc.SetPlacement(ge::kPlacementHost);
        bDesc.SetFormat(ge::FORMAT_ND);
        bDesc.SetOriginFormat(ge::FORMAT_ND);
        depthwise.set_input_bias(bNode);
        (void)depthwise.update_input_desc_bias(bDesc);
    }

    depthwise.set_attr_strides(s.strides);
    depthwise.set_attr_pads(s.pads);
    depthwise.set_attr_dilations(s.dilations);
    depthwise.set_attr_data_format(s.dataFormat);
    depthwise.set_attr_offset_x(0);

    ge::Format yFmt = (s.xFmt == ge::FORMAT_NHWC) ? ge::FORMAT_NHWC : ge::FORMAT_NCHW;
    TensorDesc yDesc = TensorDesc(ge::Shape(s.yShape), yFmt, s.dtype);
    yDesc.SetFormat(yFmt);
    yDesc.SetOriginFormat(yFmt);
    (void)depthwise.update_output_desc_y(yDesc);

    if (s.paddingAttr != nullptr) {
        depthwise.SetAttr("padding", s.paddingAttr);
    }
    if (s.privatePadding != nullptr) {
        depthwise.SetAttr("_padding", *s.privatePadding);
    }

    graph.AddOp(xNode);
    graph.AddOp(wNode);
    if (s.hasBias) {
        graph.AddOp(inputs.back());
    }
    graph.AddOp(depthwise);
    outputs.push_back(depthwise);
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    if (argc < 2) {
        printf("Usage: %s <output_dir> [socVersion]\n", argv[0]);
        return FAILED;
    }
    std::string outDir = argv[1];
    std::string socVersion = (argc >= 3) ? argv[2] : "Ascend950";
    mkdir(outDir.c_str(), 0755);

    std::map<std::string, std::string> globalOptions = {{"ge.socVersion", socVersion}};
    if (aclgrphBuildInitialize(globalOptions) != GRAPH_SUCCESS) {
        printf("%s - ERROR - aclgrphBuildInitialize failed\n", GetTime().c_str());
        return FAILED;
    }

    static const std::vector<int64_t> kPrivatePads = {2, 2, 2, 2};
    std::vector<OmScenario> scenarios = {
        {"om_basic_nchw_fp16",
         {1, 4, 8, 8},
         {4, 1, 3, 3},
         false,
         {},
         ge::FORMAT_NCHW,
         ge::FORMAT_NCHW,
         "NCHW",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {0, 0, 0, 0},
         nullptr,
         nullptr,
         ge::DT_FLOAT16,
         {1, 4, 6, 6}},
        {"om_nhwc_hwcn_fp16",
         {1, 8, 8, 4},
         {3, 3, 4, 1},
         false,
         {},
         ge::FORMAT_NHWC,
         ge::FORMAT_HWCN,
         "NHWC",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {0, 0, 0, 0},
         nullptr,
         nullptr,
         ge::DT_FLOAT16,
         {1, 6, 6, 4}},
        {"om_stride2_pad",
         {2, 8, 16, 16},
         {8, 1, 3, 3},
         false,
         {},
         ge::FORMAT_NCHW,
         ge::FORMAT_NCHW,
         "NCHW",
         {1, 1, 2, 2},
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         nullptr,
         nullptr,
         ge::DT_FLOAT16,
         {2, 8, 8, 8}},
        {"om_bias_fp16",
         {1, 4, 8, 8},
         {4, 1, 3, 3},
         true,
         {4},
         ge::FORMAT_NCHW,
         ge::FORMAT_NCHW,
         "NCHW",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {0, 0, 0, 0},
         nullptr,
         nullptr,
         ge::DT_FLOAT16,
         {1, 4, 6, 6}},
        {"om_dilation2",
         {1, 4, 12, 12},
         {4, 1, 3, 3},
         false,
         {},
         ge::FORMAT_NCHW,
         ge::FORMAT_NCHW,
         "NCHW",
         {1, 1, 1, 1},
         {1, 1, 2, 2},
         {0, 0, 0, 0},
         nullptr,
         nullptr,
         ge::DT_FLOAT16,
         {1, 4, 9, 9}},
        {"om_same_padding",
         {1, 8, 8, 16},
         {3, 3, 16, 1},
         false,
         {},
         ge::FORMAT_NHWC,
         ge::FORMAT_HWCN,
         "NHWC",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {0, 0, 0, 0},
         "SAME",
         nullptr,
         ge::DT_FLOAT16,
         {1, 8, 8, 16}},
        {"om_valid_override_pads",
         {1, 8, 8, 16},
         {3, 3, 16, 1},
         false,
         {},
         ge::FORMAT_NHWC,
         ge::FORMAT_HWCN,
         "NHWC",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         "VALID",
         nullptr,
         ge::DT_FLOAT16,
         {1, 6, 6, 16}},
        {"om_private_padding",
         {1, 8, 8, 16},
         {3, 3, 16, 1},
         false,
         {},
         ge::FORMAT_NHWC,
         ge::FORMAT_HWCN,
         "NHWC",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         nullptr,
         &kPrivatePads,
         ge::DT_FLOAT16,
         {1, 10, 10, 16}},
        {"om_unknown_rank",
         {-2},
         {3, 3, 16, 1},
         false,
         {},
         ge::FORMAT_NHWC,
         ge::FORMAT_HWCN,
         "NHWC",
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         {0, 0, 0, 0},
         nullptr,
         nullptr,
         ge::DT_FLOAT16,
         {-1, 16, -1, -1},
         true},
    };

    int totalPass = 0;
    int totalFail = 0;
    for (size_t i = 0; i < scenarios.size(); i++) {
        const OmScenario& s = scenarios[i];
        Graph graph(s.name);
        if (BuildGraph(s, graph) != SUCCESS) {
            printf("%s - %s - build graph failed\n", GetTime().c_str(), s.name);
            totalFail++;
            continue;
        }

        std::map<std::string, std::string> buildOptions = {};
        ModelBufferData model;
        graphStatus ret = aclgrphBuildModel(graph, buildOptions, model);
        if (ret != GRAPH_SUCCESS) {
            if (s.expectFail) {
                printf("%s - %s - EXPECTED compile fail (RT1.0-identical)\n", GetTime().c_str(), s.name);
                totalPass++;
            } else {
                printf("%s - %s - aclgrphBuildModel failed (ret=%u)\n", GetTime().c_str(), s.name, ret);
                totalFail++;
            }
            continue;
        }
        if (s.expectFail) {
            printf("%s - %s - ERROR: expected compile fail but succeeded!\n", GetTime().c_str(), s.name);
            totalFail++;
            continue;
        }

        std::string omFile = outDir + "/" + s.name;
        ret = aclgrphSaveModel(omFile, model);
        if (ret != GRAPH_SUCCESS) {
            printf("%s - %s - aclgrphSaveModel failed (ret=%u)\n", GetTime().c_str(), s.name, ret);
            totalFail++;
            continue;
        }
        printf("%s - %s - OM generated: %s (%lu bytes)\n", GetTime().c_str(), s.name, omFile.c_str(),
               static_cast<unsigned long>(model.length));
        totalPass++;
    }

    printf("\n%s - INFO - ========== OM Generation Summary ==========\n", GetTime().c_str());
    printf("  GENERATED: %d\n", totalPass);
    printf("  FAILED:    %d\n", totalFail);
    printf("  ==============================================\n\n", GetTime().c_str());
    aclgrphBuildFinalize();
    return totalFail > 0 ? FAILED : SUCCESS;
}
