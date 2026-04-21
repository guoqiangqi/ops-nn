/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_batch_matmul_v4_transpose_fusion_pass_inherited.cpp
 * \brief 继承自旧框架的UT用例，使用新框架es接口改写
 *
 * 原始文件:
 * /mnt/workspace/gitCode/cann/canndev/ops/built-in/tests/ut/graph_fusion/ai_core/quant_batch_matmul_v4_transpose_fusion_pass_test.cpp
 *
 * 用例说明:
 * - quant_bmm_v4_with_x2_transpose: x2输入有Transpose节点的基本融合场景
 * - quant_bmm_v4_with_x2_dynamic_reshape: 动态shape场景下x2_scale的Reshape链融合
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v4_transpose_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class QuantBatchMatmulV4TransposeFusionPassInheritedTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

/*!
 * 测试用例: quant_bmm_v4_with_x2_transpose
 * 继承自旧框架测试用例: quant_batchmatmul_v4_transpose_fusion_pass_test::quant_bmm_v4_with_x2_transpose
 *
 * 场景描述:
 * - x1: FLOAT8_E4M3FN格式，动态shape (-1, -1)
 * - x2: FLOAT4_E2M1格式，动态shape (-1, -1)，经过Transpose节点
 * - x2_scale: FLOAT16格式，动态shape (-1)
 * - y_scale: UINT64格式，动态shape (-1)
 * - 输出: BF16格式，动态shape (-1, -1)
 *
 * 期望结果: Transpose节点被融合消除，QuantBatchMatmulV4节点的transpose_x2属性翻转
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassInheritedTest, quant_bmm_v4_with_x2_transpose)
{
    // 动态shape定义
    std::vector<int64_t> dims_x1{-1, -1};
    std::vector<int64_t> dims_x2{-1, -1};
    std::vector<int64_t> dims_x2_scale{-1};
    std::vector<int64_t> dims_y_scale{-1};
    std::vector<int64_t> dims_y{-1, -1};

    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape x2_scale_shape(dims_x2_scale);
    Shape y_scale_shape(dims_y_scale);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_bmm_v4_with_x2_transpose");

    // 创建输入节点
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(2, "x2_scale", DT_FLOAT16, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, y_scale_shape.GetDims());

    // 创建Transpose节点处理x2
    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    // 创建QuantBatchMatmulV4节点
    // 注意：旧用例中只有x1, x2(经过transpose), x2_scale, y_scale四个输入
    auto quant_bmmv4 = es::QuantBatchMatmulV4(
        x1, transpose_x2, nullptr, nullptr, x2_scale, y_scale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1, false,
        false, 32);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before_fusion_quant_bmm_v4_with_x2_transpose");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);

    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after_fusion_quant_bmm_v4_with_x2_transpose");

    // 验证Transpose节点被消除
    bool findTranspose = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}

/*!
 * 测试用例: quant_bmm_v4_with_x2_dynamic_reshape
 * 继承自旧框架测试用例: quant_batchmatmul_v4_transpose_fusion_pass_test::quant_bmm_v4_with_x2_dynamic_reshape
 *
 * 场景描述:
 * - x1: FLOAT8_E4M3FN格式，动态shape (-1, -1)
 * - x2: FLOAT4_E2M1格式，动态shape (-1, -1)，经过Transpose节点
 * - x2_scale: FLOAT16格式，动态shape (1, -1)，经过Reshape链处理
 *   Reshape链: x2_scale -> Shape -> Gather -> Pack -> Reshape
 * - y_scale: UINT64格式，动态shape (-1)
 * - 输出: BF16格式，动态shape (-1, -1)
 *
 * 期望结果: Transpose和Reshape节点都被融合消除
 *
 * 注意: 此用例测试动态shape场景下的复杂融合链，新框架可能需要Pattern5支持
 */
TEST_F(QuantBatchMatmulV4TransposeFusionPassInheritedTest, quant_bmm_v4_with_x2_dynamic_reshape)
{
    // 动态shape定义
    std::vector<int64_t> dims_x1{-1, -1};
    std::vector<int64_t> dims_x2{-1, -1};
    std::vector<int64_t> dims_x2_scale{1, -1}; // (1, -1) 用于触发reshape场景
    std::vector<int64_t> dims_y_scale{-1};
    std::vector<int64_t> dims_y{-1, -1};

    Shape x1_shape(dims_x1);
    Shape x2_shape(dims_x2);
    Shape x2_scale_shape(dims_x2_scale);
    Shape y_scale_shape(dims_y_scale);
    Shape y_shape(dims_y);

    auto graph_builder = es::EsGraphBuilder("quant_bmm_v4_with_x2_dynamic_reshape");

    // 创建输入节点
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT8_E4M3FN, FORMAT_ND, x1_shape.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT4_E2M1, FORMAT_ND, x2_shape.GetDims());
    auto x2_scale = graph_builder.CreateInput(2, "x2_scale", DT_FLOAT16, FORMAT_ND, x2_scale_shape.GetDims());
    auto y_scale = graph_builder.CreateInput(3, "y_scale", DT_UINT64, FORMAT_ND, y_scale_shape.GetDims());

    // 创建Transpose节点处理x2
    std::vector<int64_t> perm_shape{2};
    auto perm_x2_tensor = graph_builder.CreateConst(std::vector<int32_t>({1, 0}), perm_shape, DT_INT32, FORMAT_ND);
    auto transpose_x2 = es::Transpose(x2, perm_x2_tensor);

    // 创建Reshape链处理x2_scale (动态shape场景)
    // x2_scale -> Shape -> Gather -> Pack -> Reshape
    // 注意：这个场景在新框架中可能需要Pattern5的支持
    auto shape_x2_scale = es::Shape(x2_scale);

    // Gather节点 - 从shape中提取维度信息
    std::vector<int64_t> indices_shape{1};
    auto indices_tensor = graph_builder.CreateConst(std::vector<int32_t>({1}), indices_shape, DT_INT32, FORMAT_ND);
    auto gather_x2_scale = es::Gather(shape_x2_scale, indices_tensor, 0);

    // Pack节点 - 打包维度信息
    auto pack_x2_scale = es::Pack(std::vector<es::EsTensorHolder>({gather_x2_scale}));

    // Reshape节点 - 使用Pack输出作为shape参数
    auto reshape_x2_scale = es::Reshape(x2_scale, pack_x2_scale);

    // 创建QuantBatchMatmulV4节点
    auto quant_bmmv4 = es::QuantBatchMatmulV4(
        x1, transpose_x2, nullptr, nullptr, reshape_x2_scale, y_scale, nullptr, nullptr, nullptr, nullptr, DT_BF16, -1,
        false, false, 32);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({quant_bmmv4});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_before_fusion_quant_bmm_v4_with_x2_dynamic_reshape");

    CustomPassContext pass_context;
    ops::QuantBatchMatmulV4TransposeFusionPass pass;
    Status status = pass.Run(graph, pass_context);

    // 注意：动态reshape场景可能需要额外的Pattern支持
    // 如果当前实现不支持，状态可能是NOT_CHANGED
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_after_fusion_quant_bmm_v4_with_x2_dynamic_reshape");

    // 验证Transpose和Reshape节点是否被消除
    bool findTranspose = false;
    bool findReshape = false;
    bool findQuantBatchMatmulV4 = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == "Transpose" || type == "TransposeD") {
            findTranspose = true;
        }
        if (type == "Reshape") {
            findReshape = true;
        }
        if (type == "QuantBatchMatmulV4") {
            findQuantBatchMatmulV4 = true;
        }
    }

    // 动态reshape场景期望融合成功
    // 如果新框架暂不支持Pattern5，此验证可能失败，需要补充实现
    EXPECT_EQ(findTranspose, false);
    EXPECT_EQ(findReshape, false);
    EXPECT_EQ(findQuantBatchMatmulV4, true);
}