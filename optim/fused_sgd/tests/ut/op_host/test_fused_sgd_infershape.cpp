/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <array>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/storage_format.h"
#include "ut_op_util.h"
#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"

#include "gtest/gtest.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/kernel_context.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"

using namespace ge;
using namespace ut_util;
using namespace std;

class FusedSgdInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedSgdInferShape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedSgdInferShape TearDown" << std::endl; }
};

namespace {
std::vector<int64_t> ToVectorForFused(const gert::Shape& shape)
{
    size_t shape_size = shape.GetDimNum();
    std::vector<int64_t> shape_vec(shape_size, 0);

    for (size_t i = 0; i < shape_size; i++) {
        shape_vec[i] = shape.GetDim(i);
    }
    return shape_vec;
}
} // namespace

TEST_F(FusedSgdInferShape, test_fused_sgd_infershape_same_shape)
{
    gert::StorageShape paramsShape = {{3, 4, 5}, {3, 6}};
    gert::StorageShape gradsShape = {{3, 4, 5}, {3, 6}};
    gert::StorageShape momentumShape = {{3, 4, 5}, {3, 6}};
    std::string opType("FusedSgd");
    auto infershape_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType)->infer_shape;

    gert::StorageShape paramsRefShape;
    gert::StorageShape gradsRefShape;
    gert::StorageShape momentumRefShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .OutputShapes({&paramsShape, &gradsShape, &momentumShape})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(infershape_func(context), ge::GRAPH_SUCCESS);

    std::vector<int64_t> expectedOutputShape1 = {3, 4, 5};
    for (int i = 0; i < 3; i++) {
        auto tmpOutShape1 = context->GetOutputShape(i);
        EXPECT_EQ(ToVectorForFused(*tmpOutShape1), expectedOutputShape1);
    }
}

// 负向场景覆盖说明：computeNodeInfo 判空（GetComputeNodeInfo）与 paramsInstanceInfo 判空
// （GetInputInstanceInfo(INPUT_PARAMS_INDEX=0)）检查点不可构造：InferShapeContextFaker::Build
// 必然构造 ComputeNodeInfo；使 GetInputInstanceInfo(0) 为空需要 IR 原型数为 0，
// 此时 faker 构建空 holder（GetContext 返回空指针），用例自身段错误；
// 上述检查点属 EZ0037 同上报路由，由场景3/4 的 shape 判空用例代表覆盖。
// paramsShape 判空（GetDynamicInputShape(INPUT_PARAMS_INDEX, i)）与 gradsShape 同路由，
// 由场景3 代表覆盖；momentumShape 判空（momentumBufferListInput 非空分支内
// GetDynamicInputShape(INPUT_MOMENTUM_BUFFER_INDEX, i)）与 paramsRefShape/gradsRefShape 判空
// （GetOutputShape）同路由，由场景4 代表覆盖，场景4 已进入 momentum 非空分支
// （momentum 实例 0 维度均非 0）；3 个 GetIrOutputInstanceInfo 在源码中未判空
// （非本次整改点），不构造用例。InferDataTypeForFusedSgd 中同型检查点
// （computeNodeInfo/paramsInstanceInfo）因同样限制不单独构造，本文件仅驱动 infer_shape 入口

// 负向场景3：grads 输入实例个数为 0，GetDynamicInputShape(INPUT_GRADS_INDEX, 0) 返回空指针，
// 整改后应上报 EZ0037（param_name=gradsShape）首错并返回失败
TEST_F(FusedSgdInferShape, fused_sgd_infershape_null_input_shape_003)
{
    gert::StorageShape paramsShape = {{3, 4, 5}, {3, 6}};
    gert::StorageShape momentumShape = {{3, 4, 5}, {3, 6}};
    gert::StorageShape gradScaleShape = {{1}, {1}};
    std::string opType("FusedSgd");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    auto infershape_func = opImpl->infer_shape;

    // grads 的输入实例个数置 0，其余输入保持 1 个实例
    auto holder = gert::InferShapeContextFaker()
                      .IrInstanceNum({1, 0, 1, 1, 1}, {1, 1, 1})
                      .InputShapes({&paramsShape, nullptr, &momentumShape, &gradScaleShape})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetDynamicInputShape(1, 0), nullptr);
    EXPECT_EQ(infershape_func(context), ge::GRAPH_FAILED);
}

// 负向场景4：3 个动态输入各 2 个实例而 3 个输出原型各 1 个实例，i=1 时
// GetOutputShape(OUTPUT_MOMENTUM_BUFFER_INDEX 的 InstanceStart + 1) 越界返回空指针，
// 整改后应上报 EZ0037（param_name=momentumRefShape）首错并返回失败
TEST_F(FusedSgdInferShape, fused_sgd_infershape_null_output_shape_004)
{
    gert::StorageShape tensorShape = {{3, 4, 5}, {3, 4, 5}};
    gert::StorageShape scalarShape = {{1}, {1}};
    // 前 3 个输入原型各 2 个实例（共 6 个），后 2 个标量输入各 1 个实例
    std::vector<gert::StorageShape> inputShapes(6, tensorShape);
    inputShapes.push_back(scalarShape);
    inputShapes.push_back(scalarShape);
    std::vector<gert::StorageShape*> inputShapeRefs;
    for (auto& shape : inputShapes) {
        inputShapeRefs.push_back(&shape);
    }
    std::string opType("FusedSgd");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    auto infershape_func = opImpl->infer_shape;

    auto holder = gert::InferShapeContextFaker()
                      .IrInstanceNum({2, 2, 2, 1, 1}, {1, 1, 1})
                      .InputShapes(inputShapeRefs)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    // 输出仅 3 个实例槽位，i=1 时 momentum_buffer_list 的输出 shape 下标为 3，越界为空
    ASSERT_EQ(context->GetOutputShape(3), nullptr);
    EXPECT_EQ(infershape_func(context), ge::GRAPH_FAILED);
}
