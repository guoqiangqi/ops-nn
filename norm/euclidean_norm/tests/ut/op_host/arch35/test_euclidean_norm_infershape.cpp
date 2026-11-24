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
#include <vector>
#include <memory>

#include "log/log.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tensor.h"
#include "infer_shape_context_faker.h"
#include "infer_shaperange_context_faker.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

namespace {
// 构造一个 1-D int32 const tensor，shape=(N,)，内容 = axes
std::unique_ptr<uint8_t[]> MakeAxesConstTensor(const std::vector<int32_t>& axes)
{
    size_t totalSize = 0;
    auto holder = gert::Tensor::CreateFollowing(static_cast<int64_t>(axes.size()), ge::DT_INT32, totalSize);
    auto* t = reinterpret_cast<gert::Tensor*>(holder.get());
    t->MutableStorageShape().SetDimNum(1);
    t->MutableStorageShape().SetDim(0, static_cast<int64_t>(axes.size()));
    t->MutableOriginShape().SetDimNum(1);
    t->MutableOriginShape().SetDim(0, static_cast<int64_t>(axes.size()));
    auto* dataPtr = reinterpret_cast<int32_t*>(holder.get() + sizeof(gert::Tensor));
    for (size_t i = 0; i < axes.size(); ++i) {
        dataPtr[i] = axes[i];
    }
    return holder;
}
} // namespace

class EuclideanNormInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "EuclideanNormInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "EuclideanNormInfershape TearDown" << std::endl; }
};

TEST_F(EuclideanNormInfershape, infershape_keepdims_false_reduce_last)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // x shape = (4, 64)，axes = [1] → 输出 = (4,)
    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor({1});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = false;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 1U);
    EXPECT_EQ(out->GetDim(0), 4);
}

TEST_F(EuclideanNormInfershape, infershape_keepdims_true_reduce_last)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // x shape = (4, 64)，axes = [-1]（归一化为 1），keep_dims=true → 输出 = (4, 1)
    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor({-1});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = true;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 2U);
    EXPECT_EQ(out->GetDim(0), 4);
    EXPECT_EQ(out->GetDim(1), 1);
}

TEST_F(EuclideanNormInfershape, infershape_invalid_duplicate_axes)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape outShape;
    // axes = [1, 1] → 重复，应当失败
    auto axesHolder = MakeAxesConstTensor({1, 1});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = false;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
TEST_F(EuclideanNormInfershape, infershape_scalar_keepdims_true_stays_scalar)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{}, {}};
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor({});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = true;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 0U);
}

TEST_F(EuclideanNormInfershape, infershape_empty_axes_identity)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // axes=[]（空张量）→ 无归约轴：y = x = (4, 64)，keep_dims 不生效
    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor({});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = true;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 2U);
    EXPECT_EQ(out->GetDim(0), 4);
    EXPECT_EQ(out->GetDim(1), 64);
}

TEST_F(EuclideanNormInfershape, infershape_empty_axes_zero_dim_identity)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // axes=[] + x 含 0 维（issue #25 场景 c_s_021）→ y = x = (1,0,1,1,1,1)，0 元素输出
    // 修复前误判 full reduce → y 标量，与 0 字节 golden 输出错配导致 kernel 越界写
    gert::StorageShape xShape = {{1, 0, 1, 1, 1, 1}, {1, 0, 1, 1, 1, 1}};
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor({});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = false;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 6U);
    EXPECT_EQ(out->GetDim(0), 1);
    EXPECT_EQ(out->GetDim(1), 0);
    EXPECT_EQ(out->GetDim(2), 1);
    EXPECT_EQ(out->GetDim(3), 1);
    EXPECT_EQ(out->GetDim(4), 1);
    EXPECT_EQ(out->GetDim(5), 1);
}

// ────────────────────────────────────────────────────────────────────────────
// 用例 7（FR-09 看护）：pattern 轴数上限两门一致化（MAX_PATTERN_RANK=9）
//   rank-10 交替归约（预处理后 pattern=10 > 9）→ infershape 拒绝（修复前放行，两门不一致）；
//   rank-9 交替归约（pattern=9 达上限）→ 放行；
//   rank-10 全归约（合轴后 pattern=2）→ 放行（限制对象是交替段数，非原始 rank）。
// ────────────────────────────────────────────────────────────────────────────
TEST_F(EuclideanNormInfershape, infershape_rank10_alternating_rejected)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const std::vector<int64_t> shape10 = {2, 3, 2, 3, 2, 3, 2, 3, 2, 3};
    const std::vector<int32_t> axesAlt10 = {1, 3, 5, 7, 9};
    {
        gert::StorageShape xShape = {{}, {}};
        xShape.MutableStorageShape().SetDimNum(shape10.size());
        xShape.MutableOriginShape().SetDimNum(shape10.size());
        for (size_t i = 0; i < shape10.size(); ++i) {
            xShape.MutableStorageShape().SetDim(i, shape10[i]);
            xShape.MutableOriginShape().SetDim(i, shape10[i]);
        }
        gert::StorageShape outShape;
        auto axesHolder = MakeAxesConstTensor(axesAlt10);
        auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());
        auto holder = gert::InferShapeContextFaker()
                          .SetOpType("EuclideanNorm")
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                          .OutputShapes({&outShape})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                          .Build();
        EXPECT_NE(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    }
    {
        // rank-9 交替（pattern=9 达上限）→ 放行
        const std::vector<int64_t> shape9 = {2, 3, 2, 3, 2, 3, 2, 3, 2};
        const std::vector<int32_t> axesAlt9 = {1, 3, 5, 7};
        gert::StorageShape xShape = {{}, {}};
        xShape.MutableStorageShape().SetDimNum(shape9.size());
        xShape.MutableOriginShape().SetDimNum(shape9.size());
        for (size_t i = 0; i < shape9.size(); ++i) {
            xShape.MutableStorageShape().SetDim(i, shape9[i]);
            xShape.MutableOriginShape().SetDim(i, shape9[i]);
        }
        gert::StorageShape outShape;
        auto axesHolder = MakeAxesConstTensor(axesAlt9);
        auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());
        auto holder = gert::InferShapeContextFaker()
                          .SetOpType("EuclideanNorm")
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                          .OutputShapes({&outShape})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                          .Build();
        EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    }
    {
        // rank-10 全归约（合轴后 pattern=2）→ 放行
        const std::vector<int64_t> shape10b = {2, 3, 2, 3, 2, 3, 2, 3, 2, 3};
        const std::vector<int32_t> axesFull10 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        gert::StorageShape xShape = {{}, {}};
        xShape.MutableStorageShape().SetDimNum(shape10b.size());
        xShape.MutableOriginShape().SetDimNum(shape10b.size());
        for (size_t i = 0; i < shape10b.size(); ++i) {
            xShape.MutableStorageShape().SetDim(i, shape10b[i]);
            xShape.MutableOriginShape().SetDim(i, shape10b[i]);
        }
        gert::StorageShape outShape;
        auto axesHolder = MakeAxesConstTensor(axesFull10);
        auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());
        auto holder = gert::InferShapeContextFaker()
                          .SetOpType("EuclideanNorm")
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                          .OutputShapes({&outShape})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                          .Build();
        EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// 用例 8（FR-09 看护，T13）：CountPatternAxesAfterPreprocess 全 1 退化两子分支
//   x=(1,1) axes=[]：① 全 1 轴去空后保留 A=1 占位（DropSizeOneAxes 尽删后的占位子分支）；
//   ② 纯 A 全退化 [1] 末尾补 R=1（无 R 轴增广的 [1] 特例子分支）→ pattern=[A=1,R=1]
//   （axisNum=2 在 [kMinAxisNum, MAX_PATTERN_RANK] 域内放行）→ y = (1,1) 恒等。
// ────────────────────────────────────────────────────────────────────────────
TEST_F(EuclideanNormInfershape, infershape_all_one_empty_axes_pattern_count)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    // x shape = (1,1)（全 1），axes = []（空张量）→ 无归约轴：y = x = (1,1)
    gert::StorageShape xShape = {{1, 1}, {1, 1}};
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor({});
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());

    bool keepDims = true;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(keepDims)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 2U);
    EXPECT_EQ(out->GetDim(0), 1);
    EXPECT_EQ(out->GetDim(1), 1);
}

// ────────────────────────────────────────────────────────────────────────────
// 用例 9（C04 看护，检视修复轮）：空 tensor 高交替段数与 tiling 同判
//   x=(0,2,0,2,0,2,0,2,0,2)+axes={1,3,5,7,9}（A 轴全 0 → tiling EMPTY_A 早退路径，
//   pattern 轴数门不适用）：修复前 FR-09 门无条件生效（去 1/合轴后 pattern=10>9）
//   误拒（可用性回退——修前该输入端到端正确）；修复后镜像 tiling 空 tensor 旁路
//   跳过轴数门 → GRAPH_SUCCESS，y=(0,0,0,0,0)（归约掉全部值 2 的轴，保留 5 根
//   0 长 A 轴 → 0 元素输出，与 tiling 同判）。
// ────────────────────────────────────────────────────────────────────────────
TEST_F(EuclideanNormInfershape, infershape_empty_tensor_high_alternation_accepted)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const std::vector<int64_t> xDims = {0, 2, 0, 2, 0, 2, 0, 2, 0, 2};
    const std::vector<int32_t> axesAlt = {1, 3, 5, 7, 9};
    gert::StorageShape xShape = {{}, {}};
    xShape.MutableStorageShape().SetDimNum(xDims.size());
    xShape.MutableOriginShape().SetDimNum(xDims.size());
    for (size_t i = 0; i < xDims.size(); ++i) {
        xShape.MutableStorageShape().SetDim(i, xDims[i]);
        xShape.MutableOriginShape().SetDim(i, xDims[i]);
    }
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor(axesAlt);
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 5U);
    EXPECT_EQ(out->GetDim(0), 0);
    EXPECT_EQ(out->GetDim(1), 0);
    EXPECT_EQ(out->GetDim(2), 0);
    EXPECT_EQ(out->GetDim(3), 0);
    EXPECT_EQ(out->GetDim(4), 0);
}

// ────────────────────────────────────────────────────────────────────────────
// 用例 10（C04 看护，检视修复轮）：-1 未知维跳过轴数门（实际段数运行时定）
//   x=(-1,2,-1,2,-1,2,-1,2,-1,2)+axes={1,3,5,7,9}（含未知维）：编译期按占位计数
//   pattern=10>9，但实际段数由运行时形状决定、由 tiling 运行时门兜底——
//   修复后跳过轴数门 → GRAPH_SUCCESS，y=(-1,-1,-1,-1,-1)（归约掉全部值 2 的
//   已知轴，保留 5 根未知维透传）。
// ────────────────────────────────────────────────────────────────────────────
TEST_F(EuclideanNormInfershape, infershape_unknown_dim_high_alternation_skips_gate)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const std::vector<int64_t> xDims = {-1, 2, -1, 2, -1, 2, -1, 2, -1, 2};
    const std::vector<int32_t> axesAlt = {1, 3, 5, 7, 9};
    gert::StorageShape xShape = {{}, {}};
    xShape.MutableStorageShape().SetDimNum(xDims.size());
    xShape.MutableOriginShape().SetDimNum(xDims.size());
    for (size_t i = 0; i < xDims.size(); ++i) {
        xShape.MutableStorageShape().SetDim(i, xDims[i]);
        xShape.MutableOriginShape().SetDim(i, xDims[i]);
    }
    gert::StorageShape outShape;
    auto axesHolder = MakeAxesConstTensor(axesAlt);
    auto* axesTensor = reinterpret_cast<gert::Tensor*>(axesHolder.get());
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(&xShape), static_cast<void*>(axesTensor)})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 5U);
    EXPECT_EQ(out->GetDim(0), -1);
    EXPECT_EQ(out->GetDim(1), -1);
    EXPECT_EQ(out->GetDim(2), -1);
    EXPECT_EQ(out->GetDim(3), -1);
    EXPECT_EQ(out->GetDim(4), -1);
}

// ────────────────────────────────────────────────────────────────────────────
// issue #2 看护：axes 值编译期不可得（tensor 无数据，如经 Unique/GatherNd 运行时产生）
// 时按 axes shape 细化输出 rank。axes 槽位仅给 shape 不给数据（faker StorageShape
// 重载不挂 data → GetData 返回 nullptr）。
// ────────────────────────────────────────────────────────────────────────────

// 用例 11（issue #2 直接复现）：axes 为非常量标量（shape 标量、值运行时产生）
//   x=(4,64) 静态 → 恰好归约一维 → 输出 rank 1、未知维 -1（修复前输出 [-2]）
TEST_F(EuclideanNormInfershape, infershape_axes_value_unknown_scalar_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape axesShape = {{}, {}}; // 标量（rank 0），无数据
    gert::StorageShape outShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<gert::StorageShape*>{&xShape, &axesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 1U);
    EXPECT_EQ(out->GetDim(0), -1);
}

// 用例 12：axes 为非常量定长向量（shape [2] 已知、值未知）
//   x=(2,3,4)（rank 3）→ 归约 2 维 → 输出 rank 1、未知维（-1）
TEST_F(EuclideanNormInfershape, infershape_axes_value_unknown_known_len_vector)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape axesShape = {{2}, {2}}; // 定长 [2]，无数据
    gert::StorageShape outShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<gert::StorageShape*>{&xShape, &axesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 1U);
    EXPECT_EQ(out->GetDim(0), -1);
}

// 用例 13（04~06 回归）：axes 为非常量不定长向量（shape [-1]）
//   归约维数运行时才定 → 输出仍标 unknown rank [-2]，行为不变
TEST_F(EuclideanNormInfershape, infershape_axes_value_unknown_dynamic_len_vector)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape axesShape = {{-1}, {-1}}; // 不定长向量，无数据
    gert::StorageShape outShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<gert::StorageShape*>{&xShape, &axesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 1U);
    EXPECT_EQ(out->GetDim(0), -2);
}

// 用例 14：非常量标量 axes + keep_dims=true → 输出 rank = rank(x)，未知维置 -1
TEST_F(EuclideanNormInfershape, infershape_axes_value_unknown_scalar_shape_keepdims_true)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{4, 64}, {4, 64}};
    gert::StorageShape axesShape = {{}, {}};
    gert::StorageShape outShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<gert::StorageShape*>{&xShape, &axesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 2U);
    EXPECT_EQ(out->GetDim(0), -1);
    EXPECT_EQ(out->GetDim(1), -1);
}

// 用例 15：非常量 axes 元素数 > rank(x) → 输入必非法（互异轴鸽笼原理）
//   → 回退 unknown rank，运行时 tiling 门兜底报错
TEST_F(EuclideanNormInfershape, infershape_axes_value_unknown_n_exceeds_xrank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{2, 2}, {2, 2}};
    gert::StorageShape axesShape = {{3}, {3}}; // [3] > rank(x)=2
    gert::StorageShape outShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<gert::StorageShape*>{&xShape, &axesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDimNum(), 1U);
    EXPECT_EQ(out->GetDim(0), -2);
}

// ────────────────────────────────────────────────────────────────────────────
// issue #2 看护：输出 shape range 推理（InferShapeRange）。axes 值不可得时按
// axes shape range 细化；注：range faker 无法注入带数据的 tensor range，"值可得
// 则不细化"分支由真实 GE 下 const axes 行为看护（shape 侧既有用例覆盖值路径）。
// ────────────────────────────────────────────────────────────────────────────
class EuclideanNormInfershapeRange : public testing::Test {};

// 用例 R1（issue #2 直接复现）：x=(2,2) 静态 + 非常量标量 axes + keep_dims=false
//   → 输出 rank 1，range [2,2]（候选源维 = x 的 dim0/dim1，均为 2）
TEST_F(EuclideanNormInfershapeRange, range_scalar_axes_static_x)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm"), nullptr);
    auto inferShapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape_range;
    ASSERT_NE(inferShapeRangeFunc, nullptr);

    gert::Shape xMin = {2, 2};
    gert::Shape xMax = {2, 2};
    gert::Shape axesMin; // 标量（rank 0）
    gert::Shape axesMax;
    gert::Shape outMin;
    gert::Shape outMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> axesRange(&axesMin, &axesMax);
    gert::Range<gert::Shape> outRange(&outMin, &outMax);

    auto holder = gert::InferShapeRangeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapeRanges({&xRange, &axesRange})
                      .OutputShapeRanges({&outRange})
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeRangeFunc(holder.GetContext<gert::InferShapeRangeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(out->GetMin(), nullptr);
    ASSERT_NE(out->GetMax(), nullptr);
    EXPECT_EQ(out->GetMin()->GetDimNum(), 1U);
    EXPECT_EQ(out->GetMin()->GetDim(0), 2);
    EXPECT_EQ(out->GetMax()->GetDimNum(), 1U);
    EXPECT_EQ(out->GetMax()->GetDim(0), 2);
}

// 用例 R2：x=(3,4,5) 静态 + 非常量定长 [2] axes + keep_dims=false
//   → 输出 rank 1，range [3,5]（唯一输出维可来自 x 任意一维）
TEST_F(EuclideanNormInfershapeRange, range_known_len_vector_axes_static_x)
{
    auto inferShapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape_range;
    ASSERT_NE(inferShapeRangeFunc, nullptr);

    gert::Shape xMin = {3, 4, 5};
    gert::Shape xMax = {3, 4, 5};
    gert::Shape axesMin = {2};
    gert::Shape axesMax = {2};
    gert::Shape outMin;
    gert::Shape outMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> axesRange(&axesMin, &axesMax);
    gert::Range<gert::Shape> outRange(&outMin, &outMax);

    auto holder = gert::InferShapeRangeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapeRanges({&xRange, &axesRange})
                      .OutputShapeRanges({&outRange})
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeRangeFunc(holder.GetContext<gert::InferShapeRangeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(out->GetMin(), nullptr);
    ASSERT_NE(out->GetMax(), nullptr);
    EXPECT_EQ(out->GetMin()->GetDimNum(), 1U);
    EXPECT_EQ(out->GetMin()->GetDim(0), 3);
    EXPECT_EQ(out->GetMax()->GetDimNum(), 1U);
    EXPECT_EQ(out->GetMax()->GetDim(0), 5);
}

// 用例 R3：x=(2,3) 静态 + 非常量标量 axes + keep_dims=true
//   → 输出 rank = rank(x)，每维可能是被保留的归约维(=1)或原维 → [1,2]、[1,3]
TEST_F(EuclideanNormInfershapeRange, range_scalar_axes_static_x_keepdims_true)
{
    auto inferShapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape_range;
    ASSERT_NE(inferShapeRangeFunc, nullptr);

    gert::Shape xMin = {2, 3};
    gert::Shape xMax = {2, 3};
    gert::Shape axesMin;
    gert::Shape axesMax;
    gert::Shape outMin;
    gert::Shape outMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> axesRange(&axesMin, &axesMax);
    gert::Range<gert::Shape> outRange(&outMin, &outMax);

    auto holder = gert::InferShapeRangeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapeRanges({&xRange, &axesRange})
                      .OutputShapeRanges({&outRange})
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .Build();

    EXPECT_EQ(inferShapeRangeFunc(holder.GetContext<gert::InferShapeRangeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(out->GetMin(), nullptr);
    ASSERT_NE(out->GetMax(), nullptr);
    EXPECT_EQ(out->GetMin()->GetDimNum(), 2U);
    EXPECT_EQ(out->GetMin()->GetDim(0), 1);
    EXPECT_EQ(out->GetMin()->GetDim(1), 1);
    EXPECT_EQ(out->GetMax()->GetDimNum(), 2U);
    EXPECT_EQ(out->GetMax()->GetDim(0), 2);
    EXPECT_EQ(out->GetMax()->GetDim(1), 3);
}

// 用例 R4：axes 为非常量不定长向量（range [1]~[3]，n_min≠n_max）
//   → 归约维数不可知，输出 range 不细化（保持默认 rank 0，行为同修复前）
TEST_F(EuclideanNormInfershapeRange, range_dynamic_len_vector_axes_untouched)
{
    auto inferShapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EuclideanNorm")->infer_shape_range;
    ASSERT_NE(inferShapeRangeFunc, nullptr);

    gert::Shape xMin = {4, 64};
    gert::Shape xMax = {4, 64};
    gert::Shape axesMin = {1};
    gert::Shape axesMax = {3};
    gert::Shape outMin;
    gert::Shape outMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> axesRange(&axesMin, &axesMax);
    gert::Range<gert::Shape> outRange(&outMin, &outMax);

    auto holder = gert::InferShapeRangeContextFaker()
                      .SetOpType("EuclideanNorm")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapeRanges({&xRange, &axesRange})
                      .OutputShapeRanges({&outRange})
                      .NodeAttrs({{"keep_dims", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    EXPECT_EQ(inferShapeRangeFunc(holder.GetContext<gert::InferShapeRangeContext>()), ge::GRAPH_SUCCESS);
    auto* out = holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0);
    ASSERT_NE(out, nullptr);
    ASSERT_NE(out->GetMin(), nullptr);
    ASSERT_NE(out->GetMax(), nullptr);
    EXPECT_EQ(out->GetMin()->GetDimNum(), 0U);
    EXPECT_EQ(out->GetMax()->GetDimNum(), 0U);
}
