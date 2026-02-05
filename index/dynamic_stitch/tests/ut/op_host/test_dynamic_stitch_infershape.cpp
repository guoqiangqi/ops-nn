#include <gtest/gtest.h>
#include <iostream>
#include "op_proto_test_util.h"
#include "data_flow_ops.h"
#include "graph/utils/op_desc_utils.h"
#include "common/utils/ut_op_common.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_registry_base.h"
#include "kernel_run_context_facker.h"
#include "runtime/storage_shape.h"
#include "runtime/tensor.h"
#include "runtime/infer_shape_context.h"
#include "runtime/tensor_data.h"

class DynamicStitch : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "DynamicStitch SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "DynamicStitch TearDown" << std::endl;
  }

  template <typename T>
  gert::Tensor * ConstructInputConstTensor(std::unique_ptr<uint8_t[]>&input_tensor_holder,
                                          const vector<T> &const_value, ge::DataType const_dtype,
                                          const gert::StorageShape tensorShape) {
    auto input_tensor = reinterpret_cast<gert::Tensor *>(input_tensor_holder.get());
    gert::Tensor tensor(tensorShape,                               // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}},        // format
                        gert::kFollowing,                          // placement
                        const_dtype,                               //dt
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T *>(input_tensor + 1);
    std::memcpy(tensor_data, &const_value[0], sizeof(T) * const_value.size());
    input_tensor->SetData(gert::TensorData(tensor_data, nullptr));
    return input_tensor;
  }
};

TEST_F(DynamicStitch, DynamicStitch_infershape_test_1)
{
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_shape;
  vector<int32_t> indices = {0, 1};
  gert::StorageShape indicesShape = {{2}, {2}};
  auto indices_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto indices_tensor = ConstructInputConstTensor<int32_t>(indices_input_tensor, indices, ge::DT_INT32, indicesShape);

  vector<int32_t> x = {2, 3};
  gert::StorageShape xShape = {{2}, {2}};
  auto x_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto x_tensor = ConstructInputConstTensor<int32_t>(x_input_tensor, x, ge::DT_INT32, xShape);

  gert::StorageShape output_shape = {{}, {}};

  auto holder = gert::InferShapeContextFaker()
                    .IrInstanceNum({1, 1})
                    .NodeIoNum(2, 1)
                    .InputShapes({indices_tensor, x_tensor})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .Build();

  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(output_shape.GetOriginShape().GetDimNum(), 1);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(0), 2);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_2)
{
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_shape;

  vector<int32_t> indices0 = {6};
  gert::StorageShape indices0Shape = {{}, {}};
  auto indices0_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 1]);
  auto indices0_tensor = ConstructInputConstTensor<int32_t>(indices0_input_tensor, indices0, ge::DT_INT32, indices0Shape);

  vector<int32_t> indices1 = {4, 1};
  gert::StorageShape indices1Shape = {{2}, {2}};
  auto indices1_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto indices1_tensor = ConstructInputConstTensor<int32_t>(indices1_input_tensor, indices1, ge::DT_INT32, indices1Shape);

  vector<int32_t> indices2 = {5, 2, 0, 3};
  gert::StorageShape indices2Shape = {{2, 2}, {2, 2}};
  auto indices2_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 4]);
  auto indices2_tensor = ConstructInputConstTensor<int32_t>(indices2_input_tensor, indices2, ge::DT_INT32, indices2Shape);

  vector<int32_t> x0 = {61, 62};
  gert::StorageShape x0Shape = {{2}, {2}};
  auto x0_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto x0_tensor = ConstructInputConstTensor<int32_t>(x0_input_tensor, x0, ge::DT_INT32, x0Shape);

  vector<int32_t> x1 = {41, 42, 11, 12};
  gert::StorageShape x1Shape = {{2, 2}, {2, 2}};
  auto x1_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 4]);
  auto x1_tensor = ConstructInputConstTensor<int32_t>(x1_input_tensor, x1, ge::DT_INT32, x1Shape);

  vector<int32_t> x2 = {51, 52, 21, 22, 1, 2, 31, 32};
  gert::StorageShape x2Shape = {{2, 2, 2}, {2, 2, 2}};
  auto x2_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 8]);
  auto x2_tensor = ConstructInputConstTensor<int32_t>(x2_input_tensor, x2, ge::DT_INT32, x2Shape);

  gert::StorageShape output_shape = {{}, {}};

  auto holder = gert::InferShapeContextFaker()
                    .IrInstanceNum({3, 3})
                    .NodeIoNum(6, 1)
                    .InputShapes({indices0_tensor, indices1_tensor, indices2_tensor, x0_tensor, x1_tensor, x2_tensor})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(3)}})
                    .Build();

  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(output_shape.GetOriginShape().GetDimNum(), 2);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(0), 7);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(1), 2);
}

TEST_F(DynamicStitch, DynamicStitch_inferDType_test_1) {
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_datatype;
  ge::DataType input_ref = ge::DT_FLOAT;
  ge::DataType output_ref = ge::DT_FLOAT16;

  auto holder = gert::InferDataTypeContextFaker()
                    .IrInstanceNum({1, 1})
                    .NodeIoNum(2, 1)
                    .InputDataTypes({&input_ref, &input_ref})
                    .OutputDataTypes({&output_ref})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .Build();
  auto context = holder.GetContext<gert::InferDataTypeContext>();
  EXPECT_NE(context, nullptr);
  EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
  EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_3) {
  ge::op::DynamicStitch op;
  auto tensor_desc = create_desc_with_ori({-1, -1},
                                             ge::DT_FLOAT16, ge::FORMAT_ND,
                                             {-1, -1},
                                             ge::FORMAT_ND);
  op.create_dynamic_input_indices(2);
  op.create_dynamic_input_x(2);
  op.UpdateDynamicInputDesc("indices", 0, tensor_desc);
  op.UpdateDynamicInputDesc("indices", 1, tensor_desc);
  op.UpdateDynamicInputDesc("x", 0, tensor_desc);
  op.UpdateDynamicInputDesc("x", 1, tensor_desc);
  op.SetAttr("N",1);
  Runtime2TestParam param{{"N"}};
  auto ret = InferShapeTest(op, param);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_4) {
  ge::op::DynamicStitch op;
  auto tensor_desc1 = create_desc_with_ori({2, 3},
                                             ge::DT_INT32, ge::FORMAT_ND,
                                             {2, 3},
                                             ge::FORMAT_ND);
  auto tensor_desc2 = create_desc_with_ori({2},
                                             ge::DT_INT32, ge::FORMAT_ND,
                                             {2},
                                             ge::FORMAT_ND);
  op.create_dynamic_input_indices(2);
  op.create_dynamic_input_x(1);
  op.UpdateDynamicInputDesc("indices", 0, tensor_desc1);
  op.UpdateDynamicInputDesc("indices", 1, tensor_desc2);
  op.UpdateDynamicInputDesc("x", 0, tensor_desc2);
  op.SetAttr("N",1);
  Runtime2TestParam param{{"N"}};
  auto ret = InferShapeTest(op, param);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_5)
{
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_shape;
  vector<int32_t> indices = {-5, -1};
  gert::StorageShape indicesShape = {{2}, {2}};
  auto indices_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto indices_tensor = ConstructInputConstTensor<int32_t>(indices_input_tensor, indices, ge::DT_INT32, indicesShape);

  vector<int32_t> x = {2, 3};
  gert::StorageShape xShape = {{2}, {2}};
  auto x_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto x_tensor = ConstructInputConstTensor<int32_t>(x_input_tensor, x, ge::DT_INT32, xShape);

  gert::StorageShape output_shape = {{}, {}};

  auto holder = gert::InferShapeContextFaker()
                    .IrInstanceNum({1, 1})
                    .NodeIoNum(2, 1)
                    .InputShapes({indices_tensor, x_tensor})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .Build();

  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_6)
{
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_shape;
  vector<int32_t> indices = {5, -1};
  gert::StorageShape indicesShape = {{2}, {2}};
  auto indices_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto indices_tensor = ConstructInputConstTensor<int32_t>(indices_input_tensor, indices, ge::DT_INT32, indicesShape);

  vector<int32_t> x = {2, 3};
  gert::StorageShape xShape = {{2}, {2}};
  auto x_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto x_tensor = ConstructInputConstTensor<int32_t>(x_input_tensor, x, ge::DT_INT32, xShape);

  gert::StorageShape output_shape = {{}, {}};

  auto holder = gert::InferShapeContextFaker()
                    .IrInstanceNum({1, 1})
                    .NodeIoNum(2, 1)
                    .InputShapes({indices_tensor, x_tensor})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .Build();

  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_7)
{
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_shape;
  vector<int32_t> indices = {};
  gert::StorageShape indicesShape = {{0}, {0}};
  auto indices_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 0]);
  auto indices_tensor = ConstructInputConstTensor<int32_t>(indices_input_tensor, indices, ge::DT_INT32, indicesShape);

  vector<int32_t> x = {2, 3};
  gert::StorageShape xShape = {{2}, {2}};
  auto x_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 2]);
  auto x_tensor = ConstructInputConstTensor<int32_t>(x_input_tensor, x, ge::DT_INT32, xShape);

  gert::StorageShape output_shape = {{}, {}};

  auto holder = gert::InferShapeContextFaker()
                    .IrInstanceNum({1, 1})
                    .NodeIoNum(2, 1)
                    .InputShapes({indices_tensor, x_tensor})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .Build();

  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(output_shape.GetOriginShape().GetDimNum(), 1);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(0), 0);
}

TEST_F(DynamicStitch, DynamicStitch_infershape_test_8)
{
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicStitch")->infer_shape;
  vector<int32_t> indices = {};
  gert::StorageShape indicesShape = {{1, 0, 1}, {1, 0, 1}};
  auto indices_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 0]);
  auto indices_tensor = ConstructInputConstTensor<int32_t>(indices_input_tensor, indices, ge::DT_INT32, indicesShape);

  vector<int32_t> x = {};
  gert::StorageShape xShape = {{1, 0, 1, 2, 1}, {1, 0, 1, 2, 1}};
  auto x_input_tensor = std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(int32_t) * 0]);
  auto x_tensor = ConstructInputConstTensor<int32_t>(x_input_tensor, x, ge::DT_INT32, xShape);

  gert::StorageShape output_shape = {{}, {}};

  auto holder = gert::InferShapeContextFaker()
                    .IrInstanceNum({1, 1})
                    .NodeIoNum(2, 1)
                    .InputShapes({indices_tensor, x_tensor})
                    .OutputShapes({&output_shape})
                    .NodeAttrs({{"N", ge::AnyValue::CreateFrom<int64_t>(1)}})
                    .Build();

  EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
  EXPECT_EQ(output_shape.GetOriginShape().GetDimNum(), 3);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(0), 0);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(1), 2);
  EXPECT_EQ(output_shape.GetOriginShape().GetDim(2), 1);
}