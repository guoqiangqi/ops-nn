#include <iostream>
#include <gtest/gtest.h>
#include <vector>
#include "array_ops.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

class EluGradV2Test : public testing::Test {
protected:
    static void SetUpTestCase() {
      std::cout << "elu_grad_v2 test SetUp" << std::endl;
}

    static void TearDownTestCase() {
      std::cout << "elu_grad_v2 test TearDown" << std::endl;
    }
};

TEST_F(EluGradV2Test, elu_grad_v2_infershape_success_fp16_1) {
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("EluGradV2")->infer_shape;
    gert::StorageShape Shape = {{3, 4}, {3, 4}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&Shape, &Shape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"input_scale", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"is_result", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output_desc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expected_output_shape = {3, 4};
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expected_output_shape));
}
