#include <gtest/gtest.h>
#include <vector>
#include "infer_shape_context_faker.h"
#include "infer_shape_case_executor.h"

namespace {
const std::vector<uint32_t> kInputIrInstance{/* fill per IR input */};
const std::vector<uint32_t> kOutputIrInstance{/* fill per IR output */};

using TensorDesc = gert::InfershapeContextPara::TensorDescription;
using OpAttr = gert::InfershapeContextPara::OpAttr;
} // namespace

class <Op>Proto : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(<Op>Proto, case_basic) {
    std::vector<TensorDesc> inputs = {
        // {{{storage_shape}, {origin_shape}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        // {{}, {}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<OpAttr> attrs = {
        // {"attr_name", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
    };

    gert::InfershapeContextPara para("<OpName>", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance);
    std::vector<gert::Shape> expectShapes = {
        // gert::Shape({}),
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectShapes);
}
