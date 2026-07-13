#include <gtest/gtest.h>
#include <vector>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {
const std::vector<uint32_t> kInputIrInstance{/* fill per IR input */};
const std::vector<uint32_t> kOutputIrInstance{/* fill per IR output */};

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;
} // namespace

class <Op>Tiling : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(<Op>Tiling, case_basic) {
    std::vector<TensorDesc> inputs = {
        // {{{storage_shape}, {origin_shape}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    };
    std::vector<TensorDesc> outputs = {
        // tiling output shapes must be real shapes, not empty placeholders.
    };
    std::vector<OpAttr> attrs = {
        // Copy exact attr names and order from _def.cpp.
    };

    optiling::<Op>CompileInfo compileInfo{};
    gert::TilingContextPara para(
        "<OpName>", inputs, outputs, attrs, kInputIrInstance, kOutputIrInstance,
        &compileInfo, "Ascend910B", 1U, 196608ULL, 8192);

    uint64_t expectTilingKey = 0UL; // Replace after checking current op key rule.
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectTilingKey);
}
