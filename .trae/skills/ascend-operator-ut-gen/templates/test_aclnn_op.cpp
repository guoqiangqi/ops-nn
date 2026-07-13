#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_<op>.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class <Op>ApiTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(<Op>ApiTest, case_basic_workspace) {
    // Construct TensorDesc / inputs / outputs according to hand-written aclnn_<op>.cpp.
    // auto x = TensorDesc({...}, ACL_FLOAT16, ACL_FORMAT_ND);
    // auto ut = OP_API_UT(aclnnXxx, INPUT(...), OUTPUT(...));
    // uint64_t workspaceSize = 0;
    // aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    // EXPECT_EQ(ret, ACLNN_SUCCESS);
}
