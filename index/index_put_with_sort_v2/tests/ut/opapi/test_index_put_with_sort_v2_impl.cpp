/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/index_put_with_sort_v2.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;
class l2_index_put_with_sort_v2_impl_test : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "l2_index_put_with_sort_v2_impl_test SetUp" << std::endl;
  }

  static void TearDownTestCase() { std::cout << "l2_index_put_with_sort_v2_test TearDown" << std::endl; }
};

//
TEST_F(l2_index_put_with_sort_v2_impl_test, l2_index_put_with_sort_v2_impl_test_001) {
  bool unsafe = false;
  bool accumulate = true;
  vector<int64_t> self = {300};
  vector<int64_t> linear_index = {3};
  vector<int64_t> pos_idx = {3};
  vector<int64_t> values = {3};
  vector<int64_t> indexed_sizes = {3};
  vector<int64_t> out = {300};

  auto self_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
  auto linear_index_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
  auto pos_idx_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
  auto values_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
  auto indexed_sizes_desc = TensorDesc(self, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
  auto output_desc = TensorDesc(out, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.01, 0.01);
  
  auto ut = OP_API_UT(IndexPutWithSortV2, INPUT(self_desc, linear_index_desc, pos_idx_desc, values_desc,
                                                indexed_sizes_desc, accumulate, output_desc),  // host api输入
                                               OUTPUT());
  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
