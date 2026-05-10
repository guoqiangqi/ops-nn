/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file test_aclnn_foreach_expm1.cpp
 * \brief LLT for aclnnForeachExpm1 with INT16/INT8/UINT8 support
 */

#include "aclnnop/aclnn_foreach_expm1.h"
#include "tests/ut/op_test_utils.h"

namespace optest {

class ForeachExpm1Test : public OpTest {
public:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(ForeachExpm1Test, basic_test_float32)
{
    auto x = CreateTensor<float>({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
    auto out = CreateTensor<float>({0.0f, 0.0f, 0.0f, 0.0f}, {2, 2});

    auto xList = CreateTensorList({x});
    auto outList = CreateTensorList({out});

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachExpm1GetWorkspaceSize(xList, outList, &workspaceSize, &executor), ACLNN_SUCCESS);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        workspace = Malloc(workspaceSize);
    }
    EXPECT_EQ(aclnnForeachExpm1(workspace, workspaceSize, executor, OpTest::GetStream()), ACLNN_SUCCESS);
    EXPECT_EQ(Wait(), ACLNN_SUCCESS);

    DestroyTensorList(xList);
    DestroyTensorList(outList);
}

} // namespace optest