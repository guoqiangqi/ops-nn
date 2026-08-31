/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "file_utils.h"
namespace RuntimeKb {
void CreateEmptyFile(const std::string file_path)
{
    std::fstream file(file_path, std::ios::out | std::ios::trunc);
    file.close();
}

class FileUtilsTest : public testing::Test
{
protected:
    void SetUp()
    {
        CreateEmptyFile(test_file);
    }
    void TearDown() {}
    const std::string test_file = "/tmp/ascend310P3.json";
};

TEST_F(FileUtilsTest, OpenWithSafePermissionTest)
{
    std::fstream fs;
    auto ret = FileUtils::OpenWithSafePermission(fs, "", std::ios::in);
    EXPECT_EQ(ret, FAILED);
    ret = FileUtils::OpenWithSafePermission(fs, test_file, std::ios::in | std::ios::out);
    EXPECT_EQ(ret, SUCCESS);
}

TEST_F(FileUtilsTest, IsFileExistTest)
{
    auto ret = FileUtils::IsFileExist("");
    EXPECT_FALSE(ret);
    ret = FileUtils::IsFileExist(test_file);
    EXPECT_TRUE(ret);
}

TEST_F(FileUtilsTest, IsFileAccessedWithSafePermissionTest)
{
    auto ret = FileUtils::IsFileAccessedWithSafePermission("");
    EXPECT_FALSE(ret);
    std::string repo_path = "/tmp/empty/bad";
    ret = FileUtils::IsFileAccessedWithSafePermission(repo_path);
    EXPECT_FALSE(ret);
    ret = FileUtils::IsFileAccessedWithSafePermission(test_file);
    EXPECT_TRUE(ret);
}
} // namespace RuntimeKb
