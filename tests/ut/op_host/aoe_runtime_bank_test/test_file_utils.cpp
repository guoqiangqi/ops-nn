/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <gtest/gtest.h>
#include "file_utils.h"
namespace RuntimeKb {
void CreateEmptyFile(const std::string file_path) {
  std::fstream file(file_path, std::ios::out | std::ios::trunc);
  file.close();
}

class FileUtilsTest : public testing::Test {
 protected:
  void SetUp() {
    CreateEmptyFile(test_file);
  }
  void TearDown() {
  }
  const std::string test_file = "/tmp/ascend310P3.json";
};

TEST_F(FileUtilsTest, OpenWithSafePermissionTest) {
  std::fstream fs;
  auto ret = FileUtils::OpenWithSafePermission(fs, "", std::ios::in);
  EXPECT_EQ(ret, FAILED);
  ret = FileUtils::OpenWithSafePermission(fs, test_file, std::ios::in | std::ios::out);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(FileUtilsTest, IsFileExistTest) {
  auto ret = FileUtils::IsFileExist("");
  EXPECT_FALSE(ret);
  ret = FileUtils::IsFileExist(test_file);
  EXPECT_TRUE(ret);
}

TEST_F(FileUtilsTest, IsFileAccessedWithSafePermissionTest) {
  auto ret = FileUtils::IsFileAccessedWithSafePermission("");
  EXPECT_FALSE(ret);
  std::string repo_path = "/tmp/empty/bad";
  ret = FileUtils::IsFileAccessedWithSafePermission(repo_path);
  EXPECT_FALSE(ret);
  ret = FileUtils::IsFileAccessedWithSafePermission(test_file);
  EXPECT_TRUE(ret);
}
} // namespace RuntimeKb
