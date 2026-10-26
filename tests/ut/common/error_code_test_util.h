/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_TESTS_UT_COMMON_ERROR_CODE_TEST_UTIL_H_
#define OPS_NN_TESTS_UT_COMMON_ERROR_CODE_TEST_UTIL_H_

#include <dlfcn.h>
#include <initializer_list>
#include <string>
#include <gtest/gtest.h>

namespace ut_util {
// Read the real ErrorManager through the public GE API without requiring a device context.
inline std::string ConsumeErrorMessage()
{
    static void* opbase = dlopen("libnnopbase.so", RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
    static void* ge = dlopen("libge_runner.so", RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
    EXPECT_NE(opbase, nullptr);
    EXPECT_NE(ge, nullptr);
    if (opbase == nullptr || ge == nullptr) {
        return {};
    }
    using Reader = std::string (*)();
    static auto read = reinterpret_cast<Reader>(dlsym(ge, "_ZN2ge13GEGetErrorMsgEv"));
    EXPECT_NE(read, nullptr);
    return read == nullptr ? std::string{} : read();
}

inline void ExpectSingleError(const char* code, std::initializer_list<const char*> fields)
{
    const auto message = ConsumeErrorMessage();
    testing::Test::RecordProperty("error_message", message);
    SCOPED_TRACE(message);
    const auto first = message.find(code);
    ASSERT_NE(first, std::string::npos);
    EXPECT_EQ(message.find("EZ"), first);
    EXPECT_EQ(message.find("EZ", first + std::string(code).size()), std::string::npos);
    EXPECT_EQ(message.find("EZ9999"), std::string::npos);
    EXPECT_EQ(message.find("EZ9903"), std::string::npos);
    for (const auto* field : fields) {
        EXPECT_NE(message.find(field), std::string::npos) << field;
    }
}
} // namespace ut_util
#endif
