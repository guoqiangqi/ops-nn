/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits.h>
#include <unistd.h>

#include <iostream>
#include <memory>
#include <string>

#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"

using namespace std;

class OpHostUtEnvironment : public testing::Environment {
public:
    void SetUp() override
    {
        cout << "Global Environment SetUp." << endl;

        char executablePath[PATH_MAX] = {};
        ssize_t pathLength = readlink("/proc/self/exe", executablePath, sizeof(executablePath) - 1);
        if (pathLength <= 0) {
            cerr << "Failed to resolve the test executable path." << endl;
            return;
        }

        string executable(executablePath, static_cast<size_t>(pathLength));
        size_t separator = executable.find_last_of('/');
        if (separator == string::npos) {
            cerr << "Invalid test executable path: " << executable << endl;
            return;
        }

        string opHostSoPath = executable.substr(0, separator) + "/libhard_swish_grad_op_host_ut_lib.so";
        cout << "Loading op_host .so from: " << opHostSoPath << endl;

        gert::OppSoDesc oppSoDesc({ge::AscendString(opHostSoPath.c_str())}, "op_host_so");
        auto registry = make_shared<gert::OpImplSpaceRegistryV2>();
        if (registry->AddSoToRegistry(oppSoDesc) == ge::GRAPH_FAILED) {
            cerr << "Failed to add .so to registry." << endl;
            return;
        }

        gert::DefaultOpImplSpaceRegistryV2::GetInstance().SetSpaceRegistry(registry);
        cout << "OpImplSpaceRegistryV2 initialized successfully" << endl;
    }

    void TearDown() override
    {
        cout << "Global Environment TearDown" << endl;
    }
};

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    testing::AddGlobalTestEnvironment(new OpHostUtEnvironment());
    return RUN_ALL_TESTS();
}
