/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <iostream>
#include "../../../common/examples/acl_op_runner.h"

// Run on a supported Ascend 910B device after installing this operator's OPP package.
int main(int argc, char** argv)
{
    example::Runtime runtime;
    try {
        runtime.Init(argc > 1 ? std::stoi(argv[1]) : 0);
        const std::array<float, 12> input = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        const std::array<int32_t, 2> indices = {2, 0};
        const std::array<float, 8> updates = {20, 21, 22, 23, 30, 31, 32, 33};
        const std::array<float, 12> expected = {30, 31, 32, 33, 4, 5, 6, 7, 20, 21, 22, 23};
        example::Tensor x, i, v, y;
        x.Init(ACL_FLOAT, {3, 4}, sizeof(input), input.data());
        i.Init(ACL_INT32, {2}, sizeof(indices), indices.data());
        v.Init(ACL_FLOAT, {2, 4}, sizeof(updates), updates.data());
        y.Init(ACL_FLOAT, {3, 4}, sizeof(expected));
        const aclTensorDesc* inputDesc[] = {x.desc, i.desc, v.desc};
        const aclDataBuffer* inputBuffers[] = {x.buffer, i.buffer, v.buffer};
        const aclTensorDesc* outputDesc[] = {y.desc};
        aclDataBuffer* outputBuffers[] = {y.buffer};
        example::Check(aclopCompileAndExecute("InplaceUpdate", 3, inputDesc, inputBuffers, 1, outputDesc, outputBuffers,
                                              nullptr, ACL_ENGINE_AICORE, ACL_COMPILE_SYS, nullptr, runtime.stream),
                       "InplaceUpdate");
        example::Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
        std::array<float, 12> actual{};
        y.Read(actual.data(), sizeof(actual));
        if (actual != expected) {
            throw std::runtime_error("InplaceUpdate output does not match row replacement");
        }
        std::cout << "InplaceUpdate example passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
