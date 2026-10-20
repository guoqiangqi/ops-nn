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
#include <cmath>
#include <iostream>
#include "../../../common/examples/acl_op_runner.h"

// Two frames, one target label: valid paths are [0,1], [1,0], and [1,1].
int main(int argc, char** argv)
{
    example::Runtime runtime;
    try {
        runtime.Init(argc > 1 ? std::stoi(argv[1]) : 0);
        const std::array<float, 4> logProbs = {std::log(0.6F), std::log(0.4F), std::log(0.3F), std::log(0.7F)};
        const int32_t target = 1;
        const int32_t inputLength = 2;
        const int32_t targetLength = 1;
        const float expected = -std::log(0.6F * 0.7F + 0.4F * 0.3F + 0.4F * 0.7F);
        example::Tensor log, targets, inputLengths, targetLengths, output;
        log.Init(ACL_FLOAT, {2, 1, 2}, sizeof(logProbs), logProbs.data());
        targets.Init(ACL_INT32, {1, 1}, sizeof(target), &target);
        inputLengths.Init(ACL_INT32, {1}, sizeof(inputLength), &inputLength);
        targetLengths.Init(ACL_INT32, {1}, sizeof(targetLength), &targetLength);
        output.Init(ACL_FLOAT, {1}, sizeof(float));
        example::Attributes attrs;
        example::Check(aclopSetAttrInt(attrs.value, "blank", 0), "blank");
        example::Check(aclopSetAttrString(attrs.value, "reduction", "none"), "reduction");
        example::Check(aclopSetAttrBool(attrs.value, "zero_infinity", 0), "zero_infinity");
        const aclTensorDesc* inputDesc[] = {log.desc, targets.desc, inputLengths.desc, targetLengths.desc};
        const aclDataBuffer* inputBuffers[] = {log.buffer, targets.buffer, inputLengths.buffer, targetLengths.buffer};
        const aclTensorDesc* outputDesc[] = {output.desc};
        aclDataBuffer* outputBuffers[] = {output.buffer};
        example::Check(aclopCompileAndExecute("CtcLoss", 4, inputDesc, inputBuffers, 1, outputDesc, outputBuffers,
                                              attrs.value, ACL_ENGINE_AICORE, ACL_COMPILE_SYS, nullptr, runtime.stream),
                       "CtcLoss");
        example::Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
        float actual = 0;
        output.Read(&actual, sizeof(actual));
        if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-5F) {
            throw std::runtime_error("CtcLoss output does not match enumerated paths");
        }
        std::cout << "CtcLoss example passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
