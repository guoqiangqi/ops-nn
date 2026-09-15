/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "index_check_geir_v2_common.h"

// RunScenario calls GeSession::RunGraph and prints "Shape, dtype and values PASSED"
// only after each concrete execution succeeds. IndexCheck intentionally has no output tensor.
int main()
{
    using namespace IndexCheckGeirV2;
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitializeV2(options) != ge::SUCCESS) {
        return FAILED;
    }
    const bool minus1 = RunScenario<int32_t>("unknown_dim_minus_1", 0, {-1, -1}, {{2, 3}, {3, 5}, {4, 7}},
                                             ge::DT_INT32);
    const bool minus2 = RunScenario<int64_t>("unknown_rank_minus_2", 1, {-2}, {{8}, {2, 3, 4}, {1, 2, 2, 2}},
                                             ge::DT_INT64);
    ge::GEFinalizeV2();
    if (!minus1 || !minus2) {
        return FAILED;
    }
    std::cout << "IndexCheck dynamic GEIR verification PASSED (-1 and -2)" << std::endl;
    return SUCCESS;
}
