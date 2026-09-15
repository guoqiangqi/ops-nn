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

int main()
{
    using namespace IndexCheckGeirV2;
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitializeV2(options) != ge::SUCCESS) {
        return FAILED;
    }
    const bool i32 = RunScenario<int32_t>("static_int32", 0, {3, 5}, {{3, 5}}, ge::DT_INT32);
    const bool i64 = RunScenario<int64_t>("static_int64", 1, {2, 3, 4}, {{2, 3, 4}}, ge::DT_INT64);
    ge::GEFinalizeV2();
    if (!i32 || !i64) {
        return FAILED;
    }
    std::cout << "IndexCheck static GEIR verification PASSED" << std::endl;
    return SUCCESS;
}
