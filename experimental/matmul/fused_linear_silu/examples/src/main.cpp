/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "common.h"
#include "op_runner.h"

#include <exception>

int main()
{
    try {
        return RunFusedLinearSiluExample();
    } catch (const std::exception &e) {
        ERROR_LOG("%s", e.what());
        return 1;
    }
}
