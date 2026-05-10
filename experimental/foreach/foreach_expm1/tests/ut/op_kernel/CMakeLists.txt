# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(foreach_expm1_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/foreach_expm1_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/foreach_expm1_infershape.cpp
        )
    AddOpTestCase(foreach_expm1 "ascend910B1" "-DDTYPE_X=float" "${foreach_expm1_tiling_files}")
endif()