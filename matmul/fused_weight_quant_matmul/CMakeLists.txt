# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
option(FWQM_ENABLE_950_TEST_CONFIG "Enable 950/350 compatibility verification only" OFF)
# build.sh recreates its cache; this explicit opt-in survives its reconfigure stages.
if ("$ENV{FWQM_ENABLE_950_TEST_CONFIG}" STREQUAL "1")
    set(FWQM_ENABLE_950_TEST_CONFIG ON)
endif()
add_all_modules_sources(ACLNNTYPE aclnn_exclude)
add_kernel_sources(KERNEL_SRC fused_weight_quant_matmul.cpp COMPUTE_UNITS mc62 AUTO_SYNC false)
# 950/350 are compatibility verification targets only. Enable the matching host
# definition FWQM_ENABLE_950_TEST_CONFIG explicitly for a local test package.
if (FWQM_ENABLE_950_TEST_CONFIG)
    target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE FWQM_ENABLE_950_TEST_CONFIG)
    # npu_op_code_gen compiles INTERFACE_SOURCES with its own makefile and does
    # not inherit target definitions. A generated wrapper makes test opt-in
    # explicit without changing the production registration source.
    set(fwqm_test_def "${CMAKE_CURRENT_BINARY_DIR}/fwqm_test_def.cpp")
    file(WRITE "${fwqm_test_def}" "#define FWQM_ENABLE_950_TEST_CONFIG\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/op_host/fused_weight_quant_matmul_def.cpp\"\n")
    get_target_property(fwqm_opdefs ${OPHOST_NAME}_opdef_aclnn_exclude_obj INTERFACE_SOURCES)
    list(REMOVE_ITEM fwqm_opdefs "${CMAKE_CURRENT_SOURCE_DIR}/op_host/fused_weight_quant_matmul_def.cpp")
    list(APPEND fwqm_opdefs "${fwqm_test_def}")
    set_property(TARGET ${OPHOST_NAME}_opdef_aclnn_exclude_obj PROPERTY INTERFACE_SOURCES "${fwqm_opdefs}")
    add_kernel_sources(KERNEL_SRC fused_weight_quant_matmul.cpp COMPUTE_UNITS ascend950 ascend350 AUTO_SYNC false
        OPTIONS "-DFWQM_ENABLE_950_TEST_CONFIG")
endif()
