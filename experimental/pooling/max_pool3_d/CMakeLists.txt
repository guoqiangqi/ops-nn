# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(MAX_POOL3D_OPAPI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(MAX_POOL3D_OPAPI_SRCS
    ${MAX_POOL3D_OPAPI_DIR}/aclnn_max_pool3_d.cpp
    ${MAX_POOL3D_OPAPI_DIR}/max_pool3_d.cpp)
set(MAX_POOL3D_OPAPI_HEADERS
    ${MAX_POOL3D_OPAPI_DIR}/aclnn_max_pool3_d.h
    ${MAX_POOL3D_OPAPI_DIR}/max_pool3_d.h)

add_opapi_modules()
target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${MAX_POOL3D_OPAPI_SRCS})
target_sources(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE ${MAX_POOL3D_OPAPI_HEADERS})
target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE ${MAX_POOL3D_OPAPI_DIR})

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE max_pool3_d ACLNNTYPE aclnn_exclude)

# Keep custom packages self-contained on a clean build. Generate the per-op
# dispatch table before the package-wide binary index, then install both files.
if(ENABLE_PACKAGE AND ENABLE_CUSTOM)
    foreach(COMPUTE_UNIT ${ASCEND_COMPUTE_UNIT})
        set(MAX_POOL3D_BIN_ROOT "${CMAKE_BINARY_DIR}/binary/${COMPUTE_UNIT}/bin")
        set(MAX_POOL3D_CONFIG_DIR "${MAX_POOL3D_BIN_ROOT}/config/${COMPUTE_UNIT}")
        add_custom_target(max_pool3_d_binary_metadata_${COMPUTE_UNIT} ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory "${MAX_POOL3D_CONFIG_DIR}"
            COMMAND ${CMAKE_COMMAND} -E rm -f "${MAX_POOL3D_CONFIG_DIR}/max_pool3_d.json"
            COMMAND python3
                "${CMAKE_SOURCE_DIR}/scripts/kernel/binary_script/gen_output_json.py"
                "${CMAKE_BINARY_DIR}/tbe/config/${COMPUTE_UNIT}/max_pool3_d/max_pool3_d_binary_high_performance.json"
                "${MAX_POOL3D_BIN_ROOT}/${COMPUTE_UNIT}/max_pool3_d/"
                "${MAX_POOL3D_CONFIG_DIR}/max_pool3_d.json"
            COMMAND python3
                "${CMAKE_SOURCE_DIR}/scripts/kernel/binary_script/gen_binary_info_config.py"
                "${MAX_POOL3D_BIN_ROOT}"
                "${COMPUTE_UNIT}"
            COMMENT "Generating complete MaxPool3D binary metadata for ${COMPUTE_UNIT}"
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}/scripts/kernel/binary_script"
            VERBATIM
        )
        install(
            FILES
                "${MAX_POOL3D_CONFIG_DIR}/binary_info_config.json"
                "${MAX_POOL3D_CONFIG_DIR}/max_pool3_d.json"
            DESTINATION "${BIN_KERNEL_CONFIG_INSTALL_DIR}/${COMPUTE_UNIT}"
        )
    endforeach()
endif()
