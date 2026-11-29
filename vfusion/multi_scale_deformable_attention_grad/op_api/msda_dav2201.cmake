# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# 910B 与 910_93 共用 dav-2201 设备代码，运行时再按当前设备和形状分派。
if(TARGET msda_dav2201_device OR ENABLE_TEST OR ENABLE_STATIC OR NO_ACLNN
   OR NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG
   OR (NOT "ascend910b" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT))
    return()
endif()

get_filename_component(msda_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(msda_kernel "${msda_root}/op_kernel/msda_dav2201.asc")
set(msda_object "${CMAKE_CURRENT_BINARY_DIR}/msda_dav2201_device.o")
add_custom_command(
    OUTPUT "${msda_object}"
    COMMAND "${ASCEND_CANN_PACKAGE_PATH}/bin/bisheng" -x asc --npu-arch=dav-2201 --cce-auto-sync=off
            -O2 -std=c++17 -fPIC -c "${msda_kernel}" -o "${msda_object}"
    DEPENDS "${msda_kernel}" "${msda_root}/op_kernel/msda_launch.h" "${msda_root}/op_kernel/msda_tiled.h"
            "${msda_root}/op_kernel/msda_aligned.h" "${msda_root}/op_kernel/msda_cached.h"
    VERBATIM
)
add_library(msda_dav2201_device STATIC "${msda_object}")
set_target_properties(msda_dav2201_device PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(msda_dav2201_device PUBLIC ascendc_runtime)
set_property(GLOBAL APPEND PROPERTY OPS_NN_OPAPI_DEVICE_LIBRARIES msda_dav2201_device)

# 单独选择前向时也需要公共分派。两边均选择时 CMake 对相同的绝对源路径去重。
target_sources(${OPHOST_NAME}_opapi_obj PRIVATE "${msda_root}/op_api/msda_dav2201.cpp")
target_compile_definitions(${OPHOST_NAME}_opapi_obj PRIVATE CANN_MSDA_DAV2201)
