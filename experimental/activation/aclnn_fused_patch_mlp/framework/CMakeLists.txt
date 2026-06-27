# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ★ 关键修复：从父目录继承 PACKAGE_NAME，如果为空则设置默认值
if(NOT PACKAGE_NAME)
    set(PACKAGE_NAME "custom")
endif()

# ★ 将 PACKAGE_NAME 传递到父作用域，确保子目录能继承
set(PACKAGE_NAME ${PACKAGE_NAME} PARENT_SCOPE)

message(STATUS "[framework] PACKAGE_NAME: ${PACKAGE_NAME}")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tf_plugin")
    add_subdirectory(tf_plugin)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/onnx_plugin")
    add_subdirectory(onnx_plugin)
endif()
