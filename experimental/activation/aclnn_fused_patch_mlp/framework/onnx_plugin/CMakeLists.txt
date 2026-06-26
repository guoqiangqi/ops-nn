# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ★ 关键修复：确保 package_name 有默认值并传递到父作用域
if(NOT package_name)
    set(package_name "customize")
    # 将变量传递到父作用域，确保其他子目录也能使用
    set(package_name "customize" PARENT_SCOPE)
endif()

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} plugin_srcs)
if(NOT plugin_srcs)
    return()
endif()

npu_op_library(cust_onnx_parsers ONNX_PLUGIN
    ${plugin_srcs}
)

# ★ 修复：使用字符串字面量作为备选方案，避免变量为空的问题
# 如果 package_name 仍然为空，直接使用 "customize"
if(NOT package_name)
    npu_op_package_add("customize"
        LIBRARY
            cust_onnx_parsers
    )
else()
    npu_op_package_add(${package_name}
        LIBRARY
            cust_onnx_parsers
    )
endif()