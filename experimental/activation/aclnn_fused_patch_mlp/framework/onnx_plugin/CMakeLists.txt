# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} plugin_srcs)
if(NOT plugin_srcs)
    return()
endif()

npu_op_library(cust_onnx_parsers ONNX_PLUGIN
    ${plugin_srcs}
)

# ★ 关键修复：直接使用包名，不加 PACKAGE 关键字
# 如果 package_name 变量为空，直接使用字符串 "customize"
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