# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

file(GLOB OPAPI_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/op_api/*.cpp)
if (OPAPI_SRCS)
    add_opapi_modules(${OPAPI_NAME})
    target_sources(${OPAPI_NAME}_opapi_obj PRIVATE ${OPAPI_SRCS})
endif()