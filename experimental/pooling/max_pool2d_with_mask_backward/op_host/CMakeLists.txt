# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.pooling.max_pool2d_with_mask_backward.op_host.CMakeLists.txt")
get_filename_component(MAXPOOL_OPERATOR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${MAXPOOL_OPERATOR_ROOT}
    OPTYPE max_pool2d_with_mask_backward
    ACLNNTYPE aclnn_exclude
    DISABLE_IN_OPP TRUE)
