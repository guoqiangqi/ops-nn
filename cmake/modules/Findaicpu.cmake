# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if(aicpu_FOUND)
  message(STATUS "aicpu has been found")
  return()
endif()

include(FindPackageHandleStandardArgs)
set(MSPROF_HEAD_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/experiment/msprof/
  ${TOP_DIR}/abl/msprof/inc            # compile with ci
)

find_path(MSPROF_INC_DIR
  NAMES toolchain/prof_api.h
  PATHS ${MSPROF_HEAD_SEARCH_PATHS}
)

set(CCE_HEAD_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/experiment/
  ${TOP_DIR}/ace/comop/inc            # compile with ci
)

find_path(CCE_INC_DIR
  NAMES cce/aicpu_engine_struct.h
  PATHS ${CCE_HEAD_SEARCH_PATHS}
)

set(CPU_KERNEL_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/common/
  ${TOP_DIR}/ops-base/include/aicpu_common/context/common    # compile with ci
)

find_path(CPU_KERNEL_DIR
  NAMES cpu_kernel.h
  PATHS ${CPU_KERNEL_SEARCH_PATHS}
)

set(CPU_UTILS_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/common/
  ${TOP_DIR}/inc/aicpu/cpu_kernels                        # compile with ci
  ${TOP_DIR}/asl/ops/cann/ops/built-in/aicpu/context/inc  # compile with ci
)

find_path(CPU_UTILS_DIR
  NAMES cpu_kernel_utils.h
  PATHS ${CPU_UTILS_SEARCH_PATHS}
)

set(CPU_NODE_DEF_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/cpu_proto/
  ${TOP_DIR}/inc/aicpu/cpu_kernels                        # compile with ci
  ${TOP_DIR}/asl/ops/cann/ops/built-in/aicpu/context/inc  # compile with ci
)

find_path(CPU_NODE_DEF_DIR
  NAMES cpu_node_def.h
  PATHS ${CPU_NODE_DEF_SEARCH_PATHS}
)

set(CPU_STATUS_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/utils/
  ${TOP_DIR}/asl/ops/cann/ops/built-in/aicpu/impl/utils     # compile with ci
)

find_path(CPU_STATUS_DEF_DIR
  NAMES status.h
  PATHS ${CPU_STATUS_SEARCH_PATHS}
)

set(CPU_EIGEN_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/
  ${TOP_DIR}/asl/ops/cann/ops/built-in/aicpu/impl            # compile with ci
)

find_path(CPU_EIGEN_DIR
  NAMES utils/eigen_tensor.h
  PATHS ${CPU_EIGEN_SEARCH_PATHS}
)

set(CPU_LOG_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/utils/
  ${TOP_DIR}/asl/ops/cann/ops/built-in/aicpu/impl/utils      # compile with ci
)

find_path(CPU_LOG_DIR
  NAMES log.h
  PATHS ${CPU_LOG_SEARCH_PATHS}
)

message(STATUS "Found aicpu include:${MSPROF_INC_DIR}, ${CCE_INC_DIR},
               ${CPU_KERNEL_DIR}, ${CPU_UTILS_DIR}, ${CPU_NODE_DEF_DIR},
               ${CPU_STATUS_DEF_DIR}, ${CPU_EIGEN_DIR}, ${CPU_LOG_DIR}")
set(AICPU_INC_DIRS ${MSPROF_INC_DIR} ${CCE_INC_DIR} ${CPU_KERNEL_DIR}
                   ${CPU_UTILS_DIR} ${CPU_NODE_DEF_DIR} ${CPU_STATUS_DEF_DIR}
                   ${CPU_EIGEN_DIR}  ${CPU_LOG_DIR})
