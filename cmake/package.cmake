# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#### CPACK to package run #####

# download makeself package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/third_party/makeself-fetch.cmake)

function(pack_custom)
  message(STATUS "System processor: ${CMAKE_SYSTEM_PROCESSOR}")
  if (${CMAKE_SYSTEM_PROCESSOR} MATCHES "x86_64")
    set(ARCH x86_64)
  elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "aarch64|arm64|arm")
    set(ARCH aarch64)
  else()
    message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  set(pack_custom_name "CANN-ops-nn-${VENDOR_NAME}-linux.${ARCH}")
  npu_op_package(${pack_custom_name}
    TYPE RUN
    CONFIG
      ENABLE_SOURCE_PACKAGE True
      ENABLE_BINARY_PACKAGE True
      INSTALL_PATH ${CMAKE_INSTALL_PREFIX}/
      ENABLE_DEFAULT_PACKAGE_NAME_RULE False
  )

  npu_op_package_add(${pack_custom_name}
    LIBRARY
      cust_opapi
      cust_opmaster
      cust_proto
  )
endfunction()

function(pack_built_in)
  #### built-in package ####
  message(STATUS "System processor: ${CMAKE_SYSTEM_PROCESSOR}")
  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
      message(STATUS "Detected architecture: x86_64")
      set(ARCH x86_64)
  elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|arm")
      message(STATUS "Detected architecture: ARM64")
      set(ARCH aarch64)
  else ()
      message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR}")
  endif ()
  # 打印路径
  message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
  message(STATUS "CMAKE_SOURCE_DIR = ${CMAKE_SOURCE_DIR}")
  message(STATUS "CMAKE_BINARY_DIR = ${CMAKE_BINARY_DIR}")

  set(script_prefix ${CMAKE_CURRENT_SOURCE_DIR}/scripts/package/ops_nn/scripts)
  install(DIRECTORY ${script_prefix}/
      DESTINATION ops_nn/script
      FILE_PERMISSIONS
      OWNER_READ OWNER_WRITE OWNER_EXECUTE  # 文件权限
      GROUP_READ GROUP_EXECUTE
      WORLD_READ WORLD_EXECUTE
      DIRECTORY_PERMISSIONS
      OWNER_READ OWNER_WRITE OWNER_EXECUTE  # 目录权限
      GROUP_READ GROUP_EXECUTE
      WORLD_READ WORLD_EXECUTE
  )

  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/scripts/package/release/scripts/
      DESTINATION ops_nn/script
      FILES_MATCHING
      PATTERN "*"
      PATTERN "user_assets.inc" EXCLUDE
      PATTERN "common_uninstall.sh" EXCLUDE
      PATTERN "common_install.sh" EXCLUDE
      PATTERN "cleanup.sh" EXCLUDE
      PATTERN "install.sh" EXCLUDE
      PATTERN "uninstall.sh" EXCLUDE
      PATTERN "prereq_check.bash" EXCLUDE
      PATTERN "prereq_check.csh" EXCLUDE
      PATTERN "prereq_check.fish" EXCLUDE
      PATTERN "setenv.bash" EXCLUDE
      PATTERN "setenv.csh" EXCLUDE
      PATTERN "setenv.fish" EXCLUDE
  )

  set(COMMON_FILES
      ${CMAKE_BINARY_DIR}/delivery/install_common_parser.sh
      ${CMAKE_BINARY_DIR}/delivery/common_func_v2.inc
      ${CMAKE_BINARY_DIR}/delivery/common_func_v3.inc
      ${CMAKE_SOURCE_DIR}/scripts/package/common_installer.inc
      ${CMAKE_SOURCE_DIR}/scripts/package/script_operator.inc
      ${CMAKE_SOURCE_DIR}/scripts/package/version_cfg.inc
  )

  set(PACKAGE_FILES
      ${COMMON_FILES}
      ${CMAKE_SOURCE_DIR}/scripts/package/multi_version.inc
  )
  set(LATEST_MANGER_FILES
      ${COMMON_FILES}
      ${CMAKE_SOURCE_DIR}/scripts/package/release/scripts/common_func.inc
      ${CMAKE_SOURCE_DIR}/scripts/package/release/scripts/version_compatiable.inc
      ${CMAKE_SOURCE_DIR}/scripts/package/release/scripts/check_version_required.awk
  )

  install(FILES ${PACKAGE_FILES}
      DESTINATION ops_nn/script
  )
  install(FILES ${LATEST_MANGER_FILES}
      DESTINATION latest_manager
  )
  install(DIRECTORY ${CMAKE_SOURCE_DIR}/scripts/package/latest_manager/scripts/
      DESTINATION latest_manager
  )
  set(BIN_FILES
      ${CMAKE_SOURCE_DIR}/scripts/package/ops_nn/scripts/prereq_check.bash
      ${CMAKE_SOURCE_DIR}/scripts/package/ops_nn/scripts/prereq_check.csh
      ${CMAKE_SOURCE_DIR}/scripts/package/ops_nn/scripts/prereq_check.fish
      ${CMAKE_SOURCE_DIR}/scripts/package/ops_nn/scripts/setenv.bash
      ${CMAKE_SOURCE_DIR}/scripts/package/ops_nn/scripts/setenv.csh
      ${CMAKE_SOURCE_DIR}/scripts/package/ops_nn/scripts/setenv.fish
  )
  install(FILES ${BIN_FILES}
      DESTINATION ops_nn/bin
  )

  install(FILES ${CMAKE_BINARY_DIR}/delivery/ops_nn/ops_nn/scene.info
      DESTINATION ops_nn
  )

  set(GENERATE_FILELIST_SCRIPT ${CMAKE_SOURCE_DIR}/scripts/package/package.py)
  set(CSV_OUTPUT ${CMAKE_SOURCE_DIR}/build/delivery/filelist.csv)
  message(STATUS "${GENERATE_FILELIST_SCRIPT}")
  execute_process(
      COMMAND python3 ${CMAKE_SOURCE_DIR}/scripts/package/package.py --pkg_name ops_nn --os_arch linux.${ARCH}
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      OUTPUT_VARIABLE result
      ERROR_VARIABLE error
      RESULT_VARIABLE code
      OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  message(STATUS "package.py result: ${code}")
  if (NOT code EQUAL 0)
      message(FATAL_ERROR "Filelist generation failed: ${error}")
  else ()
      message(STATUS "Filelist generated successfully: ${result}")

      if (NOT EXISTS ${CSV_OUTPUT})
          message(FATAL_ERROR "Output file not created: ${CSV_OUTPUT}")
      endif ()
  endif ()
  set(OUT_PUT
      ${CMAKE_SOURCE_DIR}/build/delivery/filelist.csv
      ${CMAKE_SOURCE_DIR}/build/delivery/ops_nn/version.info
  )
  install(FILES
      ${OUT_PUT}
      DESTINATION .
  )
  install(FILES
      ${CMAKE_SOURCE_DIR}/build/delivery/ops_nn/ops_nn/scene.info
      DESTINATION ops_nn)
  # filelist.csv ./script
  # add_dependencies(install generate_filelist)
  # ============= CPack =============
  set(CPACK_PACKAGE_NAME "${PROJECT_NAME}")
  set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
  set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-${CPACK_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}")

  set(CPACK_INSTALL_PREFIX "/")

  set(CPACK_CMAKE_SOURCE_DIR "${CMAKE_SOURCE_DIR}")
  set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")
  set(CPACK_CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
  set(CPACK_CMAKE_CURRENT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  # set(CPACK_COMPONENTS_ALL runtime documentation)
  set(CPACK_SET_DESTDIR ON)
  set(CPACK_GENERATOR External)
  set(CPACK_EXTERNAL_PACKAGE_SCRIPT "${CMAKE_SOURCE_DIR}/cmake/makeself_built_in.cmake")
  set(CPACK_EXTERNAL_ENABLE_STAGING true)
  set(CPACK_PACKAGE_DIRECTORY "${CMAKE_INSTALL_PREFIX}")
  set(CPACK_EXTERNAL_BUILT_PACKAGES_DIR "${CPACK_PACKAGE_DIRECTORY}/_CPack_Packages/Linux/External/${CPACK_PACKAGE_FILE_NAME}")

  message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
  include(CPack)
endfunction()