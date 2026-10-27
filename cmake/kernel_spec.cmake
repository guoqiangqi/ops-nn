# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# The SDK owns resource validation, bundling and installation entries.
set(KERNEL_SPEC_WORK "${CMAKE_BINARY_DIR}/kernel_spec")
set(KERNEL_SPEC_CONFIG "${KERNEL_SPEC_WORK}/kernel_spec_build_config.json")
set(KERNEL_SPEC_INSTALL_SCRIPT "${KERNEL_SPEC_WORK}/install.cmake")
if(KERNEL_SPEC_MODE STREQUAL "None" OR ENABLE_ASC_BUILD)
  return()
endif()
set(KERNEL_SPEC_BUILD_DIR_ENV export ASCENDC_OPS_BUILD_DIR=${CMAKE_BINARY_DIR} &&)
if(NOT ENABLE_CUSTOM OR NOT ENABLE_PACKAGE OR NOT PACKAGE_TYPE STREQUAL "run" OR
   NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG OR ENABLE_TEST OR ENABLE_STATIC)
  message(FATAL_ERROR "Kernel Spec requires a custom RUN package with dynamic kernel compilation")
endif()
if(NOT KERNEL_SPEC_CMAKE_PATH)
  if(ASCEND_PROJECT_DIR)
    set(KERNEL_SPEC_CMAKE_PATH "${ASCEND_PROJECT_DIR}")
  elseif(ASCEND_CANN_PACKAGE_PATH)
    set(KERNEL_SPEC_CMAKE_PATH "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/tikcpp/ascendc_kernel_cmake")
  endif()
endif()
if(NOT EXISTS "${KERNEL_SPEC_CMAKE_PATH}/fwk_modules/util/ascendc_build_kernel_spec.py")
  message(FATAL_ERROR "Set KERNEL_SPEC_CMAKE_PATH to an SDK CMake directory with Kernel Spec support")
endif()
if(KERNEL_SPEC_EXPORTER AND NOT EXISTS "${KERNEL_SPEC_EXPORTER}")
  message(FATAL_ERROR "KERNEL_SPEC_EXPORTER does not exist: ${KERNEL_SPEC_EXPORTER}")
endif()
if(NOT KERNEL_SPEC_EXPORTER)
  find_program(_KERNEL_SPEC_EXPORTER asc_compile_exporter
    HINTS "${ASCEND_CANN_PACKAGE_PATH}/tools/asc_compile_exporter" "${ASCEND_CANN_PACKAGE_PATH}/bin"
    NO_CMAKE_FIND_ROOT_PATH)
  set(KERNEL_SPEC_EXPORTER "${_KERNEL_SPEC_EXPORTER}")
endif()
if(NOT KERNEL_SPEC_EXPORTER)
  message(FATAL_ERROR "Kernel Spec exporter was not found; set KERNEL_SPEC_EXPORTER")
endif()
find_program(KERNEL_SPEC_MAKE NAMES make gmake NO_CMAKE_FIND_ROOT_PATH)
if(NOT KERNEL_SPEC_MAKE)
  message(FATAL_ERROR "make is required for Kernel Spec packaging")
endif()
set(KERNEL_SPEC_ADAPTER "${OPS_NN_DIR}/scripts/util/kernel_spec_adapter.py")
string(REGEX REPLACE "^packages/vendors/[^/]+/" "" KERNEL_SPEC_IMPL_PREFIX "${IMPL_INSTALL_DIR}")
set(KERNEL_SPEC_MAPS
  --source-map "${ASCEND_KERNEL_SRC_DST}" "${KERNEL_SPEC_IMPL_PREFIX}")
add_custom_target(kernel_spec_prepare
  COMMAND "${CMAKE_COMMAND}" -E rm -f "${KERNEL_SPEC_INSTALL_SCRIPT}"
  COMMAND "${CMAKE_COMMAND}" -E rm -rf "${KERNEL_SPEC_WORK}/input" "${KERNEL_SPEC_WORK}/results"
  VERBATIM)
foreach(_soc IN LISTS ASCEND_COMPUTE_UNIT)
  add_custom_command(TARGET kernel_spec_prepare PRE_BUILD
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${CMAKE_BINARY_DIR}/binary/${_soc}/bin/opc_cmd"
    COMMAND "${CMAKE_COMMAND}" -E rm -f "${CMAKE_BINARY_DIR}/binary/${_soc}/bin/.${_soc}.cleaned.lock"
    VERBATIM)
endforeach()
function(kernel_spec_register OP SOC)
  set_property(GLOBAL APPEND PROPERTY KERNEL_SPEC_TASKS --task "${OP}" "${SOC}")
endfunction()
function(kernel_spec_finalize)
  get_property(_tasks GLOBAL PROPERTY KERNEL_SPEC_TASKS)
  if(NOT EXISTS "${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}")
    file(TOUCH "${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}")
  endif()
  execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${KERNEL_SPEC_ADAPTER}" configure
    --output "${KERNEL_SPEC_CONFIG}" --source-root "${ASCEND_KERNEL_SRC_DST}" --mode "${KERNEL_SPEC_MODE}"
    --opc-config "${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}" ${_tasks} ${KERNEL_SPEC_MAPS}
    RESULT_VARIABLE _config_result)
  if(NOT _config_result EQUAL 0)
    message(FATAL_ERROR "Kernel Spec producer registration failed")
  endif()
  add_custom_target(${PACK_CUSTOM_NAME}_kernel_spec
    COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${KERNEL_SPEC_ADAPTER}" finish "${KERNEL_SPEC_CONFIG}" "${KERNEL_SPEC_WORK}"
    COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${KERNEL_SPEC_CMAKE_PATH}/fwk_modules/util/ascendc_build_kernel_spec.py"
      --build-config "${KERNEL_SPEC_CONFIG}" --work-dir "${KERNEL_SPEC_WORK}"
      --exporter "${KERNEL_SPEC_EXPORTER}" --cxx "${CMAKE_CXX_COMPILER}" --make "${KERNEL_SPEC_MAKE}"
    BYPRODUCTS "${KERNEL_SPEC_INSTALL_SCRIPT}"
    VERBATIM)
  add_custom_target(kernel_spec_build DEPENDS ${PACK_CUSTOM_NAME}_kernel_spec)
  install(CODE "
    if(NOT EXISTS \"${KERNEL_SPEC_INSTALL_SCRIPT}\")
      message(FATAL_ERROR \"Kernel Spec resources have not been successfully built\")
    endif()
    set(spec_destination \"\${CMAKE_INSTALL_PREFIX}/packages/vendors/${VENDOR_PACKAGE_NAME}/op_spec\")
    include(\"${KERNEL_SPEC_INSTALL_SCRIPT}\")
  ")
endfunction()
