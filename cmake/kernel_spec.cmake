# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# The SDK owns resource validation and bundling.
set(KERNEL_SPEC_WORK "${CMAKE_BINARY_DIR}/kernel_spec")
set(KERNEL_SPEC_CONFIG "${KERNEL_SPEC_WORK}/kernel_spec_build_config.json")
set(KERNEL_SPEC_INSTALL_SCRIPT "${KERNEL_SPEC_WORK}/install.cmake")
set(KERNEL_SPEC_OUTPUT "${KERNEL_SPEC_WORK}/op_jit/libopjit_nn.so")
set(KERNEL_SPEC_INSTALL_DIR "${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/op_jit/lib/linux/${CMAKE_SYSTEM_PROCESSOR}")
if(ENABLE_CUSTOM)
  set(KERNEL_SPEC_OUTPUT "${KERNEL_SPEC_WORK}/op_jit/libcust_opjit.so")
  set(KERNEL_SPEC_INSTALL_DIR "packages/vendors/${VENDOR_PACKAGE_NAME}/op_impl/ai_core/tbe/op_jit")
endif()
if(KERNEL_SPEC_MODE STREQUAL "None" OR (ENABLE_CUSTOM AND ENABLE_ASC_BUILD))
  return()
endif()
set(KERNEL_SPEC_BUILD_DIR_ENV export ASCENDC_OPS_BUILD_DIR=${CMAKE_BINARY_DIR} &&)
if(NOT KERNEL_SPEC_CMAKE_PATH)
  if(ASCEND_PROJECT_DIR)
    set(KERNEL_SPEC_CMAKE_PATH "${ASCEND_PROJECT_DIR}")
  elseif(ASCEND_CANN_PACKAGE_PATH)
    set(KERNEL_SPEC_CMAKE_PATH "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/tikcpp/ascendc_kernel_cmake")
  endif()
endif()
set(KERNEL_SPEC_BUILDER "${KERNEL_SPEC_CMAKE_PATH}/fwk_modules/util/ascendc_build_kernel_spec.py")
if(NOT EXISTS "${KERNEL_SPEC_BUILDER}")
  message(FATAL_ERROR "Set KERNEL_SPEC_CMAKE_PATH to an SDK CMake directory with Kernel Spec support")
endif()
execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${KERNEL_SPEC_BUILDER}" --help
  RESULT_VARIABLE _builder_status OUTPUT_VARIABLE _builder_help ERROR_VARIABLE _builder_error)
if(NOT _builder_status EQUAL 0 OR NOT _builder_help MATCHES "--output " OR NOT _builder_help MATCHES "--jobs ")
  message(FATAL_ERROR "Kernel Spec requires an SDK with --output and --jobs support. Set KERNEL_SPEC_CMAKE_PATH or use KERNEL_SPEC_MODE=None. ${_builder_error}")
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
# Manifest source paths are relative to the vendor or built-in root.
string(REGEX REPLACE "^(packages/vendors/[^/]+|opp/built-in)/" "" KERNEL_SPEC_IMPL_PREFIX "${IMPL_INSTALL_DIR}")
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
  set(_spec_target ops_nn_kernel_spec)
  if(ENABLE_CUSTOM)
    set(_spec_target ${PACK_CUSTOM_NAME}_kernel_spec)
  endif()
  add_custom_target(${_spec_target}
    COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${KERNEL_SPEC_ADAPTER}" finish "${KERNEL_SPEC_CONFIG}" "${KERNEL_SPEC_WORK}"
    COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${KERNEL_SPEC_BUILDER}"
      --build-config "${KERNEL_SPEC_CONFIG}" --work-dir "${KERNEL_SPEC_WORK}"
      --output "${KERNEL_SPEC_OUTPUT}" --jobs "${KERNEL_SPEC_JOBS}"
      --exporter "${KERNEL_SPEC_EXPORTER}" --cxx "${CMAKE_CXX_COMPILER}" --make "${KERNEL_SPEC_MAKE}"
    BYPRODUCTS "${KERNEL_SPEC_INSTALL_SCRIPT}"
    VERBATIM)
  add_custom_target(kernel_spec_build DEPENDS ${_spec_target})
  install(CODE "
    if(NOT EXISTS \"${KERNEL_SPEC_INSTALL_SCRIPT}\")
      message(FATAL_ERROR \"Kernel Spec resources have not been successfully built\")
    endif()
    set(spec_destination \"\${CMAKE_INSTALL_PREFIX}/${KERNEL_SPEC_INSTALL_DIR}\")
    include(\"${KERNEL_SPEC_INSTALL_SCRIPT}\")
  ")
endfunction()
