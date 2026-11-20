# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# External CPack script for the impl-only flow.
#
# Runs inside CPack right before the staging tree is packed (single packaging pass):
#   1. rebuild libes_nn.so from the pruned ES generated code;
#   2. prune dependency artifacts from the staging vendor directory in place;
#   3. copy the rebuilt ES library back;
#   4. delegate to the stock makeself script to produce the final .run.
#
# When OPS_NN_SELFONLY_MODE is not "cpack" this file is not used (CPackProperties
# is only written by build_impl_only.sh in impl-only mode).

set(_s "${CMAKE_CURRENT_LIST_DIR}")
set(_cann "$ENV{CANN_HOME}")
if("${_cann}" STREQUAL "")
  set(_cann "$ENV{ASCEND_HOME_PATH}")
endif()
if("${_cann}" STREQUAL "")
  set(_cann "/usr/local/Ascend/cann-9.3.0")
endif()
set(_makeself "${_cann}/compiler/tikcpp/ascendc_kernel_cmake/fwk_modules/makeself.cmake")

if(NOT "$ENV{OPS_NN_SELFONLY_MODE}" STREQUAL "cpack")
  include("${_makeself}")
  return()
endif()

set(_roots "$ENV{OPS_NN_ROOT_OPS}")
set(_shadow "$ENV{OPS_NN_SHADOW}")
set(_vendor_name "$ENV{OPS_NN_VENDOR}")
set(_work "$ENV{OPS_NN_WORK}")
message(STATUS "[selfonly] staging=${CPACK_TEMPORARY_DIRECTORY} roots=${_roots}")

set(_vendor "")
if(NOT "${_vendor_name}" STREQUAL ""
   AND IS_DIRECTORY "${CPACK_TEMPORARY_DIRECTORY}/packages/vendors/${_vendor_name}_nn")
  set(_vendor "${CPACK_TEMPORARY_DIRECTORY}/packages/vendors/${_vendor_name}_nn")
endif()
if("${_vendor}" STREQUAL "")
  file(GLOB _cands "${CPACK_TEMPORARY_DIRECTORY}/packages/vendors/*")
  set(_matched "")
  foreach(_c IN LISTS _cands)
    if(EXISTS "${_c}/version.info" AND IS_DIRECTORY "${_c}/op_proto")
      list(APPEND _matched "${_c}")
    endif()
  endforeach()
  list(LENGTH _matched _n)
  if(_n GREATER 1)
    message(WARNING "[selfonly] multiple candidate vendors (${_n}); pass --vendor_name to disambiguate. Using: ${_matched}")
  endif()
  if(_n GREATER 0)
    list(GET _matched 0 _vendor)
  endif()
endif()

if("${_vendor}" STREQUAL "")
  message(WARNING "[selfonly] vendor dir not found in staging, packing as-is")
  include("${_makeself}")
  return()
endif()

# 1) rebuild the ES library from the pruned generated code
set(_eslib "")
if(EXISTS "${_shadow}/build/es_nn_build/generated_code")
  set(_eslib "${_work}/libes_nn.so")
  execute_process(
    COMMAND bash "${_s}/regenerate_es.sh" "${_shadow}/build" "${_roots}" "${_eslib}"
    RESULT_VARIABLE _es_rc OUTPUT_VARIABLE _es_out ERROR_VARIABLE _es_err)
  if(NOT _es_rc EQUAL 0)
    message(WARNING "[selfonly] ES regeneration failed rc=${_es_rc}: ${_es_err}")
    set(_eslib "")
  endif()
endif()

# 2) prune dependency artifacts in place
execute_process(
  COMMAND python3 "${_s}/prune_vendor_pkg.py" --vendor-dir "${_vendor}" --op "${_roots}"
  RESULT_VARIABLE _prc OUTPUT_VARIABLE _po ERROR_VARIABLE _pe)
if(NOT _prc EQUAL 0)
  message(FATAL_ERROR "[selfonly] prune failed rc=${_prc}: ${_pe}")
endif()

# 2.5) ship the allowed-type list for later auditing
if(DEFINED ENV{OPS_NN_ALLOWED_TYPES_FILE} AND EXISTS "$ENV{OPS_NN_ALLOWED_TYPES_FILE}")
  # install.sh 只拷贝 bin/op_api/op_impl/scripts/version.info，因此必须放进 op_impl 下
  file(MAKE_DIRECTORY "${_vendor}/op_impl/ai_core/tbe")
  file(COPY "$ENV{OPS_NN_ALLOWED_TYPES_FILE}"
       DESTINATION "${_vendor}/op_impl/ai_core/tbe")
endif()

# 3) drop the rebuilt ES library into the vendor tree
if(NOT "${_eslib}" STREQUAL "" AND EXISTS "${_eslib}")
  file(GLOB_RECURSE _es_targets "${_vendor}/libes_nn.so")
  foreach(_t IN LISTS _es_targets)
    execute_process(COMMAND cp -f "${_eslib}" "${_t}")
  endforeach()
endif()

# 4) pack the (already pruned) staging tree
include("${_makeself}")
