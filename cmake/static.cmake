# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if (TARGET ${OPHOST_NAME}_infer_obj OR TARGET ${OPHOST_NAME}_tiling_obj OR TARGET ${OPHOST_NAME}_aicpu_objs)
    add_library(
        ${OPHOST_NAME}_static STATIC
        $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_aicpu_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_aicpu_objs>>
        $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
        $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
        $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>
    )
    add_custom_command(TARGET ${OPHOST_NAME}_static
                       POST_BUILD
                       COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/build_opp_kernel_static.py
                                        GenerateSymbol -l ${PROJECT_SOURCE_DIR}/build/lib${OPHOST_NAME}_static.a
                                        -s ${PROJECT_SOURCE_DIR}/build/${OPHOST_NAME}.txt
                        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin_tmp)
    target_link_libraries(
        ${OPHOST_NAME}_static
        PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
                c_sec
                -Wl,--no-as-needed
                register
                -Wl,--as-needed
                -Wl,--whole-archive
                rt2_registry_static
                tiling_api
                -Wl,--no-whole-archive
                unified_dlog
                ascendalog
    )
endif()


if (TARGET ${OPHOST_NAME}_opapi_obj OR TARGET opbuild_gen_aclnn_all)
    if (TARGET ${OPHOST_NAME}_opapi_obj)
        target_compile_definitions(${OPHOST_NAME}_opapi_obj PUBLIC ACLNN_WITH_BINARY)
    endif()
    if (TARGET opbuild_gen_aclnn_all)
        target_compile_definitions(opbuild_gen_aclnn_all PUBLIC ACLNN_WITH_BINARY)
    endif()

    add_library(
        ${OPAPI_NAME}_static STATIC
        $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
        $<$<TARGET_EXISTS:opbuild_gen_aclnn_all>:$<TARGET_OBJECTS:opbuild_gen_aclnn_all>>
    )
    add_custom_command(TARGET ${OPAPI_NAME}_static
                    POST_BUILD
                    COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/build_opp_kernel_static.py
                                    GenerateSymbol -l ${PROJECT_SOURCE_DIR}/build/lib${OPAPI_NAME}_static.a
                                    -s ${PROJECT_SOURCE_DIR}/build/${OPAPI_NAME}.txt
                    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin_tmp)
endif()

set(RESOURCE_PATH ${CMAKE_BINARY_DIR}/autogen/${ASCEND_COMPUTE_UNIT}/aclnnop_resource)
file(GLOB RESOURCE_CPP ${RESOURCE_PATH}/*.cpp)
set_source_files_properties(${RESOURCE_CPP} PROPERTIES GENERATED TRUE)

if(RESOURCE_CPP)
    add_library(resource_static OBJECT ${RESOURCE_CPP})
    target_include_directories(resource_static PUBLIC ${OPAPI_INCLUDE})
endif()

set(DST_TARGETS $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
                $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
                $<$<TARGET_EXISTS:${OPHOST_NAME}_aicpu_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_aicpu_objs>>
                $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
                $<$<TARGET_EXISTS:resource_static>:$<TARGET_OBJECTS:resource_static>>
                $<$<TARGET_EXISTS:opbuild_gen_aclnn_all>:$<TARGET_OBJECTS:opbuild_gen_aclnn_all>>
                $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
                $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
                $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>)

set(DEPENDS_TARGETS ${OPHOST_NAME}_infer_obj ${OPHOST_NAME}_tiling_obj ${OPHOST_NAME}_aicpu_objs
                    ${OPHOST_NAME}_opapi_obj resource_static
                    opbuild_gen_aclnn_all opbase_util_objs opbase_infer_objs opbase_tiling_objs )

set(STATIC_PATH ${CMAKE_BINARY_DIR}/static_library_files)
add_custom_target(cann_nn_static ALL
                COMMAND mkdir -p ${STATIC_PATH}/lib64 && rm -fr ${STATIC_PATH}/lib64/libcann_nn_static.a
                COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/util/archive_objects.sh ${DST_TARGETS}
                COMMAND cd ${CMAKE_BINARY_DIR}/bin_tmp && ${CMAKE_AR} qcsP ${STATIC_PATH}/lib64/libcann_nn_static.a ${ASCEND_COMPUTE_UNIT}/*.o || echo "ERROR: There is no kernel."
                DEPENDS ${DST_TARGETS}
                WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/CMakeFiles
                COMMAND_EXPAND_LISTS)

foreach(target_name ${DEPENDS_TARGETS})
    if (TARGET ${target_name})
        add_dependencies(cann_nn_static ${target_name})
    endif()
endforeach()
