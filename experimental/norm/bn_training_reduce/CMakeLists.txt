# Copyright (c) 2025 Huawei Technologies Co., Ltd.

set(SUPPORT_COMPUTE_UNIT "ascend910b")
# bn_training_reduce has tiling file directly in op_host
set(SUPPORT_TILING_DIR "op_host")
add_modules_sources(DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE bn_training_reduce ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
foreach(SUB_DIR ${CURRENT_DIRS})
    if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
            add_subdirectory(${SUB_DIR})
        endif()
    endif()
endforeach()
