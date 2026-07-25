# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.

set(ASCEND_KERNEL_DIR ${ASCEND_DIR}/compiler/tikcfp/lib)
set(ASCEND_TBE_DIR ${ASCEND_DIR}/compiler/tbe)

include_directories(
    ${ASCEND_DIR}/compiler/tikcfp/include
    ${ASCEND_DIR}/opp/op_proto/include
)

link_directories(
    ${ASCEND_KERNEL_DIR}
)

# 编译 kernel 侧代码为二进制 .o 文件
# 实际工程中通过 msopgen 生成的 build 框架处理
# 这里仅作示意：kernel 代码需要毕昇编译器编译

add_custom_target(kernel_${OPTYPE}
    COMMAND ${ASCEND_DIR}/compiler/bin/ascendc 
        -I ${ASCEND_DIR}/compiler/tikcfp/include
        -I ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
        --cce-aicore=${ASCEND_COMPUTE_UNIT}
        -o ${CMAKE_CURRENT_BINARY_DIR}/kernel_${OPTYPE}.o
        ${CMAKE_CURRENT_SOURCE_DIR}/conv3d_backprop_input_vec.cpp
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Compiling kernel ${OPTYPE} for ${ASCEND_COMPUTE_UNIT}"
)
