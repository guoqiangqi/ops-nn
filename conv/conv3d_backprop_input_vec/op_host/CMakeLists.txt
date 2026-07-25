# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.

set(ASCEND_HOST_DIR ${ASCEND_DIR}/compiler/tikcfp/lib)
set(ASCEND_SEC_DIR ${ASCEND_DIR}/compiler/tikcfp/lib)
set(ASCEND_TIKICP_DIR ${ASCEND_DIR}/compiler/tikicp/lib)
set(ASCEND_TBE_DIR ${ASCEND_DIR}/compiler/tbe)
set(ASCEND_OPAPI_DIR ${ASCEND_DIR}/ops/built-in/op_api/lib)

# 头文件路径
include_directories(
    ${ASCEND_DIR}/compiler/tikcfp/include
    ${ASCEND_DIR}/compiler/tikicp/include
    ${ASCEND_DIR}/opp/op_proto/include
    ${ASCEND_DIR}/ops/built-in/op_api/include
    ../op_host
)

# 链接库路径
link_directories(
    ${ASCEND_HOST_DIR}
    ${ASCEND_SEC_DIR}
    ${ASCEND_TIKICP_DIR}
    ${ASCEND_TBE_DIR}
    ${ASCEND_OPAPI_DIR}
)

# 注册算子 host 实现（原型注册 + tiling + shape推导 + aclnn接口）
add_lib_with_name(${OPTYPE} SHARED
    conv3d_backprop_input_vec.cpp
    aclnn_conv3d_backprop_input_vec.cpp
    ${ASCEND_CUSTOM_OPP_PATH}/vendor/${VENDOR_NAME}/op_proto/inc/op_proto.h
)

target_link_libraries(${OPTYPE}
    ascend_host
    ErrorManager
    register
    graph
)
