message(STATUS "=== Debug: start ops.norm.lp_norm_update.op_host.CMakeLists.txt ")

# adv_api/math/power_tiling.h 所在路径（OP_TILING_INCLUDE 默认未包含）
set(LP_NORM_UPDATE_ASC_INCLUDE ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include)
list(APPEND OP_TILING_INCLUDE ${LP_NORM_UPDATE_ASC_INCLUDE})

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE lp_norm_update ACLNNTYPE aclnn_exclude COMPUTE_UNIT ascend950 TILING_DIR arch35)

# add_tiling_modules 只在 target 首次创建时设 OP_TILING_INCLUDE（func.cmake:135），
# 若 target 已被其他算子先创建则跳过，导致本算子 tiling 源码找不到 adv_api 头文件。
# 此处无条件补设（target 已存在时 target_include_directories 是追加，不报错）。
if(TARGET ${OPHOST_NAME}_tiling_obj)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${LP_NORM_UPDATE_ASC_INCLUDE})
endif()
