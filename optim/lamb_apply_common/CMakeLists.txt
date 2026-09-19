# 共用目录(非独立算子): 注册后 op_kernel/ 才会被拷入 build/tbe/ascendc/lamb_apply_common,
# 供各 lamb 算子以 "../lamb_apply_common/arch35/xxx.h" 引用(同 index/scatter_reduce_common)。
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
