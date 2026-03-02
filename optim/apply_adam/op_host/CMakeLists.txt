message(STATUS "=== Debug: start ops.optim.apply_adam.op_host.CMakeLists.txt ")
set(TILING_DIR "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE apply_adam ACLNNTYPE aclnn_inner)