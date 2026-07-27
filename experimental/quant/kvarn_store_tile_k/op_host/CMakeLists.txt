# The flat op_host directory contains all tiling sources for Ascend950.
# Generated ACLNN files are produced by the parent ops-nn build.
add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE kvarn_store_tile_k_kernel
    ACLNNTYPE aclnn
    COMPUTE_UNIT ascend950
    TILING_DIR .)
