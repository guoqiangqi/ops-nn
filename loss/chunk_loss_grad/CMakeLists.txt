# ACLNN is shared; Host tiling and kernel sources are isolated by architecture.
add_all_modules_sources(OPTYPE chunk_loss_grad ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ascend910b ascend910_93 ascend950
    TILING_DIR arch22 arch22 arch35)
add_kernel_sources(KERNEL_SRC chunk_loss_grad
    COMPUTE_UNITS ascend910b ascend910_93)
add_kernel_sources(KERNEL_SRC arch35/chunk_loss_grad.cpp
    COMPUTE_UNITS ascend950)
# Blaze/Tensor API headers are supplied by the repository common dependency.
if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    add_ops_compile_options(ChunkLossGrad
        OPTIONS "-gline-tables-only")
endif()
