# The generated kernel uses explicit synchronization and is limited to
# Ascend950/A5.
add_kernel_sources(
    KERNEL_SRC kvarn_store_tile_k_kernel.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false)
