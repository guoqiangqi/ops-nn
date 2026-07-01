# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# ----------------------------------------------------------------------------

# V14: The IDE "compile & deploy" button always sets ENABLE_BINARY=TRUE
# on the cmake command line, which subsequent cmake code reads back from
# the cached variable, bypassing our set(CACHE … FORCE).  The only
# reliable way to prevent the parallel asc_opc race is to skip the
# binary generation step entirely by piggy-backing on the build system's
# "EXCLUDE_OPS" mechanism.
set(BUILD_OP_BINARY_MAX_POOL3D OFF)

# This call is the build-system registration point. The parent ops-nn
# project uses it to generate the OP_NAME entry in ops_config.txt.
add_modules_sources(OPTYPE max_pool3d ACLNNTYPE aclnn)
