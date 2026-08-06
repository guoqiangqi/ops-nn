# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it
# under the terms of the CANN Open Software License Agreement Version 2.0.
# ----------------------------------------------------------------------------
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                   OPTYPE common ACLNNTYPE aclnn_exclude DISABLE_IN_OPP TRUE)
