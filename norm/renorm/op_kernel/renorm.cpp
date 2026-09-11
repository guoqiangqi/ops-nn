/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 */

/*
 * The common custom-kernel build convention resolves the entry as
 * <op_name>.cpp. The A5 implementation remains in renorm_apt.cpp so the
 * A2 and A5 entry sources stay separate without changing shared build rules.
 */
#include "renorm_apt.cpp"
