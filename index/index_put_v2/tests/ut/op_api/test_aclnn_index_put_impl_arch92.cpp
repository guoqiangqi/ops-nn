/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "opdev/platform.h"

static_assert(static_cast<int>(op::SocVersion::ASCEND960) > static_cast<int>(op::SocVersion::ASCEND5162A));
static_assert(static_cast<int>(op::SocVersion::ASCEND960) > static_cast<int>(op::SocVersion::ASCEND910E));
static_assert(static_cast<int>(op::SocVersion::ASCEND960) < static_cast<int>(op::SocVersion::RESERVED_VERSION));

TEST(IndexPutArch92Platform, BothArchitecturesMapToAppended960)
{
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        op::NpuArchManager manager(arch);
        EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), arch);
        EXPECT_EQ(op::GetCurrentPlatformInfo().GetSocVersion(), op::SocVersion::ASCEND960);
        EXPECT_STREQ(op::ToString(op::SocVersion::ASCEND960).GetString(), "Ascend960");
    }
}

TEST(IndexPutArch92Platform, Soc960SelectsDtArchitecture)
{
    op::SocVersionManager manager(op::SocVersion::ASCEND960);
    EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), NpuArch::DAV_9201);
}

TEST(IndexPutArch92Platform, ExistingSocMappingsRemainUnchanged)
{
    {
        op::SocVersionManager manager(op::SocVersion::ASCEND950);
        EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), NpuArch::DAV_3510);
    }
    {
        op::SocVersionManager manager(op::SocVersion::ASCEND910B);
        EXPECT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), NpuArch::DAV_2201);
    }
}
