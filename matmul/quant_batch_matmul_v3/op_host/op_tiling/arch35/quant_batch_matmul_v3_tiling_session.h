/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_tiling_session.h
 * \brief
 */

#pragma once

#include <cstdint>

namespace optiling {

class QuantBatchMatmulV3TilingSession {
private:
    static uint64_t& SessionIdStorage()
    {
        static thread_local uint64_t sessionId = 0ULL;
        return sessionId;
    }

    static uint64_t NewSessionId()
    {
        static thread_local uint64_t sessionCounter = 0ULL;
        ++sessionCounter;
        if (sessionCounter == 0ULL) {
            ++sessionCounter;
        }
        return sessionCounter;
    }

public:
    class Guard {
    public:
        Guard() : previousSessionId_(SessionIdStorage())
        {
            SessionIdStorage() = NewSessionId();
        }

        ~Guard()
        {
            SessionIdStorage() = previousSessionId_;
        }

        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;

    private:
        uint64_t previousSessionId_ = 0ULL;
    };

    static uint64_t GetCurrentId()
    {
        return SessionIdStorage();
    }
};

} // namespace optiling
