/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ARCH35_CATLASS_PIPELINE_UTILS_H
#define ARCH35_CATLASS_PIPELINE_UTILS_H

#include "../utils/device_utils.h"
#include "kernel_event.h"

using AscendC::HardEvent;
using AscendC::Hardware;

namespace WeightQuantBatchMatmulV2::Arch35::Catlass {
namespace detail {
template <Hardware Src, Hardware Dst, bool FwdDirect>
DEVICE constexpr HardEvent GetQueEvt()
{
    if (Src == Hardware::GM) {
        if (Dst == Hardware::UB) {
            return FwdDirect ? HardEvent::MTE2_V : HardEvent::V_MTE2;
        } else if (Dst == Hardware::L1) {
            return FwdDirect ? HardEvent::MTE2_MTE1 : HardEvent::MTE1_MTE2;
        }
    } else if (Src == Hardware::UB) {
        if (Dst == Hardware::L1 || Dst == Hardware::GM) {
            return FwdDirect ? HardEvent::V_MTE3 : HardEvent::MTE3_V;
        }
    }
    return HardEvent::MAX;
}

#if defined(__CCE_KT_TEST__)
DEVICE std::string EventToStr(HardEvent event)
{
    if (event == HardEvent::V_MTE2) {
        return "V_MTE2";
    } else if (event == HardEvent::MTE1_MTE2) {
        return "MTE1_MTE2";
    } else if (event == HardEvent::MTE3_V) {
        return "MTE3_V";
    } else if (event == HardEvent::MTE2_V) {
        return "MTE2_V";
    } else if (event == HardEvent::MTE2_MTE1) {
        return "MTE2_MTE1";
    } else if (event == HardEvent::V_MTE3) {
        return "V_MTE3";
    } else {
        ASCENDC_ASSERT(false, { X_LOG("not support"); });
    }
}

DEVICE std::string PipelineToStr(pipe_t pipe)
{
    if (pipe == 0) {
        return "PIPE_S";
    } else if (pipe == 1) {
        return "PIPE_V";
    } else if (pipe == 2) { // PIPE_E 2
        return "PIPE_E";
    } else if (pipe == 3) { // PIPE_MTE1 3
        return "PIPE_MTE1";
    } else if (pipe == 4) { // PIPE_MTE1 4
        return "PIPE_MTE2";
    } else if (pipe == 5) { // PIPE_MTE1 5
        return "PIPE_MTE3";
    } else if (pipe == 6) { // PIPE_MTE1 6
        return "PIPE_FIX";
    } else {
        ASCENDC_ASSERT(false, { X_LOG("not support"); });
    }
}

void ValidateWaitFlag(std::set<std::tuple<HardEvent, int>>& s, HardEvent event, TEventID id)
{
    auto key = std::make_tuple(event, id);
    if (s.find(key) == s.end()) {
        ASCENDC_ASSERT(false, { X_LOG("not found set flag"); });
    }
    s.erase(key);
}

void ValidateSetFlag(std::set<std::tuple<HardEvent, int>>& s, HardEvent event, TEventID id)
{
    auto key = std::make_tuple(event, id);
    if (s.find(key) == s.end()) {
        s.insert(key);
    } else {
        ASCENDC_ASSERT(false, { X_LOG("already in"); });
    }
}

void ValidateConsumeAllEvent(std::set<std::tuple<HardEvent, int>>& s, HardEvent event, TEventID id)
{
    if (!s.empty()) {
        for (auto key : s) {
            std::string strEvent = detail::EventToStr(std::get<0>(key));
            X_LOG("event %s id %d", strEvent.c_str(), std::get<1>(key));
        }
        ASCENDC_ASSERT(false, { X_LOG("not consume all flag"); });
    }
}
#endif

template <HardEvent event>
DEVICE void PrintSetWaitFlag(bool setFlag, uint32_t idx)
{
#if defined(__CCE_KT_TEST__)
    std::string strEvent = EventToStr(event);
    X_LOG("%sFlag<%s>(%d)", setFlag ? "Set" : "Wait", strEvent.c_str(), idx);
#endif
}

} // namespace detail
} // namespace WeightQuantBatchMatmulV2::Arch35::Catlass
#endif