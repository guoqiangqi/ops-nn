/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../swiglu_group_quant/examples/swiglu_quant_example_utils.h"
#include "aclnnop/aclnn_swiglu_group_quant_with_dual_axis.h"

using SwigluExample::CheckHardwareSupport;
using SwigluExample::Numel;

int main()
{
    int status = ACL_SUCCESS;
    {
        SwigluExample::Session session(status);
        try {
            session.Init(0);
            if (!CheckHardwareSupport("SwigluGroupQuantWithDualAxis")) {
                std::cout << "\n=== Test SKIPPED (hardware not supported) ===" << std::endl;
                return ACL_SUCCESS;
            }
            const std::vector<int64_t> xShape{64, 128};
            const std::vector<int64_t> yShape{64, 64};
            const std::vector<int64_t> scale1Shape{64, 1, 2};
            const std::vector<int64_t> scale2Shape{1, 64, 2};
            std::vector<uint16_t> xHost(Numel(xShape), 0x3C00);
            std::vector<uint8_t> yHost(Numel(yShape), 0);
            std::vector<uint8_t> scale1Host(Numel(scale1Shape), 0);
            std::vector<uint8_t> scale2Host(Numel(scale2Shape), 0);
            std::vector<uint16_t> originHost(Numel(yShape), 0);

            aclTensor* x = session.CreateTensor(xHost, xShape, ACL_FLOAT16);
            aclTensor* y1 = session.CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN);
            aclTensor* s1 = session.CreateTensor(scale1Host, scale1Shape, ACL_FLOAT8_E8M0);
            aclTensor* y2 = session.CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN);
            aclTensor* s2 = session.CreateTensor(scale2Host, scale2Shape, ACL_FLOAT8_E8M0);
            aclTensor* origin = session.CreateTensor(originHost, yShape, ACL_FLOAT16);

            uint64_t workspaceSize = 0;
            auto ret = aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize(x, nullptr, nullptr, ACL_FLOAT8_E4M3FN, 1, 7.0,
                                                                         true, 1.702, 1.0, y1, s1, y2, s2, origin,
                                                                         &workspaceSize, session.ExecutorAddress());
            session.Check(ret, "aclnnSwigluGroupQuantWithDualAxis");
            aclOpExecutor* executor = session.PrepareExecutor();
            void* workspace = session.AllocateWorkspace(workspaceSize);
            ret = aclnnSwigluGroupQuantWithDualAxis(workspace, workspaceSize, executor, session.StreamForLaunch());
            session.Check(ret, "aclnnSwigluGroupQuantWithDualAxis");
            session.Synchronize();

        } catch (const std::exception& error) {
            std::cerr << error.what() << std::endl;
            if (status == ACL_SUCCESS) {
                status = ACL_ERROR_INVALID_PARAM;
            }
        }
    }
    if (status != ACL_SUCCESS) {
        return 1;
    }
    std::cout << "aclnnSwigluGroupQuantWithDualAxis example succeeded" << std::endl;
    return 0;
}
