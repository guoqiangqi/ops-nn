# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""aclnnScaledMaskedSoftmax 的 TTK 测试规范（golden 插件）。

torch 无 scaled_masked_softmax 同名 API，自动映射不可用，须显式编写 golden。
输入序 = aclnnScaledMaskedSoftmaxGetWorkspaceSize 形参序（不含
workspaceSize/executor）：(x, mask, scale, fixedTriuMask)，out 为框架分配的
输出张量。golden 逻辑移植自 atk 用例的 executor_aclnnScaledMaskedSoftmax.py。

加载：

    python3 -m ttk aclnn -i ttk_aclnnScaledMaskedSoftmax.csv --plugin golden.py
"""

import torch

__spec__ = {"aclnnScaledMaskedSoftmax": "AclnnScaledMaskedSoftmaxTestSpec"}


class AclnnScaledMaskedSoftmaxTestSpec:
    def golden(self, x, mask, scale, fixedTriuMask, out=None, **kwargs):
        scale = float(scale)
        if x.dtype == torch.float16:
            scaled_x = x * scale
            fill = torch.finfo(torch.float16).min
        else:
            scaled_x = x.to(torch.float32) * scale
            fill = torch.finfo(torch.float32).min
        masked_x = scaled_x.masked_fill(mask.to(torch.bool), fill)
        y = torch.nn.Softmax(dim=-1)(masked_x)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return [y]
