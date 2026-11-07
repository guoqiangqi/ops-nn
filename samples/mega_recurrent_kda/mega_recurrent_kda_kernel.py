# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通用 S4 流水编排，连接按阶段投影与完整行块发布。"""

from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.sync import global_sync_all, onchip_rewind


class _S4StagedPipeline:
    """三个阶段对象由各 TP 创建，统一维护阶段间的同步边界。"""

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb,
        wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay,
        conv, indices, accepted, wc, scale, lower, eps, rows, width, policy, output_rows):
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, indices, accepted, wc, rows, width, policy)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.auxiliary.execute(decay, beta, fa, x, wa, wb, wbeta, output_rows, policy)
        self.backend.execute(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias,
            initial, replay_u, replay_k, replay_decay, scale, lower, eps, output_rows, policy)
