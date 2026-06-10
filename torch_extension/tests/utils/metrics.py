# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


def calculate_metrics(m, n, k, iterations, elapsed_time):
    avg_latency_ms = elapsed_time / iterations * 1000
    flops = m * n * k * 2 * iterations
    throughput_gflops = flops / elapsed_time / 1e9
    data_size_bytes = (m * k + k * n + m * n) * 2
    bandwidth_gbs = data_size_bytes * iterations / elapsed_time / 1e9
    return {
        "latency_ms": avg_latency_ms,
        "throughput_gflops": throughput_gflops,
        "bandwidth_gbs": bandwidth_gbs,
    }
