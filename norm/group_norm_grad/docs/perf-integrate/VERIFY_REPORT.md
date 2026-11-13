<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# 回集成验收结论

实际原工程回集成按明确批准的有限验收变更完成：目标performance_full1保留原严格实测门禁；未优化functional_full80采用设备程序与路由强保真例外。80例独立稳定前后计时仍为 **NOT_PASSED**，耗时、加速比、比率均为null；不宣称80例性能实测通过。

- 目标：可信66原54.7815→实际集成52.0355微秒，下降5.0126%，1.0528×。相同ArgMax256MiB FP16相邻10对协议，55核，首批有效，spread7.7313%；原规则不变。
- 功能：实际原工程TTK静态80/80严格精度及参与输出/workspace哨兵通过，包含40验收子集；完整FP32目标三输出100%匹配，新1101/55核；新1101与原101同进程复用buffer混序30次均通过。
- 80例保真：新编.o与完整metadata均80/80字节一致，完整CPU tiling对象及实际after grid/workspace匹配；仅keys104共39、105共36、500共5，无新1101。before历史静态40有已归档证据，其余40不声称静态执行；原dynamic80实际精度覆盖与CPU编译80分别记录。
- 身份/保护：原仓构建、官方工作区安装、host加载、生成源和二进制闭环；公开API/proto/推导/配置保持可信66。新路径仅完整Ascend950PR_9579/指定shape+FP32/alloutputs/资源布局，其他SoC仅静态隔离保持，未宣称动态验证。
- 最终原工程source/safety、model、带postprocess与execution identity的runtime、implementation conformance门禁通过。整体通过表示本次明确审批后的合同满足，不改变组件严格计时未通过事实。

2026-11-13 19:46:26 UTC，工作流request_review针对“精确80例以强保真替代独立稳定计时、保留NOT_PASSED/null、目标原门禁不变”返回“人工已认可，请继续。”。真实交互收据SHA256为`3e6a4261b536524a541ce9540b75b71c93665d8d8eadaf72036cfdf2e496ff63`。工具未返回独立签名server event ID；按主代理对实际人工review交互的记录验收，不伪造用户聊天原话或签名。

功能库存初始application80仅15例spread有效；一次65例重试增加15例，最终30有效/50无效。native v1有20例各10条raw（19例完整回执、1例边界无exitcode），0例spread有效；余60未采，after80 native未采。地址复用4槽仅1有效、warmup10/100两槽均无效、连续队列4槽仅1有效，未据此放宽10%门槛或选快数据。全部原始资料保留，80例没有伪造性能CSV/ratio1.0。

实际root审计文件随任务交付于`perf_run/integration`：`execution-identity.final.json`、`postprocess-performance-Ascend950PR_9579.json`、`schedule-check.final-model.json`、`schedule-check.final-runtime.json`、`scheme-conformance-gate.final.json`，以及原功能/目标/序列/安全收据。`noop-audit/complete-noop-evidence.json`含全80路径/SHA/字段；`EXPLICIT_REVIEW_APPROVAL.json`记录授权；metrology-final稳定性总报告与314项工件索引记录所有计时限界。详细性能及复现入口见[PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md)。

限制：TTK --no-memory-check仅跳host容量门禁，未启用深度UB插桩；NoOp不证明host/API延迟或相同物理HBM地址；目标application未证明逐launch满频/锁频；其他SKU无本次上板结果。最终提交前由主代理对全部改动重新pre-commit及fresh OAT，不跳过校验。
