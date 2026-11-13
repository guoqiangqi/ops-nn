<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SoC兼容矩阵

| 原声明build unit | 原源码证据 | 族别/入口 | 本次实测 | 回集成路由与状态 |
|---|---|---|---|---|
| ascend910b | op_host/group_norm_grad_def.cpp:72 | npu-arch DAV2201/legacy group_norm_grad | 无 | 专属源/配置/原函数字节不变；not_verified_preserved_by_isolation |
| ascend910_93 | op_host/group_norm_grad_def.cpp:73 | 与910b同DAV2201/legacy | 无 | 共族事实不等于本任务动态PASS；not_verified_preserved_by_isolation |
| ascend950 | op_host/group_norm_grad_def.cpp:80 | DAV3510/原apt及arch35 | 仅精确Ascend950PR_9579 | 仅已验收完整谓词1101；同unit其他SKU/shape/dtype/attrs保留旧key，动态未验证 |
| ascend350 | op_host/group_norm_grad_def.cpp:81 | 原regbaseCfg/apt/共享arch35；精确族别不猜测 | 无 | 公共helper恢复66；host精确SoC不匹配→旧key；not_verified_preserved_by_isolation |
| ascend960dt | op_host/group_norm_grad_def.cpp:82 | 原regbaseCfg/apt/共享arch35；精确族别不猜测 | 无 | 公共helper恢复66；host精确SoC不匹配→旧key；not_verified_preserved_by_isolation |

精确测量target仍只有`Ascend950PR_9579`。本次SDK CPU `get_soc_spec`实查其SHORT_SOC_VERSION=Ascend950，SOC_VERSION/FULL_SOC_VERSION均为原完整SKU，故可经现有ascend950构建路由进入；兼容收据见compatibility/sdk-soc-build-unit.json，未增加AddConfig支持项或声称其他950型号上板。

原950配置及host/API/proto、旧101..405/500模板保留。已验证私有header源于原G-full-load，只有新1101分支实例化float,float；新队列/填充不修改其他模板或传递shared依赖。硬件守卫中的coreNum/UB读取原平台接口，固定数值仅限制已验收分区，不推断整个DAV3510族资源。
