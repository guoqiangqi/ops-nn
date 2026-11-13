<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# GroupNormGrad 回集成计划与执行结果

接纳 `r1_gfull_prefetch_fifo2`，来自 `perf_run/implementation/final_optimized`，source/build-contract SHA `c5287f6ad7125a15ebfffda6aeb4321a32299069d3142a0d1bc6a3a6d8f5a5b0`。最终 demo 功能80/80 strict PASS，设备输出/workspace边界哨兵通过；目标性能54.7815→50.6035us为demo结果，不能作为原工程验收。

## 原仓状态与可信基线

冻结计划时原仓分支 `agent/issue-206` 干净，HEAD `5f36dcca23bd1b2ef78e7c38204f4c44bae4a4fa` 是此前失败实现，只改3个共享arch35头。可信原实现为 `66fa417e1b9f8c6711e0a02e36f71e670f5d0805`，独立完整快照 `perf_run/preparation/original_snapshot`。逐文件SHA见 `legacy-restoration-ledger.json`；先验证当前3文件仍匹配已知5f，再恢复可信66精确字节，最终diff相对66这3文件必须为零。不同于用户并发改动，任何额外脏改动立即交主代理。

## 桶A：已验收算法，保持不变

仅新增 `op_kernel/arch35/group_norm_grad_g_full_load_950.h`，从r1私有header机械移植；只允许clang-format18.1.8空白变化，保存移植前后token一致性。它继承原mixbase，保留全部原数学/VF/事件/立即DX、metadata、stage2；两个input FIFO深度2、物理双槽、每槽256B初始化padding，当前metadata消费后再发下一组输入。绝不带入r2 gamma、r3驻留mean/rstd、r4 56核或r5 aligned VF。

## 桶B：最小接线

- `op_host/group_norm_grad_tiling.h`：原141行后新增GroupNormGrad_1101注册；TilingData字段、类型、顺序、对齐和所有旧key原文保留。
- `op_host/group_norm_grad_tiling_arch35.cpp`：原442行后插入r1精确谓词，只将满足条件的原101映射1101；原workspace/分区/校验/日志/返回逻辑保留。
- `op_kernel/group_norm_grad_apt.cpp`：原16行后包含私有header，原66行的分派前接入1101→float,float私有class；旧101..405/500原分支均保留。
- 原CMake、op_def/proto/infer/API、编译配置及依赖不移植demo适配，保持可信66。

谓词：完整SDK SoC字符串Ascend950PR_9579、5输入FP32、NCHW、原rank4 N24/C32/H96/W96、G32、3输出true、旧key101、运行时coreNum56、既有task14/tail13/tailCore53/stage1Core55/capG1、实际UB≥222464。56/UB门槛是已验收布局守卫，平台值仍来自原PlatformAscendC，绝不当作其他SKU硬件事实。缺信息或任一不符均返回原key。此处数值不能移植为公共硬件常量。

## 公开面与代际保护

`supported_socs`只保留真实AddConfig的ascend910b/910_93/950/350/960dt；精确已测集合只Ascend950PR_9579。SDK CPU实查SOC/FULL=9579、SHORT=Ascend950，SHA绑定receipt及实时SDK重放仅证明build可达，不扩大其他950SKU为PASS。A2/A3按npu-arch同DAV2201族，但本任务均未上板。350/960dt族别尚无精确公开映射，不猜测；其arch35共用路由静态保持legacy。

`arch35`是原工程编译源目录标记，不等于该目录所有SKU已验证。额外人工审阅：插入host prologue仅局部只读查询，唯一变更key的语句被完整SKU+形状/dtype/属性/资源谓词支配；原函数前缀后缀逐字节保持。新private include只使用原shared头已支持API，无新传递依赖/跨代宏。所有共享原helper恢复66精确字节。

## 范围与附加交付文件

完整50项源码/构建快照及最小行范围冻结于 `source-isolation-integration.json`；兼容字段冻结于 `integration-safety-scope.json`。安全scope预先不填未存在的集成后行号，回写后只补实际route证据生成runtime派生scope，公开/SoC/文件/行权限不得扩大。预格式化副本 `preview` 已用clang18.1.8（pre-commit同版本）核对未产生额外legacy改动，见 `planned-formatted.diff`。

拟新增源码外文件：`docs/perf-integrate/{INTEGRATION_PLAN,SOC_COMPATIBILITY_MATRIX,VERIFY_REPORT,PERFORMANCE_REPORT}.md`；新增 `tests/st/arch35/ttk_kernel_group_norm_grad_fp32_target_st.csv` 仅机械复制已冻结性能输入1例，不生成新用例或改原80CSV。docs/CSV虽不属源码快照，仍明确列入计划；CSV/header及公开golden不变。报告在最终验证前明确pending，不能提前写PASS。

## 构建与原入口验证

先在真实operator回写后运行范围/安全gate，pass才构建。遵循仓库已支持 `bash build.sh --jit --ops=group_norm_grad --soc=ascend950 --vendor_name=groupnorm -j4` 打包原工程host+源码vendor（准确参数以已存repository-build-help为准）；使用工作区本地安装，禁止写共享SDK。仓库现有build已限定group_norm_grad及batch_norm_grad_v3/norm_common依赖；若构建或工作区安装不支持则保存首错交主代理，不自造替代构建工程。

冻结输入的真实入口是TTK kernel CSV→自定义注册host tiling→fatbinary/静态ELF注册launch，并非新生成ACLNN L2。原工程构建产物与源码包机械安装后，必须记录实际host加载、kernel编译生成.i中的原operator来源、二进制SHA、注册对象、key和block。SDK脚手架demo不能冒充原工程构建。原40功能验收子集逐例核验，然后覆盖原80功能全集及目标1例精度；若同身份的实际并集已覆盖，按工作流可复核复用，不重复无必要采集。所有case沿原golden/阈值，seed206或byte-frozen manual回放。

## 两个性能集合分别验证

performance_full仅FP32目标1例：保持已冻结application/PipeUtilization/256MiB FP16 ArgMax相邻warmup→完整target十组、median10、完整20launch映射、spread≤10%；集成后新root真实构建/加载/运行，不能复用demo性能作集成结论。

functional_full80：旧application经过一次重试仍50条spread无效，原始记录全部保留。主代理已审核msprof op fallback协议 `formal-protocol-v1.json`：每case单会话、BasicInfo/kernel replay/nativewarmup10/launchcount10/TTKrun10，十个独立per-order TaskDuration，median10、spread≤10%、各Current=Rated>0，冻结400输入字节与golden/阈值。可信66 before由baseline代理采，actual集成root after由本阶段采；旧app80不混入。每例只一次正式attempt，失败留INVALID，不改称探索或挑更快。两个集合的row-2是不同输入，严格分namespace。

实际回退按冻结legacy脚本，不凭均值/总耗时掩盖；任何有效退化先核对同源链和真实旧路径，再按真实输入谓词回原66，另冻scope、新身份完整复验。无效采样不能当known failure豁免。

## 采集更新（不改变已冻结代码范围）

formal v1 已批准并开始可信66 before采集，但首19例均未通过spread≤10%稳定性门禁，已停止；不能把这些数据纳入有效前后比较。原批准协议、失败raw与停止记录保留。v2 conditioning还在受控诊断规划中，未冻结/未开始after正式采集。已确认的目标performance_full1 application协议保持不变。原工程源范围、公开面与回写算法权限均不变。

## 最终门禁与提交

实际原工程root建立新的model/runtime/implementation conformance；scope为performance_full1，integration evidence绑定实际execution identity与每SoC两集合postprocess gate。最终VERIFY_REPORT、目标真实前后CSV、functional80真实功能结果与明确批准的保真证明，以及输入/二进制/原始采样SHA进入证据链；不合成80性能CSV。未测非目标芯片只报告静态保持和动态缺口。提交前必须全部pre-commit PASS，禁止跳过；本代理不commit/push/建PR，由root验收后提交当前分支。

## 最终执行与明确审批

上述代码范围已按冻结计划执行，source SHA保持0e7e18470e25fe566afeda01d62ac1134ca54f2b2d9ecab265fc1f1bc94120ab。原工程实际目标54.7815→52.0355us（5.0126%），demo50.6035us不作最终结果。完整80功能、目标精度/哨兵、30次新旧序列与最终model/runtime/conformance通过。

计时诊断仍未完成有效80前后稳定比较。2026-11-13 19:46:26 UTC工作流人工review明确批准仅对原keys104/105/500的冻结80例，采用80.o/metadata/完整CPU tiling与actual after loaded/precision/canary等同性替代独立稳定计时门禁。原strict状态保留NOT_PASSED、全部数值null，目标原规则不变；工具仅新增严格限定的显式review分支，不改legacy默认行为或原manifest。收据SHA3e6a4261b536524a541ce9540b75b71c93665d8d8eadaf72036cfdf2e496ff63。之前v1批准、停止及诊断历史保留；详见VERIFY_REPORT和PERFORMANCE_REPORT。
