<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# group_norm_grad 性能优化测试报告

实际原工程在 Ascend950PR_9579 上，目标用例耗时由 **54.7815 微秒降至 52.0355 微秒**，下降 **5.01%**，加速比 **1.0528×**。原工程完整80例功能与设备边界哨兵通过。最终回集成按明确批准的80例强保真例外验收；80例独立稳定前后计时仍为NOT_PASSED，不宣称其性能实测通过。

## 测试输入与环境

- 输入顺序：dy、mean、rstd、x、gamma，全部float32。
- 输入shape：`(24,32,96,96)`、`(24,32)`、`(24,32)`、`(24,32,96,96)`、`(32,)`。
- 输出shape：`(24,32,96,96)`、`(32,)`、`(32,)`。
- 属性：`num_groups=32`、`data_format=NCHW`，dx/dgamma/dbeta均开启。
- 设备0：实际完整SoC `Ascend950PR_9579 V100`；CANN9.3.0，Python3.12.9，TTK提交`2c8b4f2f8d6aa50857bb54a6e5cdc7a48eb72f67`。
- 原始代码：`66fa417e1b9f8c6711e0a02e36f71e670f5d0805`。集成源码快照SHA256：`0e7e18470e25fe566afeda01d62ac1134ca54f2b2d9ecab265fc1f1bc94120ab`；最终提交号由提交后记录。
- 真实构建沿ops-nn原`build.sh --jit`，官方run包安装到测试目录，实际custom vendor为`groupnorm_nn`，原OpType及kernel ABI保持不变。

## 优化前后实际原工程对比

| 实现 | 完整目标kernel中位耗时（微秒） | 样本数 | spread | 结果 |
|---|---:|---:|---:|---|
| 原始可信66 | 54.7815 | 10 | 7.8457% | 有效基线 |
| 实际集成r1 | 52.0355 | 10 | 7.7313% | effective_improvement |

差值-2.7460微秒。按冻结`legacy_jitter_v1`脚本判定：总1例、抖动0、有效提升1、有效回退0，有效例加速比1.0528×。没有用demo的50.6035微秒替代集成后数据，也没有连乘候选加速比。

两侧均按同一canonical raw-runtime runner、`msprof application`/PipeUtilization，逐组执行256MiB FP16 ArgMax预热后立即调用完整target，连续10组；每组完整目标kernel耗时求和后取十组中位数。预热和host/API开销不计入本表。两侧各expected/parsed/mapped20条相关launch，目标55核。集成侧首批即有效，未删除首样本或择快重采。采集前只记录到空闲瞬时100MHz、额定1650MHz、HBM3200MHz；未取得本application逐launch频率，不声称已锁频或每次满频。

实际集成十个原始目标样本（微秒）：`[55.129, 52.347, 51.106, 51.169, 51.63, 52.304, 51.702, 52.783, 52.694, 51.767]`。

## 五轮候选与最终集成

| 轮次/阶段 | 单一机制 | demo耗时（微秒） | 处置 |
|---|---|---:|---|
| r1 | 精确目标私有FIFO2/物理双槽预取与padding | 50.6035 | 接纳 |
| r2 | gamma提前加载 | 50.3745 | 对r1属抖动，未接纳 |
| r3 | mean/rstd按worker驻留 | 51.1135 | 对r1属抖动，未接纳 |
| r4 | 56工作核分区 | 53.6110 | 有效回退，未接纳 |
| r5 | DX完整块对齐向量访存 | 51.9225 | 对r1属抖动，未接纳 |
| 实际原工程 | 仅忠实移植r1并重新构建/加载/实测 | 52.0355 | 最终目标数据 |

最终代码没有拼接落选机制。新1101只命中完整9579、指定FP32 shape/属性和已验收资源布局；其他场景仍为原101..405/500模板。原G-full-load/MixBase/Recompute三个共享头精确保持可信66，原80例对应新编静态对象全部与可信66逐字节一致。

## 功能与检查覆盖

实际原工程沿原TTK kernel CSV/注册host tiling/注册kernel入口执行：原80例strict PASS（包含原40验收子集），0失败、0跳过；完整FP32目标三输出100%匹配、55核/1101，输出及workspace哨兵通过。相同新编fatbinary的1101与旧101在同进程复用input/output/workspace交替30次，三输出均100%匹配，覆盖14/13组worker及多次队列回绕。

本版TTK的`--no-memory-check`只跳过host内存容量检查；device输出/非零workspace边界哨兵仍运行。完整80例参与的device哨兵全部通过，空workspace按原TTK语义无额外workspace检查。不宣称已启用compiler深度UB内存插桩。

功能库存80例与上述FP32性能用例分集合，同名row-2并非相同输入。初始application80仅15例spread有效，一次65例重试后最终30有效/50无效；native v1留存20例×10条raw，其中19例完整回执、1例边界无exitcode，0例稳定有效，余60及after80 native未采。地址复用4槽仅1有效，warmup10/100两槽均无效，连续队列4槽仅1有效。所有失败raw保留，不更改10%spread规则，不构造前后80计时比率。

2026-11-13 19:46:26 UTC，工作流人工request_review明确批准：仅此冻结functional_full80、未优化keys104/105/500，以强保真证据替代独立稳定计时验收，保留strict NOT_PASSED/null，目标1例原规则不变。收据SHA256 `3e6a4261b536524a541ce9540b75b71c93665d8d8eadaf72036cfdf2e496ff63`；工具没有独立签名server event ID，权限来自主代理记录的真实人审交互。

| functional_full80 项目 | 结果 |
|---|---|
| .o / 完整metadata字节一致 | 80/80 / 80/80 |
| 完整CPU tiling对象一致；actual after grid/workspace匹配 | 80/80；80/80 |
| 非优化keys | 104:39例，105:36例，500:5例，无1101 |
| actual after加载/严格精度/参与哨兵 | 80/80通过 |
| 独立稳定前后计时 | NOT_PASSED；耗时/加速比/比率均为null |
| 本次有限验收方式 | accepted_by_explicit_equivalence_exception |

before历史40静态资产有逐例证据，其余40有CPU编译对象，不声称before静态80全部执行；原dynamic80通过注册host及匹配dtype fatbinary实际精度覆盖，但该smoke证据不替代静态80稳定计时。NoOp不是耗时测量，不证明host/API时延相同或相同物理HBM地址。非目标SoC无本任务设备，仅有源码/模板与公开面静态保持证据。

最终实际root的model/runtime/conformance与postprocess链已按上述明确变更合同通过。详细全80 SHA/tiling/load链在任务审计`perf_run/integration/noop-audit/complete-noop-evidence.json`；`perf_run/baseline/full-inventory-reference/full80-reference/metrology-final/稳定性诊断总报告.md`及`artifact-index.json`保留314项计时工件。它们为随任务保存的审计资料；本PR的数值、协议与限制如上，不依赖绝对机器路径理解结论。

## 复现入口

在CANN9.3.0及上述TTK版本的Python环境、ops-nn仓库根目录执行（安装目录可自行指定）：

```bash
bash build.sh --jit --ops=group_norm_grad --soc=ascend950 --vendor_name=groupnorm -j4
bash build_out/cann-ops-nn-groupnorm_linux-x86_64.run --quiet --install-path="$PWD/test_install"
export ASCEND_CUSTOM_OPP_PATH="$PWD/test_install/vendors/groupnorm_nn"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
python3 -m ttk kernel -i norm/group_norm_grad/tests/st/arch35/ttk_kernel_group_norm_grad_fp32_target_st.csv \
  --plugin norm/group_norm_grad/tests/assets/golden.py --devices=0 --pc=1 --seed=206 \
  --expect-impl-source=custom=groupnorm_nn --task-prof=false --run=1 --proc-no-reuse \
  -o test_install/target-result.csv
```

原80例使用同目录`ttk_kernel_group_norm_grad_st.csv`，静态功能方式加`-d=false -c --no-memory-check`。TTK的`OK`为状态，不是本表微秒耗时。

目标规范计时由工作流`ops-profiling/scripts/collect_perf_application.py`消费保存的runner/config，固定`--aic-metrics PipeUtilization`，参数`--samples 10 --warmup-mode framework_ops --warmup-op ArgMax`。完整可复核采集附件位于本任务`perf_run/integration/`：`perf_app_runner.py`、`kernel_config.json`、`collect_target_perf.sh`、`target-performance-plan.json`、`performance-attempt001/`及身份/输入映射；基线在`perf_run/baseline/`。附件包含原始样本和实际注册对象SHA，不用TTK状态列或编译秒数代替计时。复跑新采样应使用新输出目录，不覆盖本报告的首批有效数据。
