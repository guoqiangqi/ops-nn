# celossgrad_test00 真机复现验证报告（issue #40 补充）

用例：`celossgrad_test00` — reduction=sum, ignore_index=-100, label_smoothing=0.3；
log_prob(452,22769)/target(452,)int32/weight(22769,)非空/fp32，ND；device 0 = Ascend950PR；CANN 9.0.0-beta.2。

## 结论总览

| 阶段 | 对象 | 是否 core | workspaceSize | 备注 |
|------|------|:--:|--------------|------|
| ① | 当前环境 CANN 包 built-in kernel | **NO** | 16894976 | 加载 opp/built-in/.../ascend950 的 .o，执行+同步 ret=0，输出正常 |
| ② | ops-nn master 编译的自定义算子包 | **NO** | 16894976 | 已用 plog + .o md5 双证据确认走自定义包（非静默回退），行为与 built-in 完全一致 |

**按用例既定流程（步骤3：自定义包未 core → 直接结束）：两处均不 core，任务在此结束。**

## 阶段①：当前 CANN 包
- 自包含 aclnn C++ 复现程序（aclnn 两段式 API），随机数据填充。
- `aclnnCrossEntropyLossGradGetWorkspaceSize` ret=0, workspaceSize=16894976；launch ret=0；`aclrtSynchronizeStream` ret=0；退出码 0；无 core / segfault / UB overflow / aic error。
- 加载 kernel：`cann-9.0.0-beta.2/opp/built-in/op_impl/ai_core/tbe/kernel/ascend950/ops_nn/cross_entropy_loss_grad/CrossEntropyLossGrad_76c75b18..._high_performance.o`
- 产物：`repro_cann/`（repro_celossgrad.cpp / build.sh / run.sh / run.log）

## 阶段②：ops-nn master 自定义算子包
- 分支 `build/master-verify`（基于 upstream/master `22294b34b`，源码未改）。master 版 kernel 已是 `5efcc72bb` rename 后形态（`__ubuf__` + LoadAlign/StoreAlign）。
- 构建：`bash build.sh --pkg --soc=ascend950 --vendor_name=customize --ops=cross_entropy_loss_grad -j64 -O3` → `build_out/cann-ops-nn-customize_linux-x86_64.run`（8MB，Build success）。
- 启用：安装到 `custom_opp/`，`ASCEND_CUSTOM_OPP_PATH=custom_opp/vendors/customize_nn`。
- 生效证据：plog `NnopbaseExecutorGetWorkspaceSizes` 选中的 .o 在 `custom_opp/vendors/customize_nn/...`（非 built-in）；被执行配置 md5：custom `bd264ac35af76162a8306cf45d21a5bb` ≠ built-in `f10436137e5df3bcd9a49ddab74d1249`。
- 复验：workspaceSize=16894976，launch/sync ret=0，退出 0，输出逐值与 built-in 一致，无 core。
- 产物：`repro_custom/`（plog_evidence.txt / md5_selected_bin.txt / run.log）

## 与前一轮静态分析的关系（重要）
- 前一轮 `ANALYSIS.md` 是基于代码走读的**静态假设**（怀疑 host tiling bufferNum 低估列向缓冲导致 UB 越界）。
- 本轮**真机实测**表明：在 celossgrad_test00 这一具体规格（N=452,C=22769）下，CANN built-in 与 ops-nn master 均**不产生硬性 core/崩溃**，tiling 计算出的缓冲在该规格下是够用的。
- 说明：
  1. 该静态假设未被“core”这一现象复现（至少在此规格、此 CANN 版本下不成立）。
  2. 原 issue 所述“ub越界”若存在，也可能表现为**精度错误**而非硬崩溃——本次复现用随机数据、未做 golden 精度比对（用例本身 tolerance=0.0001）。若后续需要，可用 ttk 做带 golden 的精度用例来判断是否有数据被越界写坏。
- 依据本轮用户明确的判定流程（未 core 即结束），不再继续深挖；上述精度维度作为遗留建议记录。

## 复现方法（可重跑）
```
source /home/developer/Ascend/cann-9.0.0-beta.2/set_env.sh
ulimit -c unlimited; export ASCEND_GLOBAL_LOG_LEVEL=1
# 阶段①：
cd repro_cann && bash build.sh && bash run.sh
# 阶段②：见 ops-nn/build_out 的 .run 安装后 export ASCEND_CUSTOM_OPP_PATH，再跑 repro_custom
```
