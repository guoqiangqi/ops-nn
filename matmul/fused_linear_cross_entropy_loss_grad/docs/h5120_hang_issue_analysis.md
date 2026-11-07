# fused_linear_cross_entropy_loss_grad h5120 家族用例挂死问题分析报告

> 报告日期: 2026-11-06 | 验证环境: Ascend950PR_958b + CANN 9.3.0 (20261028) + torch_npu 2.14.0
> 关联 MR: #12847（本问题为 MR 新增 h5120 用例暴露的算子既有缺陷，与 MR 改动无关）
> 结论速览: h5120 家族用例在 aclnn 预编译 bin 路径下批量执行约 9~12 次后触发 AICore 死锁。
> 根因是 high_performance kernel 的 cube/vec 跨核同步协议存在三方循环等待，详见第五节。

## 一、失败用例信息

### 1.1 原发挂死用例（死锁型，本报告主体）

批量执行至累计约 9~12 次后，后续 h5120 用例稳定触发，失败形态均为：

```
StreamSynchronize timeout (600000ms) / aicore timeout (EZ9999 retCode=0x25)
kernel_name = FusedLinearCrossEntropyLossGrad_50732a7b..._high_performance_100
taskType = KERNEL_AICORE
```

非数值超差，是 kernel 执行死锁。批量验证中受影响用例（ttk aclnn 场景）：

| 用例族 | 数量 | 首次触发位置 |
|---|---|---|
| `flceg_aclnn_bt8192_h5120_*`（fp16/bf16 × bool/u8 × i32/i64 × hp/mem） | 16 | 批内第 2 例起连续挂死 |
| `flceg_aclnn_bt16384_h4096_*` | 5（后期） | h5120 挂死后的污染期 |
| `flceg_aclnn_bt16384_h5120_*` | 2（污染期） | 同上 |

ttk kernel 场景（dyn 编译路径）偶发挂死 2 例：`flceg_bt8192_h5120_fp16_u8_i64_hp`、`flceg_bt16384_h5120_fp16_bool_i64_hp`（均在有 aclnn/e2e 执行历史后触发，机理同源）。

### 1.2 需甄别的假性失败（非本问题）

| 现象 | 真实原因 | 甄别方法 |
|---|---|---|
| e2e 用例（fp16_mem/bf16_mem）FAIL | 设备被死锁楔死后的受害者 | 重启后重跑 PASS |
| bt16384_h4096 批量后段 FAIL | 同上（干净设备单例/批量 8 例全 PASS） | 重启后 PASS |
| h5120 单例"稳定挂死"（5 次复现） | 均在设备楔死期内执行，属楔死型（kernel 0 核启动） | 重启后单例 PASS |

**重要**：所有"挂死"判定必须在重启后的干净设备上进行，楔死态设备上任何 kernel 都会 0 核启动直接超时，无定位价值。

## 二、验证环境与方式

| 组件 | 版本 |
|---|---|
| 设备 | Ascend950PR_958b（NpuArch=3510，ai_core_cnt=32，vector_core_cnt=64） |
| CANN | 9.3.0 weekly 20261028（toolkit + 950ops） |
| torch / torch_npu | 2.14.0+cpu / 2.14.0（e2e 用例） |
| ttk | ad177f0 |
| 算子包 | master + #12847 合入后构建，编译目标 Ascend950PR_9599 |

三场景验证方式（csv 用例来自 `tests/st/arch35/`）：

```bash
# kernel（dyn 编译路径）
python -m ttk kernel -i ttk_kernel_*.csv --plugin <golden_dir> \
    --golden-mode Enable --device-whitelist 0 --pc 1 --compare stat_rel_err -o out.csv
# aclnn（预编译 bin 路径，走 GE/aclnn 框架）
python -m ttk aclnn -i ttk_aclnn_*.csv --plugin <golden_dir> \
    --device-whitelist 0 --pc 1 -o out.csv
# e2e（torch_npu 整网）
python -m ttk e2e -i ttk_e2e_*.csv --plugin <golden_dir> \
    --device-whitelist 0 --pc 1 -o out.csv
```

干净设备基线结果：h4096 家族三场景全 PASS；e2e 2 用例 PASS；h5120 单批（≤8 例）PASS。

## 三、复现方式

### 3.1 前置条件

设备必须为**重启后的干净状态**（先跑一个 h4096 用例探针确认可正常出结果）。

### 3.2 稳定复现步骤（累计触发，~30 分钟）

```bash
# 1. 构造 h5120 批量 csv（从 arch35 ttk_aclnn csv 中筛选 bt8192_h5120_fp16 家族 8 例）
# 2. 干净设备连跑（同一进程内连续执行是关键——泄漏态跨用例累积）
python -m ttk aclnn -i h5120_batch8.csv --plugin <golden_dir> \
    --device-whitelist 0 --pc 1 -o repro_out.csv
# 观察点：前 4~8 例 PASS（每例 30~90 秒），随后某例开始 600s 超时挂死，
# 其后连续挂死（设备进入楔死态）
```

实测数据（干净设备，单进程连续执行）：

| 轮次 | 执行内容 | 结果 |
|---|---|---|
| 1-8 | h5120 × 8 | 全 PASS（30~90s/例） |
| 9-16 | h5120 × 8（继续不重启） | **第 9 例起全部挂死**（600s/例） |

触发阈值约在累计 9~12 次 aclnn 执行（`bt16384_h4096 × 8 + h5120 × 4` 的混合序列同样在第 12 次触发；纯 kernel dyn 序列 37 例不触发）。

### 3.3 复现后必须

```bash
reboot   # 死锁 kernel 楔死设备，任何后续 kernel 均 0 核启动直接超时
```

## 四、定位过程

### 4.1 现象收敛（区分两类挂死）

| 实验 | 结果 | 推论 |
|---|---|---|
| h5120 单例（楔死态设备） | 挂死 | 无效样本——楔死型 |
| h5120 单例（干净设备） | PASS | 排除"形状必然挂死" |
| h5120 × 8（干净设备） | 全 PASS | 排除"单批触发" |
| h5120 × 8 续跑（不重启） | 第 9 例起连挂 | **累计触发实锤** |
| bt16384_h4096 × 8（干净设备） | 全 PASS | 该家族洗清（后期 FAIL 为污染） |
| e2e（干净设备） | PASS | e2e 洗清 |
| 纯 kernel dyn × 37（干净设备） | 零挂死 | kernel dyn 路径自身几乎不泄漏 |

### 4.2 kernel 级现场取证（printf 标记）

对 `high_perf.h` 加 4~9 个标记点（V/C 核入口、mm1/mm2 轮完成、Wait 进入/退出），在挂死现场取得关键证据：

- **96 核全部启动**（V-enter 64 + C-enter 32）→ 排除"stream 调度派发不全"
- **mm1 阶段 64 轮 × 全核完整完成** → 死锁发生在 **mm2 阶段**
- tiling 侧取证：`SetScheduleMode(1)` 返回成功（防护已启用仍挂）→ 排除防护未生效
- printf 标记本身使竞态消失（24+ 次不挂）→ 死锁是**窄时序窗口竞态**

### 4.3 因果二分实验（决定性，裸 kernel 仅改同步逻辑）

| 实验 | 改动 | 结果 | 结论 |
|---|---|---|---|
| v3a | 禁用 vec 的 flag3 Wait（`TogetherWaitingNzGM`） | 挂死提前至第 1 例 | flag3 Wait 参与死锁环 |
| v3b | 禁用 cube 的 flag2 Wait（`ListeningMM1/2`） | 挂死提前至第 1 例 | flag2 Wait 参与死锁环 |
| **v3c** | **禁用全部（SyncAllVec 置空 + flag2 + flag3）** | **8/8 秒级完成，挂死消失** | **死锁实锤于自定义跨核同步体系** |

## 五、错误根因

### 5.1 死锁环

`op_kernel/fused_linear_cross_entropy_loss_grad_high_perf.h` 的 mm2 阶段，同一轮次内交错使用三类等待原语，且无全局顺序约束：

```
                 ┌──────────────────────────────────────────┐
                 │                                          │
   vec 核        ▼               cube 核                    │
  ┌───────── SyncAllVecMTE2/3 ─────────┐                    │
  │  (mode0 全核 barrier，等所有 vec)    │                    │
  └──────┬──────────────────────────────┘                    │
         │ 被卡住的 vec 到不了 barrier                        │
         ▼                                              flag3 Wait
  ┌──────────────────────────────┐              （TogetherWaitingNzGM，
  │ flag3 Wait 等 cube 释放 ws 块   │ ──────────▶   等 cube 通知）◀────┐  │
  └──────────────────────────────┘                              │  │
         │ cube 侧卡在 flag2 Wait，推进不到释放 flag3 的代码          │  │
         ▼                                                      │  │
  ┌──────────────────────────────┐   flag2 Wait                 │  │
  │ cube 等 vec 的 NotifyMM        │ ◀───────────────────────────┴──┘
  │ (ListeningMM1/2)              │      但该 vec 还卡在 barrier/flag3
  └──────────────────────────────┘
```

三方循环等待：**被 flag3 卡住的 vec 到不了 SyncAll barrier → 等 barrier 的 vec 发不出 NotifyMM → 等 NotifyMM 的 cube 释放不了 flag3 → 环闭合即死锁**。

### 5.2 触发条件与 shape 依赖

死锁是否闭合取决于三类消息的到达顺序（FFTS 硬件 flag 的异步投递）：

- **h4096**：`mm1BaseNCnt = 4096/256 = 16`，与 cube 任务步长（aicNum=32）**整除** → 各核任务块分布严格周期，flag 交互顺序稳定，避开闭环；
- **h5120**：`mm1BaseNCnt = 5120/256 = 20`，与步长 32 **非整除** → 任务块分布非周期，flag 交互时序存在交错窗口；
- **累积态**：aclnn/GE 框架每次执行后 FFTS 消息投递/调度时序发生少量漂移（设备级，跨进程持久、重启清除），约 9~12 次后漂移量使非周期时序窗口内的环闭合概率达到临界。

tiling 数据佐证（h5120 挂死现场实测）：`aicNum=32 aivNum=64 wsNum=5 mm1BaseMCnt=64 mm1BaseNCnt=20 mm2BaseMCnt=76 SetScheduleMode ret=0`。

### 5.3 二次效应：设备楔死

死锁 kernel 不退出 → stream 任务永挂 → 600s 超时报错后**死锁 kernel 与调度状态残留**（设备级 wedge）。此后任何 kernel（含 h4096/e2e）均 0 核启动直接超时，形成"全部用例挂死"的假象。仅重启可清除。

## 六、修复建议

1. **消除交错（首选）**：mm2 每轮将同步改为单调顺序——先完成 vec 组内 barrier（mode0），再进入 CV 等待（mode2），保证"全核 barrier 的可达性"不被 CV 等待破坏；
2. **采用官方全序握手**：参考 `SyncAll` 的 MIX 三段实现（`dav_3510 kernel_operator_sync_impl.h`：AIV 广播 → AIC 广播 → AIC 通知 AIV），替换自定义的单向 `SetFlag + WaitFlag` 组合；
3. **压缩等待环**：评估 `NotifyMM` 改为每轮无条件 Set（保证 flag2 必达），并对 `TogetherWaitingNzGM` 的跨 mm1/mm2 阶段 workspace 复用标记（`hasA1NZGMTask[]`）做轮次对齐校验；
4. **临时规避**（验证环境）：aclnn 批量执行每 ~8 例重启一次设备；h5120 用例单独成批，不与其他用例混跑。

## 七、附录

- 累计触发实验明细：h5120×8 PASS 后第 9 例起连挂（2026-11-06，两轮独立复现）；混合序列 bt16384×8+h5120×4 触发（阈值 12）
- printf 取证日志样本（挂死例）：`V-enter 64 核 / C-enter 32 核 / V-mm1done 64 轮×64 核 / C-mm1done 64 轮×32 核` 全齐，无 mm2 标记
- v3c 验证：hp 用例因同步禁用产生预期精度 FAIL，mem 用例（走 mem_friendly kernel 模板）4/4 仍 PASS，均秒级完成
- 关键代码位置：`op_kernel/fused_linear_cross_entropy_loss_grad_high_perf.h`（`SyncAllVecMTE2/MTE3` L150-160、`TogetherWaitingNzGM` L202、`ListeningMM1/2`、`SuperviseMM1/2`）；`op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp`（`SetScheduleMode` L306 注释已预判 950 调度问题）
