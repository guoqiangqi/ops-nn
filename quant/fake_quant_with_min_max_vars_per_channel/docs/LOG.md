# 算子开发日志 - fake_quant_with_min_max_vars_per_channel

> 算子名称：`fake_quant_with_min_max_vars_per_channel`
> Op Type：`FakeQuantWithMinMaxVarsPerChannel`
> 开发分支：`operators/fake_quant_with_min_max_vars_per_channel`
> 开始时间：2026-05-21

---

## 用户原始需求

> 以下为用户在 1.1 开发准备阶段提出的原始需求，**完整保留**，作为后续需求分析、方案设计与验收的源头依据。

```
使用AscendC开发静态量化算子 fake_quant_with_min_max_vars_per_channel，只支持尾轴percahnnel量化。
需要满足以下要求：
1、适配ascend950芯片
2、需要实现的数据类型有float
3、开发过程中使用到的toolkit包，使用/home/tianye/Ascend/cann-9.0.0/
4、算子原型和计算公式参考 /home/tianye/code/canndev/ops/built-in/tbe/impl/dynamic/fake_quant_with_min_max_vars_per_channel.py
本次开发，只做 tiling/kernel 的方案设计和代码开发。不拓展通路和验证。以编译通过为目标。
```

### 关键要点提炼（仅供导航，详细分析见 REQUIREMENTS.md）

- 算子类型：静态量化（fake quant）算子，per-channel（按通道）量化，**仅支持尾轴**作为通道维。
- 目标芯片：ascend950（arch35 / RegBase 编程范式）。
- 数据类型：仅 `float`（float32）。
- 工具链：`/home/tianye/Ascend/cann-9.0.0/`。
- 参考实现：`/home/tianye/code/canndev/ops/built-in/tbe/impl/dynamic/fake_quant_with_min_max_vars_per_channel.py`（DSL 实现）。

---

## 本次开发范围（重要）

**⚠️ 本次开发范围为有限范围，必须严格遵守以下边界：**

- ✅ **包含**：
  - 1.1 开发准备
  - 1.2 需求分析
  - 1.3 方案设计（含 tiling/kernel 设计）
  - 1.3R 方案评审
  - 阶段二 **A1-Main**（主线代码开发，含 op_host 的 tiling + op_kernel 的 kernel 实现）
  - 以 **编译通过** 为最终目标
- ❌ **跳过**（用户明确要求"不拓展通路和验证"）：
  - 1.4 测试设计
  - 阶段二 B 轨道（ST 测试工程开发）
  - 阶段二 A2 轨道（UT 开发）
  - 汇合验证
  - 测试工程师验收
  - 阶段三（验收阶段 / 性能验收）
  - 阶段四（上库阶段 / 文档示例 / 代码检视 / 开发总结）

**验收成功判定**：A1-Main 编译产物（op_host 库、kernel 二进制）生成成功，无编译错误。

---

## 环境检查结果

> 通过 `ascendc-env-check` skill 收集，时间：2026-05-21。

### NPU 设备信息

| 项 | 结果 |
|----|------|
| `npu-smi` 工具 | ❌ 不可用（`command not found`） |
| `asys` 工具 | ❌ 不可用 |
| NPU 物理设备 | ❌ 当前环境未检测到 NPU 设备 |
| 推断 | 当前为 **模拟/编译环境**，无物理 NPU 设备。与本次开发"以编译通过为目标"的范围一致——无需上板运行。 |

### CANN Toolkit 环境

| 项 | 结果 |
|----|------|
| `ASCEND_HOME_PATH` | `/home/tianye/Ascend/cann-9.0.0` |
| CANN 版本 | **9.0.0**（来自 `version.info`） |
| `set_env.sh` | ✅ 存在 |
| `ASCEND_OPP_PATH` | `/home/tianye/Ascend/cann-9.0.0/opp` |
| CANN Ops | ✅ 已安装（1 个 vendors） |
| 已有自定义算子包 | `fake_quant_affine_cachemask_custom`（同族算子，结构可参考） |
| `msprof` | ✅ 可用 |
| `cannsim` | ✅ 可用（编译/仿真用） |
| 日志目录 | ✅ 存在 |

### 目标芯片支持

| 项 | 结果 |
|----|------|
| 目标 SoC | **ascend950**（arch35） |
| CANN 9.0.0 对 ascend950 支持 | ✅ 已确认（platform_config 与 `asc_op_compile_base/asc_op_compiler/config/ascend950.py` 均存在） |
| 编程范式 | RegBase（arch35 推荐） |

### 警告项

- ⚠ `LD_LIBRARY_PATH` 未配置（运行态需要，本次仅编译可暂不处理；后续上板验证时再补齐）。
- ⚠ `ASCEND_SLOG_PRINT_TO_STDOUT` 未开启（调试时按需开启）。

### 结论

环境满足本次"以编译通过为目标"的开发任务：CANN 9.0.0 已正确安装，ascend950 平台配置可用，编译/仿真工具链完整。NPU 设备不可用不构成阻塞（本次范围不包含运行/验收）。

---

## 当前开发状态

| 字段 | 值 |
|------|------|
| 当前阶段 | **阶段一 - 1.1 开发准备** |
| 当前任务 | 1.1 开发准备（执行中） |
| 下一任务 | 1.2 需求分析 |
| 开发分支 | `operators/fake_quant_with_min_max_vars_per_channel`（待创建） |
| 最近 commit | （待 1.1 完成后提交） |
| 最近 tag | — |
| 是否阻塞 | 否 |
| 阻塞原因 | — |

---

## 开发状态表

> 状态符号说明：⬜ 待执行 / 🟦 进行中 / ✅ 已完成 / ❌ 失败 / ⏭️ 跳过（本次范围外）

### 阶段一：需求与设计

| 任务 | Subagent | 状态 | 完成时间 | 关键交付物 |
|------|----------|------|----------|------------|
| 1.1 开发准备 | general | 🟦 进行中 | — | 目录骨架 + LOG.md |
| 1.2 需求分析 | ascendc-ops-architect | ⬜ 待执行 | — | REQUIREMENTS.md（含 aclnnAPI） |
| 1.3 方案设计 | ascendc-ops-architect | ⬜ 待执行 | — | DESIGN.md（含 tiling/kernel） |
| 1.3R 方案评审 | ascendc-ops-architect (design-review) | ⬜ 待执行 | — | DESIGN_REVIEW.md |
| 1.4 测试设计 | ascendc-ops-tester | ⏭️ 跳过 | — | （本次范围外） |

### 阶段二：开发（仅 A1-Main，目标 = 编译通过）

| 迭代 | A1-Main | B（ST） | A2（UT） | 汇合验证 | 测试工程师验收 |
|------|---------|---------|----------|----------|----------------|
| 迭代一（骨架） | ✅ 2026-05-21 (v2.1 编译通过) | ⏭️ | ⏭️ | ⏭️ | ⏭️ |
| 迭代二（整合） | ✅ 2026-05-21 (v2.2 方案 A 重构 + 编译通过) | ⏭️ | ⏭️ | ⏭️ | ⏭️ |
| 迭代三（全量） | ⬜ | ⏭️ | ⏭️ | ⏭️ | ⏭️ |

> 备注：用户明确"只做 tiling/kernel 的方案设计和代码开发。不拓展通路和验证"。迭代划分细节由 1.3 方案设计阶段确定；如设计阶段判断单迭代即可达成编译通过目标，主 Agent 可合并简化。

### 阶段三 / 阶段四

| 阶段 | 状态 | 说明 |
|------|------|------|
| 阶段三 验收 | ⏭️ 跳过 | 本次范围外 |
| 阶段四 上库 | ⏭️ 跳过 | 本次范围外 |

---

## 交付物清单

> 路径相对算子根目录：`operators/fake_quant_with_min_max_vars_per_channel/`

### 文档（docs/）

| 文档 | 状态 | 路径 |
|------|------|------|
| 开发日志 | ✅ 已创建 | `docs/LOG.md` |
| 需求分析文档 | ⬜ 待生成 | `docs/REQUIREMENTS.md` |
| aclnnAPI 接口文档 | ⬜ 待生成 | `docs/aclnnFakeQuantWithMinMaxVarsPerChannel.md`（仅生成接口规范，不实现运行通路） |
| 详细设计文档 | ⬜ 待生成 | `docs/DESIGN.md` |
| 方案评审报告 | ⬜ 待生成 | `docs/DESIGN_REVIEW.md` |

### 代码（待 1.3 设计完成后由 A1-Main 产生）

| 产物 | 状态 | 预期路径 |
|------|------|----------|
| op_host（tiling/原型注册） | ⬜ 待生成 | `op_host/` |
| op_kernel（kernel 实现） | ⬜ 待生成 | `op_kernel/` |
| 算子包工程文件 | ⬜ 待生成 | `CMakeLists.txt` / `CMakePresets.json` 等 |

### 问题记录（issues/）

| 文件 | 状态 |
|------|------|
| `issues/` 目录 | ✅ 已创建（当前无 issue） |

---

## 开发记录

| 时间 | 阶段 / 任务 | 关键结论 / 摘要 |
|------|-------------|------------------|
| 2026-05-21 | 1.1 开发准备 | 创建算子目录骨架（`docs/`、`issues/`），完成环境检查：CANN 9.0.0 已就绪、ascend950 平台支持可用、NPU 设备不可用（模拟环境，不阻塞本次"以编译通过为目标"的开发）。完整保留用户原始需求并明确范围限制（仅 tiling/kernel 设计与代码开发，跳过测试/验收/上库）。 |
| 2026-05-21 | 1.3 方案设计修订（CP2 反馈，v1.2）| 基于用户反馈「为什么要求尾轴必须小于4096，而且没有合轴切分」，对 DESIGN/REQUIREMENTS/PLAN/aclnnAPI 同步升级到 v1.2：(1) **去掉 `kCmax = 4096` 硬限制**；(2) **引入尾轴二维切分（`tileN × tileC`）**；(3) **TilingKey 基于 tileC 判定 BROADCAST_MODE**；(4) UB 预算重新推导。|
| 2026-05-21 | 1.3 方案设计修订（用户反馈"存活节点"，v2.2 方案 A）| 基于用户反馈「当前的设计使用了多少存活节点？从算子的计算公式来看，PrepareChannelScalarsForSegment 中的计算，是不是可以放到 VF 里。节省存活节点，让每次 UB 搬入数据量变大。」，采取**方案 A：完全下沉到 VF**，对 DESIGN/PLAN 同步升级到 v2.2：(1) **消除 7 个行无关 UB TBuf**（scaleBuf_/nudgedMinBuf_/nudgedMaxBuf_/boolBothZeroBuf_/scratchBuf_/oneVecBuf_/floorTmpBuf_）共 ~42 KB；RESERVED_UB 由 9 KB 回调到 1 KB（无 Select/Floor 高阶 API）；(2) **删除 PrepareChannelScalarsForSegment 私有方法**，合并入 VF Compute 同一 `__VEC_SCOPE__` 三阶段（Load / prepare RegTensor 重算 / 主公式）；(3) **使用 VF 域 API**：`Reg::Sub/Muls/Abs/Add/Compares<T,CMPMODE>/Select(三 RegTensor)/Maxs/Mins/Adds/Cast/Div<float,ZEROING>/Mul`；构造 vregZero/One 常量寄存器（`Sub(min,min)` + `Adds(zero,1.0f)`）；(4) **UB 字节模型重算**：行无关字节从 `(min+max+5×scale)×BUF_NUM×L + 16KB(Floor tmp) + 8KB(Select 预留)` 收敛到 `(min+max)×BUF_NUM×L = 16L + 1KB(RESERVED)`；典型 L=1024 时释放 ~47 KB，baseN 上限从 ~11 提升到 ~28；(5) **TilingData / TilingKey 维度保持不变**（17 字段 / 4 维）；(6) **API 验证记录扩展**：新增 Reg::Abs / Reg::Compares (VF) / Reg::Select (VF) / Reg::Maxs / Reg::Mins 5 行，全部 Ascend 950PR/DT ✓ + float ✓ 已验证签名；(7) **寄存器压力评估**：VF iter 内 fp32 RegTensor 活跃峰值 ~21（理论），编译器收缩后 ≤ 16，远低于 DAV_3510 32 fp32 vec reg 容量，安全；(8) **性能权衡**：prepare 在 VF iter 重复 baseN × ceil(L/64) 次但全寄存器、与 Div 并行，预估 < 5% wall-clock 开销，远小于 UB 释放带来的 baseN 翻倍收益。范围保持不变（仅 tiling/kernel + 编译通过目标）。|
| 2026-05-21 | A1-Main 代码同步重构 + 重编译（v2.1 → v2.2 方案 A）| 按 DESIGN v2.2 重写两个文件并重新编译：(1) **`op_kernel/arch35/fake_quant_with_min_max_vars_per_channel.h`** 主类成员表从 4 Queue + 7 TBuf 收敛到仅 4 Queue（inQueueX_/outQueueY_/inQueueMin_/inQueueMax_）+ 新增 `invQuantRange_` float 标量；Init 的 InitBuffer 从 9 次缩减到 4 次（仅 DB queues）；ProcessSegment 删除 `PrepareChannelScalarsForSegment` 调用；`PrepareChannelScalarsForSegment` 方法整体删除；`Compute(curLen, minSeg, maxSeg)` 签名改为接收 min/max 段；VF Compute 在单一 `__VEC_SCOPE__` 内按 DESIGN §3.5.5 三阶段全链路实现：阶段 1 LoadAlign(x/min/max) → 阶段 2 prepare 重算（Sub(min,min)→vregZero、Adds(zero,1.0f)→vregOne、Sub/Muls→scale、Abs/Add/Compares(GT)/Select→both、Compares(EQ)/Select→scaleSafe、Div/Muls/Adds→zpFromMin、Maxs/Mins/Adds/Cast(FLOOR)→nudgedZp、Muls/Adds/Mul→nudgedMin/Max）→ 阶段 3 主公式（Min/Max clip / Sub shift / Div+Adds(0.5) / Cast→Floor / Mul+Add / Mul vregBoth / StoreAlign）；(2) **`op_host/arch35/fake_quant_with_min_max_vars_per_channel_tiling.cpp`** 删除 `kFloorTmpBytes` / `kOneVecScaleVectors` / `kPersistentVectors` 三常量；`kReservedUB` 从 24 KB 回调到 1 KB；`CalcNativePCUB` 字节模型重算：`bytesPerLen_single = (1+1)*BUF_NUM + (1+1)*BUF_NUM = 8 vectors × dtypeSize = 32 B/elem`（vs v2.1 的 56 B/elem，减少 43%）；多行模式 channelBytes 仅算 min/max DB（去掉 5 个 TBuf + oneVec 6 个向量）；(3) **`fake_quant_with_min_max_vars_per_channel_base.h`** CastTrait 保持不变；(4) **编译验证**：`source /home/tianye/Ascend/cann-9.0.0/set_env.sh && bash build.sh --soc=ascend950 -j8` 全程通过，无 error；唯一 warning 是预存在的 `FORMAT_MAX` 宏重定义（与本次重构无关）；Kernel 二进制 `FakeQuantWithMinMaxVarsPerChannel_236e2ef59854e09ee162265260f4f11c.o` 从 17768 B（v2.1）缩减到 11648 B（v2.2），减少 6120 B（~34%）；package .run 生成成功；(5) **grep 落地证据**（在 fake_quant_with_min_max_vars_per_channel.h）：原 7 TBuf 字符串仅在 5 个注释行出现（功能代码 0 处）；`PrepareChannelScalarsForSegment` 仅在 3 个注释行出现（无声明/定义）；`Reg::` 共 66 处（VF API 数量大幅上升）；`__VEC_SCOPE__` 共 3 处（1 处主 scope + 2 处注释）；`Reg::Compares` 2 处（GT + EQ 两处）；`Reg::Select` 2 处（both 构造 + scaleSafe 构造）。**编译产物对比**：v2.1 vs v2.2：Kernel .o = 17768→11648 B（-34%）；行无关 UB（L=1024）≈ 64 KB→17 KB（-73%）；理论 baseN 上限提升 ~2.5×（@L=1024）。**遗留**：无；范围内目标达成。|

---

## 备注与约束（贯穿全开发周期）

1. **范式选择**：ascend950 / arch35 → 采用 **RegBase** 编程范式（参考 `ascendc-regbase-best-practice` 与 `ascend-quant-ops-design` 技能）。
2. **per-channel 尾轴**：通道维 = 最后一维（`shape[-1]`），`min_value` / `max_value` shape 为 `[C] = [shape[-1]]`，前面维度统一展平为 N（batch-like）。
3. **dtype 限制**：仅支持 `float32`（与参考实现一致）。
4. **属性**：`num_bits`（默认 8，范围 [2, 16]）、`narrow_range`（默认 false）。
5. **公式骨架**（来自参考实现 `_nudged_min_max_compute` + 主 compute）：
   - `quant_min = narrow_range ? 1.0 : 0.0`，`quant_max = 2^num_bits - 1`
   - `scale = (max - min) / (quant_max - quant_min)`
   - `zero_point_from_min = quant_min - min / scale`
   - 对 `zero_point_from_min` clip 到 `[quant_min, quant_max]` 并 round → `nudged_zero_point`
   - `nudged_min = (quant_min - nzp) * scale`；`nudged_max = (quant_max - nzp) * scale`
   - `clamped = clip(x, nudged_min, nudged_max)`
   - `out = floor((clamped - nudged_min) / scale + 0.5) * scale + nudged_min`
   - 当 `|min| + |max| == 0` 时，输出强制置 0（参考实现的 `_bool_both_zero_compute`）。
6. **不实现运行通路**：本次仅产出 kernel 与 host 端 tiling，不做 aclnn 调用链注入到测试可执行，仅以编译产物作为验收。

