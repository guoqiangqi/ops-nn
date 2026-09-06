# FfnWorkerBatching 需求文档

> 本文只写**支持面**（对外可见的 dtype / shape / 属性 / 输入输出 / 通路 / 产品）。
> arch35 的实现细节（模板选型、Tiling 切分、内核改造）见 `02_design.md`。

## 1. 功能概述

`FfnWorkerBatching` 属 MoE/FFN 分离部署域（disaggregated prefill/decode 的 MoE 变体）的**融合算子**，
把 Sort + IndexGather + GroupList 三步融合为单算子，减少 kernel launch 与中间 IO。

Attention worker 按专家路由把 token 发送到对应 FFN worker 的预分配数据区；本算子在 FFN worker 上
从 1024 字节调度上下文中扫描/读取 token，按专家维度聚合重排，产出各专家连续 token 数据块，
供后续 GroupedMatmul（FFN 前向）消费。

算子类别：**非计算类**（排序 / 索引 gather / 分组计数，无算术数值运算，属搬移重排）。

本次需求：算子已支持 Atlas A2(Ascend910B) / A3(Ascend910_93)，现在 A2/A3 分支保留不动的前提下，
新增 Ascend950(arch35/DAV_3510) 代次路径，**支持范围对齐现有 A2 实现**。
基线对齐方式：用户给定实现（对标现有 A2/A3 生产实现），非框架 API、非论文公式。

## 2. 计算公式

非计算类算子，无数学公式，语义为三步确定性重排（真值定义见 `03_spec.yaml` 的 `math_semantics`）：

1. **排序**：对 `expert_id` 做稳定排序（被 mask 的 token 置极大值排到末尾），生成 `gather_idx`；
2. **gather**：按 `gather_idx` 从 `token_data` **原样字节搬运** `y` 与 `dynamic_scale`，
   并查表得到 `session_ids` / `micro_batch_ids` / `token_ids` / `expert_offsets`；
3. **group_listing**：单核扫描专家跳变点，生成 `group_list` 与 `actual_token_num`。

输出 shape 关系式：$Y = A \times BS \times (topK+1)$，$H$ 取自 `max_out_shape[3]`。

精度口径：全部输出为整数索引或原样字节搬运，**无浮点算术误差**，验收为与 CPU golden
**二进制一致**（`np.array_equal`，rtol = atol = 0，metric = bitwise_equal）。
标准来源 `ops-precision-standard → 非计算类标准`。A5 与 A2 同一口径。

## 3. 910B/910C 支持范围

> 本节为 A2/A3 现有实现的支持面，是 A5 的对齐基准。
> 依据：`op_host/ffn_worker_batching_def.cpp`、`op_host/ffn_worker_batching_infershape.cpp`、
> `op_host/ffn_worker_batching_tiling.cpp`、`op_graph/ffn_worker_batching_proto.h`、
> `config/ascend910b|ascend910_93/ffn_worker_batching.json`、算子 README 参数表。

### 3.1 原型（输入/输出/属性）

**输入**（单输入）

| 名称 | dtype | format | shape | 含义 |
|------|-------|--------|-------|------|
| schedule_context | INT8 | ND | `[1024]` | 1024 字节调度上下文结构体，含 CommonArea / ControlArea / AttentionArea / FfnArea；算子从 FfnArea 读 `token_info_buf` / `token_data_buf` 及 layer_id / session_id / micro_batch_id / expert_ids 等路由信息 |

> tiling `CheckInputParam()` 硬校验：dtype 必须 INT8、shape 必须 1 维。

**输出**（八输出）

| 名称 | dtype | format | shape | 含义 |
|------|-------|--------|-------|------|
| y | FP16 / BF16 / INT8（随 token_dtype） | ND | `[Y, H]` | 按专家排序重排后的 token hidden states |
| group_list | INT64 | ND | `[expert_num, 2]` | 每专家 `[expert_id, expert_token_num]`，未用专家填 `[0,0]` |
| session_ids | INT32 | ND | `[Y]` | 输出 token 对应的 Attention session ID |
| micro_batch_ids | INT32 | ND | `[Y]` | 输出 token 对应的 micro batch ID |
| token_ids | INT32 | ND | `[Y]` | 源 token 的 **BS 维坐标**（`(flatIdx % (BS*K)) / K`） |
| expert_offsets | INT32 | ND | `[Y]` | 源 token 的 **K(topK) 维坐标**（`(flatIdx % (BS*K)) % K`）——**不是**专家分组内的偏移 |
| dynamic_scale | FP32 | ND | `[Y]` | 动态量化 scale；**仅 token_dtype=2 有效**，0/1 时为空 tensor |
| actual_token_num | INT64 | ND | `[1]` | 所有专家有效 token 数之和 |

**属性**

| 名称 | 类型 | 必选/可选 | 默认值 | 取值含义 / 约束 |
|------|------|----------|--------|----------------|
| expert_num | Int | REQUIRED | - | 本卡专家总数（每层本卡专家数 × layer_num）；`(0, 8192]`；决定 group_list 大小 |
| max_out_shape | ListInt | REQUIRED | - | 输出 shape 上限 `{A, BS, topK+1, H}`，长度必须为 4；推导 `Y=A*BS*(topK+1)` 与 `H` |
| token_dtype | Int | OPTIONAL | 0 | 0=FP16、1=BF16、2=dynamic_quant_int8；`[0,2]`；=2 时输出 dynamic_scale |
| need_schedule | Int | OPTIONAL | 0 | 0=仅 batching、1=先扫描接收数据再 batching；`[0,1]` |
| layer_num | Int | OPTIONAL | 0 | 层数，每层专家独立索引；`[0, expert_num]` |

### 3.2 shape / dtype 约束

**dtype 矩阵（三 profile，A5 全量对齐）**

| profile | token_dtype | schedule_context | y | group_list | 四个 id 类输出 | dynamic_scale | actual_token_num |
|---|---|---|---|---|---|---|---|
| P0 | 0 (fp16) | INT8 | **FP16** | INT64 | INT32 | FP32（空） | INT64 |
| P1 | 1 (bf16) | INT8 | **BF16** | INT64 | INT32 | FP32（空） | INT64 |
| P2 | 2 (int8) | INT8 | **INT8** | INT64 | INT32 | **FP32（有效）** | INT64 |

除 `y` 与 `dynamic_scale` 有效性外，其余输出 dtype 三 profile 恒定；`y` 的 dtype 由 infershape 依
token_dtype 动态设置（0→FP16、1→BF16、其它→INT8）。

**shape 约束**

- 关系式：$Y = A \times BS \times (topK+1)$；`y=[Y,H]`、`group_list=[expert_num,2]`、
  id 类输出 `=[Y]`、`actual_token_num=[1]`。
- 上限（tiling 硬校验）：$A \le 1024$（`MAX_SESSION_NUM`）、$topK+1 \le 64$（`MAX_K_NUM`）、
  `expert_num` $\le 8192$（`EXPERT_IDX_MAX`）；$M \le 64$（README 约束，运行时取自
  `ScheduleContext.common.micro_batch_num`）。
- $BS$ / $Y$ / $H$ 泛化无硬上限（受内存限制）。
- 量化排布：token_dtype=2 时 INT8 数据与 FP32 scale 在 `token_data` 中连续排布，
  每 token 尾部额外 32 字节（`BLOCK_BYTES`）承载 scale。

**功能路径矩阵（6 条组合全部有效）**

| need_schedule | token_dtype | TilingKey | 说明 |
|:---:|:---:|:---:|---|
| 0 | 0 / 1 / 2 | 100 (NORM) | 仅 batching：排序→gather→group_listing |
| 1 | 0 / 1 / 2 | 101 (RECV) | 接收+batching：扫描 token_info→排序→gather→group_listing |

TilingKey 只由 `need_schedule` 决定；token_dtype 在 kernel 内部按 `contextInfo.tokenDtype` 分支。

### 3.3 通路

| 通路 | A2/A3 | 依据 |
|---|:---:|---|
| GE 图（GEIR） | ✅ | 算子 README「该接口支持图模式（GEIR）和单算子模式（aclnn）」；`op_graph/ffn_worker_batching_proto.h` REG_OP |
| aclnn 单算子 | ✅ | 对外接口 `aclnnFfnWorkerBatching`，规格见仓内 `ffn/ffn_worker_batching/docs/aclnnFfnWorkerBatching.md` |
| GE 图-静态 shape | ✅ | infershape 由 `max_out_shape` 属性静态推导 |
| GE 图-动态 shape | ✅ | 输入 `UnknownShapeFormat=ND` |
| torch_npu 单算子 | ❌ | 不涉及 |
| torch.compile 入图 | ❌ | 不涉及 |
| tf / onnx | ❌ | 无 plugin |
| 融合规则 | ❌ | 算子自身即融合算子，不涉及 graph_pass 融合 pass |

### 3.4 产品

| 产品(SoC) | A2/A3 现状 | 编译宏架构 | SocVersion |
|---|:---:|---|---|
| Atlas A2 训练/推理系列（Ascend910B） | ✅ | DAV_2201(arch22) | ascend910b |
| Atlas A3 训练/推理系列（Ascend910_93） | ✅ | DAV_2201(arch22) | ascend910_93 |

## 4. 本次需求目标架构

| 项目 | 本次新增 |
|---|---|
| 产品 | Atlas A5 训练/推理系列 |
| 芯片号 | Ascend950（DT/PR）；实测 Ascend950DT_9584 |
| 编译宏架构 | DAV_3510（arch35） |
| SocVersion 配置名 | ascend950 |
| CANN 版本 | 9.1.0（含 Ascend950 platform_config，NpuArch=3510） |
| 驱动版本 | 7.0.t9.0.B827 |

实机前提：Ascend950DT_9584 设备可用（runtime `GetCurNpuArch()=DAV_3510`），满足 A5 真实 NPU 精度验收。
芯片→架构映射依据 `npu-arch` 技能：Ascend910B / Ascend910_93 → DAV_2201；Ascend950DT/PR → DAV_3510。

> 运行时禁止硬编码核数 / UB 容量，须经 `PlatformAscendC`（`GetCoreNumAiv()` / `GetCoreMemSize(UB)`）
> 动态获取，A5 与 A2/A3 同一取值逻辑。

## 5. 新增范围

**无新增支持面。** 本次是代次移植：dtype 三 profile、shape 上限与关系式、五个属性及其取值范围、
单输入八输出原型、六条功能路径、GE 图 / aclnn 两条通路——逐项与 §3 的 A2/A3 基准一致，
不增不减。A5 不引入 arch35 独有的 FP8 / MXFP8 / HiF8 等窄类型。

新增的只是 **arch35(DAV_3510) 这一代次的实现路径本身**（RegBase 模板、UB 动态取值切分、
arch22/arch35 符号隔离），属实现细节，见 `02_design.md`。

性能要求：无独立于 A2 的性能指标，对标竞品 A100 baseline，数据见
`05_test_result/performance/`。

## 6. 附录

### 6.1【A2】`TILING_KEY_RECV_GATHER=102` 为已实现但从未启用的保留分支

kernel 定义了 `FfnWorkerBatchingRecvSpecProcess`（TilingKey 102），但
`ffn_worker_batching_tiling.cpp` 只 `SetTilingKey(100/101)`，**从未设置 102**。
A5 保持同一语义（可保留代码但不产生 102 的 tiling 分发），不作为对齐必需项。

### 6.2【A2】kernel 侧 `MAX_EXPERT_NUM=5120` 严于 tiling 的 `expert_num ≤ 8192`

对外声明的 `expert_num` 上限是 8192（tiling `EXPERT_IDX_MAX` 硬校验），但 kernel 片上暂存
约束为 5120。两者不一致是 A2 现状，A5 对齐不改。

### 6.3【A2】fp16/RECV 路径 group_list 在 expert_num>1024 时越界

`scan_group_listing_one_core.h` 的 UB buffer 仅容 1024 专家，`expert_num>1024` 时越界。
**A2 顶层同病**；按「A5 不得改动 A2 功能」的红线，本次只在 arch35 侧修（新增 `FlushOut()`
分批搬出 GM，阈值 `GROUP_LIST_UB_CAPACITY=1024`），A2 分支保留原状。

### 6.4【A2】`dynamic_scale` 在 token_dtype=0/1 时为空 tensor

输出恒定存在但无效，不是「不产出」。A5 对齐。

### 6.5【A5】多核确定性缺陷（本轮修复）

移植初期出现 `actual_token_num` 变负 / SyncStream 崩。三段式修复：输入 sentinel 预置、
mask 清零、计数输出 32B 对齐清零 + flush。实证：旧包 735/1053 fail → 修复包 0 NEG_TOKEN、
0 SyncStream。`03_spec.yaml` 的 `determinism.bitwise_reproducible=true` 在 A5 侧成立。

### 6.6【A5】本算子不走 TTK 验证

非计算类算子，`03_spec.yaml` 声明 `math_semantics.reference_oracle.absent: true`——
不存在单一 torch/numpy callable 能表达「解析 1024B 调度上下文 + 多字段 gather + group_listing」；
且输入是 1024 字节结构体，TTK 的随机输入生成构造不出合法 `schedule_context`。
改用算子仓自研 ST（直调 aclnn C API）+ CPU numpy golden 二进制对拍，
详见 `04_golden/GOLDEN_REF.md` 与 `05_test_result/` 各档说明块。

### 6.7【A2】`token_ids` / `expert_offsets` 的语义与原资料描述不符

原需求资料把两者写成「输出 token 在原始输入中的位置索引」与「在其所属专家分组内的偏移」。
**实际不是。** 内核 `op_kernel/ffn_wb_gather_out_all.h:170-171、184-185`：

```cpp
int64_t bsIndices = remainder / K;             // → token_ids
int64_t kIndices  = remainder - bsIndices * K; // → expert_offsets
```

即两者是源 token 的 **(bs, k) 坐标分解**；与 `session_ids` / `micro_batch_ids` 合起来，
四个 id 输出构成源 token 的四维坐标 `(session, micro_batch, bs, k)`，可唯一定位其来源。
原资料对这两个字段的描述与内核实际语义不符，此处按内核语义订正；A5 与 A2 语义相同。
