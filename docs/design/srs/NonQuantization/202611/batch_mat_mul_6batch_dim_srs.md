# BatchMatMul 支持 6 维 Batch SRS

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 文档标题 | BatchMatMul 支持 6 维 Batch SRS |
| 迭代/特性名称 | [Dev][非量化] aclnnBatchMatMul 支持 batch 最大到 6 维 |
| 算子类型 | 单算子（aclnn 接口 `aclnnBatchMatMul` + 静态图算子 `BatchMatMulV3`） |
| 目标仓库 | `cann/ops-nn` |
| 主领域目录 | NonQuantization |
| 责任人 | 黄科杰 |
| 更新时间 | 2026-12-03 |
| 文档版本 | v1.0 |
| 关联 STC | MMSkills `data/design/stc/NonQuantization/202611/batch_mat_mul_6batch_dim_stc.md`（未随本 PR 入库） |
| 关联里程碑/需求单 | 无（需求描述：BatchMatMul 支持 batch 最大到 6 维） |
| 关联 PR | https://gitcode.com/cann/ops-nn/pull/15161 |
| 关联 Issue | https://gitcode.com/cann/ops-nn/issues/9494 |

---

## 2. 需求背景

### 2.1 背景

`aclnnBatchMatMul` 是 BatchMatMul 家族的 eager 单算子接口。改造前 `CheckShape()` 对 `self`、`mat2`、`out`
均做 `dim == 3` 的硬校验，batch 广播也只比较第 0 维，空 tensor 判定依赖“首维 + M/N”的特判。

静态图算子 `BatchMatMulV3` 的 InferShape / Tiling 已按多个 batch 轴实现：tiling 维护
`batchA0..batchA3`（最多 4 个 batch 轴），InferShape 支持按 PyTorch 规则做 batch 维广播。
因此静态图可以表达、底层 tiling 也可以承接的多维 BatchMatMul，在 eager 接口被 rank 校验拦截，
两条通路能力不一致；同时 tiling 只解析 4 个 batch 轴，无法覆盖 7D/8D 输入。

### 2.2 目标

- `aclnnBatchMatMul` 接受 rank 3~8 的 `self` / `mat2` / `out`，即 batch 轴 1~6 维。
- 最后两维做矩阵乘，`self[-1] == mat2[-2]`；其余维为 batch 维，按 PyTorch 规则从右向左对齐广播。
- 输出 rank 为 `max(rank(self), rank(mat2))`，batch 维取广播结果，末两维为 `M = self[-2]`、`N = mat2[-1]`。
- arch35 `BatchMatMulV3` tiling 与 kernel 支持 6 个 batch 轴，7D/8D 输入可以正确切分并计算。
- 3 维输入的既有行为、dtype / format / cubeMathType 校验与执行路径保持不变。

### 2.3 范围

- **包含**：
  - `aclnnBatchMatMul` 的 shape 校验、输出 shape 推导、空 tensor 判定。
  - arch35 `BatchMatMulV3` tiling 的 batch 轴扩展、策略准入与 tiling data 结构。
  - arch35 `BatchMatMulV3` kernel 的 batch 索引扩展。
  - `aclnnBatchMatMul` 接口文档、算子 README、ascendir 文档与 UT。
- **不包含**：
  - `aclnnBatchMatMulWeightNz`（仍只支持 3 维 ND `self` + NZ `mat2`）。
  - 新增 dtype、format 或量化语义。
  - 新增独立算子；执行继续复用 `ExecBmmOpV2` / `BatchMatMulV3` / `BatchMatMulV2`。
  - 2 维输入（batch 轴为 0）。最小 rank 仍为 3，保持现有接口边界。
  - StreamK、L1 全载、iterbatch、mergebatch、matmul2mul 等特化策略对 5/6 个 batch 轴的支持。

---

## 3. 方案简述

| 层次 | 要点 |
| --- | --- |
| Host / aclnn | 重写 `CheckShape`：rank 3~8、K 轴匹配、batch 维从右向左广播、`out` 与广播结果全等；`CheckBmmResIsEmpty` 改为按 `out` 是否为空判定 |
| 执行 | 不新增分支，仍调用 `ExecBmmOpV2`，由其完成 V3/V2 路由 |
| Tiling | `BatchMatMulV3Tiling` 增加 rank 上限参数（`BatchMatMulV3` 入口为 8，继承类默认 6）；`MatMulV3BatchInfo` 与 tiling data 扩展第 5/6 个 batch 轴；5/6 轴场景仅 BASE 策略承接 |
| Kernel | ASW block 的 batch 索引由 4 轴扩展到 6 轴，A/B 的 batch 下标按轴取模以支持广播 |
| 测试/交付 | opapi / op_host UT 表驱动 + TTK aclnn / kernel 通路；覆盖 3~8 维、广播、空 tensor、非法 rank 与 shape |

核心原则：

- 只放开接口层与 tiling 的 rank 上限，不改变 3 维输入的任何既有分支。
- 输出 shape 是唯一真值：host 侧推导的广播 batch 必须与 `out` 完全一致，否则返回 `ACLNN_ERR_PARAM_INVALID`。
- rank 上限 8 只对 `BatchMatMulV3` 生效；继承 `BatchMatMulV3Tiling` 的算子（如 FusedMatMul）保持上限 6。
- 空 tensor 的早退语义由“输出是否为空”决定；`K == 0` 但 `M / N` 非零时仍需进入 kernel 产出全零结果。

---

## 4. 数学定义与语义

```text
out[b0, ..., b5, :, :] = self[a0, ..., a5, :, :] @ mat2[c0, ..., c5, :, :]
```

- 记 `A = self`，`B = mat2`，`A_batch`、`B_batch` 为去掉末两维后的 batch 形状，长度分别为 `rank(A) - 2`、`rank(B) - 2`。
- `out_batch = broadcast(A_batch, B_batch)`：从右向左逐轴比较，长度不足的一侧缺失轴视为 1；
  每一轴上两侧相等或其中一侧为 1，否则不可广播。
- `out.shape = out_batch + [A[-2], B[-1]]`，`rank(out) = max(rank(A), rank(B))`。
- 第 `i` 个 batch 轴（从右向左计数）上，取值为 1 的一侧按另一侧取值参与计算。
- `out.dtype` 沿用接口现有推导规则（FLOAT16 / BFLOAT16 / FLOAT32，16in32out 由 cubeMathType 决定）。

示例：

| self | mat2 | out | 说明 |
| --- | --- | --- | --- |
| `[2, 3, 4, 5]` | `[2, 3, 5, 6]` | `[2, 3, 4, 6]` | 2 个 batch 轴，逐轴相等 |
| `[2, 1, 3, 4, 5]` | `[1, 1, 5, 6]` | `[2, 1, 3, 4, 6]` | 3 个 batch 轴，两侧各有 1 |
| `[1, 2, 3, 4]` | `[5, 2, 4, 6]` | `[5, 2, 3, 6]` | 首轴一侧为 1 |
| `[2, 3, 4, 5, 6, 7, 8]` | `[2, 3, 4, 5, 6, 8, 9]` | `[2, 3, 4, 5, 6, 7, 9]` | 5 个 batch 轴（rank 7） |
| `[2, 3, 4, 5, 6, 7, 8, 9]` | `[2, 3, 4, 5, 6, 7, 9, 10]` | `[2, 3, 4, 5, 6, 7, 8, 10]` | 6 个 batch 轴（rank 8），仅 BASE 策略 |

---

## 5. 输入输出规格

### 5.A 张量接口型（aclnnBatchMatMul）

#### 5.A.1 输入 — 张量参数

| 参数名 | 必选/可选 | dtype | format | shape / 存储语义 | 说明 |
| --- | --- | --- | --- | --- | --- |
| self | 必选 | FLOAT16 / BFLOAT16 / FLOAT32（沿用现有组合规则） | ND / FRACTAL_NZ（沿用现有约束） | viewShape rank 3~8；`self[-1] == mat2[-2]` | 左矩阵，最后两维为 M、K |
| mat2 | 必选 | 同 self（或按现有 dtype 推导规则） | ND / FRACTAL_NZ（沿用现有约束） | viewShape rank 3~8；batch 维与 self 从右向左广播 | 右矩阵，最后两维为 K、N |
| out | 必选（输出） | 沿用现有推导规则 | ND | viewShape rank 3~8 | 作为输出张量传入，shape 必须等于广播结果 |

#### 5.A.2 输入 — 标量 / 属性

| 参数名 | 类型 | 取值 / 约束 | 说明 |
| --- | --- | --- | --- |
| cubeMathType | int8 | 沿用现有校验取值 | 计算精度模式，语义不变 |

#### 5.A.3 输出

| 输出名 | dtype | format | shape | 说明 |
| --- | --- | --- | --- | --- |
| out | 沿用现有推导规则 | ND | `broadcast(self_batch, mat2_batch) + [self[-2], mat2[-1]]` | 与 host 推导结果完全一致 |

### 5.B 迭代算子型（BatchMatMulV3，arch35）

#### 5.B.1 输入规格

| 输入项 | 说明 |
| --- | --- |
| 量化场景 | 非量化 |
| dtype | FLOAT16 / BFLOAT16 / FLOAT32（组合规则不变） |
| shape | `self` / `mat2` / `out` 的 rank 上限为 8（`BATCH_DIM_MAX_BMM_V3`）；batch 轴从右向左对齐广播；继承类默认上限仍为 6 |
| batch 轴约束 | `batchA`、`batchB`、`batchC`（各 6 轴乘积）必须为正且不超过 `uint32` 上限；0 尺寸 batch 轴在图模式按参数非法上报 |
| transpose | 非连续 / 转置布局沿用现有判定 |
| format | ND；NZ 沿用现有约束 |
| 其他 | bias（可选）的 batch 轴校验同步扩展到第 5/6 轴 |

#### 5.B.2 输出规格

| 输出项 | 说明 |
| --- | --- |
| shape | `broadcast(self_batch, mat2_batch) + [M, N]` |
| dtype | 沿用现有推导 |
| format | ND |

---

## 6. 约束条件

| 约束项 | 条件 | 说明 / 校验失败表现 |
| --- | --- | --- |
| rank | `3 <= rank(self), rank(mat2), rank(out) <= 8`（WeightNz 接口为 3） | aclnn 返回 `ACLNN_ERR_PARAM_INVALID`，日志含实际 rank |
| out rank | `rank(out) == max(rank(self), rank(mat2))` | `ACLNN_ERR_PARAM_INVALID` |
| K 轴 | `self[-1] == mat2[-2]` | `ACLNN_ERR_PARAM_INVALID` |
| batch 广播 | 从右向左逐轴相等或其中一侧为 1 | `ACLNN_ERR_PARAM_INVALID` |
| out batch | 每一轴等于广播结果；一侧为 1 时取另一侧（含 0） | `ACLNN_ERR_PARAM_INVALID` |
| M / N | `out[-2] == self[-2]`，`out[-1] == mat2[-1]` | `ACLNN_ERR_PARAM_INVALID` |
| 空 tensor | `out` 任一维为 0 时早退，workspace 为 0 并返回成功 | `K == 0` 且 `M / N` 非零时必须进入 kernel，不早退 |
| 图模式 batch 轴 | `batchA / batchB / batchC > 0` 且不超过 `uint32` 上限 | tiling 失败并上报参数非法（0 尺寸 batch 轴仅 eager 路径早退） |
| 继承类 rank | 继承 `BatchMatMulV3Tiling` 的算子（如 FusedMatMul）rank 上限保持 6 | 超过 6 时沿用现有“<= 6”拦截 |
| 策略准入 | 实际使用第 5/6 个 batch 轴时仅 BASE 策略承接 | 其余特化策略 `IsCapable` 返回 false，ASW 强制 high-level 模板 |
| format | 沿用现有 `CheckFormat`；WeightNz 接口不扩维 | `ACLNN_ERR_PARAM_INVALID` |

---

## 7. 交付标准

| 交付范围 | 当前迭代 |
| --- | --- |
| 交付通路 | aclnn（`aclnnBatchMatMul` 两段式接口）；静态图 `BatchMatMulV3` |
| 动静要求 | 静态 shape 与动态 shape 均按 rank 规则校验，动态维不改变 rank 规则 |
| 精度标准 | 与 3 维基线一致；FP16 / BF16 以 FP32 累加结果为 golden |
| 性能标准 | 3 维及 4 维以内路径无劣化；新增维度只增加 host 侧 batch 校验开销 |
| 兼容 | 3 维输入行为、错误码、空 tensor 语义不变；继承类 tiling 行为不变 |
| 客户场景索引 | 通用场景（多维 batch 的矩阵乘） |
| 相关设计文档索引 | `matmul/batch_mat_mul_v3/docs/aclnnBatchMatMul.md`、`ascendir_BatchMatMulV3.md` |
| 维测相关索引 | PR 15161 的 CI 报告与 TTK 结果归档 |

验收记录（PR 15161，head `4ef161d244`）：

| 验证项 | 结果 | 说明 |
| --- | --- | --- |
| opapi UT（`mat_mul_v3`） | 993/993 PASS | 含 `test_aclnn_batch_matmul.cpp` 新增的多维 / 广播 / 非法 rank 用例 |
| op_host UT（`batch_mat_mul_v3`、`mat_mul_v3`、`fused_mat_mul`、`transpose_batch_mat_mul`、`transpose_quant_batch_mat_mul`、`gemm_syrk`） | 1874/1874 PASS | 含 7D / 8D / 6 轴广播 / 合并 batch / 转置 / FP32 tiling 用例；FusedMatMul 7D / 8D 确认仍被“<= 6”拦截 |
| TTK kernel（自定义 tiling + kernel） | 7/7 PASS | rank 6 对照 + rank 7/8 + 6 轴广播 + merge batch，FP16 / BF16 / FP32 |
| TTK aclnn | 18/24 PASS | rank 3~6、广播、空 tensor、dtype 覆盖全部通过；rank 7/8 失败 6 条为 JIT 包未携带 kernel config、回退内置 kernel 所致，不作为 kernel 验收依据 |
| 性能（950PR，run=20） | PR/master = 0.995~1.015 | 3 维 7 条 shape，均值 1.003，无回归 |

---

## 8. 具体方案描述

### 8.1 通路 / 调用链

```text
eager：aclnnBatchMatMulGetWorkspaceSize
         -> CheckNotNull -> dtype / format 规则（不变）
         -> CheckShape（rank 3~8、K 轴、batch 广播、out 全等）
         -> CheckFormat / CheckMathType（不变）
         -> CheckBmmResIsEmpty(out)
              true  -> workspace = 0，直接返回成功
              false -> ExecBmmOpV2（V3 / V2 路由不变）-> aclnnBatchMatMul 执行
静态图：BatchMatMulV3 -> InferShape（不变）-> BatchMatMulV3Tiling(maxShapeDims = 8) -> kernel
```

`ExecBmmOpV2` 内部的 batch 提取与输出 size 推导已按 rank 8 实现，本 PR 不修改该 util。

### 8.2 Host 校验（aclnn）

```text
CheckShape(self, mat2, out, allowMultiBatch = true)
  maxRank      = allowMultiBatch ? 8 : 3          // WeightNz 入口传 false
  1. rank(self/mat2/out) 均在 [3, maxRank]
  2. mat2 为 NZ 时 K 轴 / N 轴不能为 1            // 沿用现有约束
  3. self[-1] == mat2[-2]
  4. rank(out) == max(rank(self), rank(mat2))
  5. 对 i = 0 .. rank(out) - 3（从右向左）：
        a = self 的第 i 个 batch 轴（缺失记 1），b = mat2 的第 i 个 batch 轴（缺失记 1）
        a != b && a != 1 && b != 1           -> 不可广播，报错
        out 的第 i 个 batch 轴 != (a == 1 ? b : a) -> 报错
  6. out[-2] == self[-2]，out[-1] == mat2[-1]
```

- 第 5 步中 0 是合法的广播源：`0` 对 `1` 时结果为 0，只有取值为 1 的一侧让位。
- `CheckBmmResIsEmpty` 由原来的“首维 + M/N 特判”改为 `out->IsEmpty()`，任意 batch 轴为 0 都能正确早退；
  `K == 0` 且 `M / N` 非零时 `out` 非空，不早退。

### 8.3 Tiling（arch35 BatchMatMulV3）

- **输入约束**：`ExtractMatrixBatchInfo` 用成员 `maxShapeDims_` 校验 `self` / `mat2` / `out` 的 rank。
  `BatchMatMulV3Tiling` 构造函数新增 `maxShapeDims` 参数，默认 `BATCH_DIM_MAX = 6`（继承类行为不变），
  仅 `BatchMatMulV3TilingFunc` 入口传入 `BATCH_DIM_MAX_BMM_V3 = 8`。
- **batch 提取**：`batchX3..batchX0` 沿用原逻辑，依次取 `shape[rank - 2]` 至 `shape[rank - 5]`；
  新增 `batchX4 = shape[rank - 7]`（rank >= 7）、`batchX5 = shape[rank - 8]`（rank = 8），维不存在时取 1；
  `batchA / batchB / batchC` 改为 6 轴乘积。
- **合法性校验**：`ValidateMatrixBatchInfo` 增加 `batch4Invalid`、`batch5Invalid` 两级广播校验，
  并要求 `batchA / batchB / batchC` 为正且不超过 `uint32` 上限；bias 的 `batchBias4 / batchBias5`
  同步纳入乘积与逐轴校验。
- **策略准入**：`MatMulV3BatchInfo` 新增 `HasExtendedBatch()`（第 5/6 轴任一非 1）与 `IsEqualBatch()`（6 轴全等）。
  `HasExtendedBatch()` 为真时仅 BASE 策略承接：ASW tiling 强制 `HIGH_LEVEL` 模板，
  ASW basic / L1 全载 / StreamK / iterbatch / mergebatch / matmul2mul 等特化策略 `IsCapable` 返回 false。
- **tiling data**：`BatchMatMulV3TilingData` 尾部追加
  `aBatchDim4 / aBatchDim5 / bBatchDim4 / bBatchDim5 / cBatchDim4 / cBatchDim5`，默认值 1，
  追加在结构体尾部，已有字段的偏移不变；共享该结构的 TQBMM tiling UT 期望值同步追加 6 个默认值。
  `MergeBatchAndMAxis` 合并 batch 后同步把第 5/6 轴置 1。
- **兼容**：依赖旧 tiling data 的调用方未写入的 `aBatchDim4 / 5` 等槽位为 0 时，kernel 侧归一化为 1。

### 8.4 Kernel（arch35 BatchMatMulV3）

- **执行流程**：BASE high-level 模板不变，只扩展 `BatchMatMulAswBlock` 的 batch 索引能力。
- **关键逻辑**：`BmmAswBlockArgs` 的 A / B / C batch 维由 4 个扩展为 6 个，
  `batchCnt` 为 C 侧 6 轴乘积；`CalcGMOffset` 先对 block 线性下标做 6 级除法 / 取模分解得到 C 的 6 个 batch 下标，
  A / B 的每一级下标用 `cIndex % batchX` 得到，天然支持逐轴广播。
- **兼容**：`Init` 读取 tiling data 时对追加槽位 `aBatchDim4 / 5` 等做 `0 -> 1` 归一化，
  未追加槽位的旧 tiling 结果不会被误判为 0 尺寸 batch。

### 8.5 文档与接口

- `matmul/batch_mat_mul_v3/docs/aclnnBatchMatMul.md` / `_en.md`：接口说明改为 rank 3~8，
  补充广播示例、空 tensor 说明、性能说明（第 5/6 个 batch 轴仅 BASE 策略）与约束表。
- `matmul/batch_mat_mul_v3/README.md` / `_en.md`、`docs/zh/op_api_list.md` / `docs/en/op_api_list.md`：
  维度说明同步为 3~8 维。
- `matmul/batch_mat_mul_v3/docs/ascendir_BatchMatMulV3.md` / `_en.md`：同步 6 个 batch 轴约束。

---

## 9. 软件设计与接口总览

### 9.1 模块职责

| 模块 | 说明 |
| --- | --- |
| Host | aclnn 入参校验（rank、K 轴、batch 广播、out 一致性）、空 tensor 早退、V3/V2 路由 |
| Tiling | rank 上限参数化、6 轴 batch 提取与校验、策略准入、tiling data 扩展 |
| Kernel | ASW block 6 轴 batch 索引与偏移计算 |
| 测试 | opapi UT / op_host UT 表驱动，TTK aclnn 与 kernel 通路精度验证 |

### 9.2 接口列表（与实现对齐）

| 接口项 | 说明 |
| --- | --- |
| Host API | `aclnnBatchMatMulGetWorkspaceSize` / `aclnnBatchMatMul`；`CheckShape(…, allowMultiBatch)`；`CheckBmmResIsEmpty(out)` |
| Tiling 入口 | `BatchMatMulV3Tiling(gert::TilingContext*, uint64_t maxShapeDims = BATCH_DIM_MAX)` |
| 常量 | `BATCH_DIM_MAX = 6`（继承类默认）；`BATCH_DIM_MAX_BMM_V3 = 8`（BatchMatMulV3 入口） |
| Tiling 数据结构 | `MatMulV3BatchInfo`（新增 `batchA4/A5`、`batchB4/B5`、`batchC4/C5`、`IsEqualBatch()`、`HasExtendedBatch()`）；`BatchMatMulV3TilingData`（新增 6 个 batch 槽位） |
| Kernel | `BatchMatMulAswBlock` / `BmmAswBlockArgs`（`batch_mat_mul_v3_asw_block_advanced.h`） |
| 对外接口 | `aclnnBatchMatMul`（rank 3~8）；`BatchMatMulV3` 图算子（rank 上限 8） |

---

## 10. 错误码与日志

| 场景 | 返回码 | 日志关键字（英文） | 触发条件 |
| --- | --- | --- | --- |
| rank 非法 | `ACLNN_ERR_PARAM_INVALID`（161002） | `Rank of self, mat2 and out should be in` | 任一输入 / 输出 rank 不在 `[3, 8]`（WeightNz 为 `[3, 3]`） |
| K 轴不匹配 | `ACLNN_ERR_PARAM_INVALID` | `self's last dim and mat2's penultimate dim should be same` | `self[-1] != mat2[-2]` |
| out rank 非法 | `ACLNN_ERR_PARAM_INVALID` | `out rank should be max(rank(self), rank(mat2))` | `rank(out)` 不等于两侧 rank 的较大值 |
| batch 不可广播 | `ACLNN_ERR_PARAM_INVALID` | `self's batch dim and mat2's batch dim cannot broadcast` | 某一 batch 轴两侧既不相等也都不为 1 |
| out batch 不匹配 | `ACLNN_ERR_PARAM_INVALID` | `out's batch dim does not match input broadcast result` | `out` 某一 batch 轴不等于广播结果 |
| M / N 不匹配 | `ACLNN_ERR_PARAM_INVALID` | `output's shape does not match input` | `out[-2]`、`out[-1]` 与输入不一致 |
| 图模式 rank 超限 | tiling 失败 | `The shape dims of self, mat2, out must be less than or equal to` | rank 超过入口上限（8 或继承类 6） |
| 图模式 batch 轴非法 | tiling 失败 | `must be positive and fit in uint32` | batch 轴为 0 或乘积超过 `uint32` 上限 |

---

## 11. 外部依赖

| 依赖项 | 内容 | 影响级别 |
| --- | --- | --- |
| CANN / 编译器 / 算子库版本 | 当前 master 配套版本，无新增依赖 | 低 |
| 硬件型号 / SOC | arch35 tiling / kernel 改动面向 Ascend 950 系列；其他架构沿用现有路由与实现 | 中 |
| 上下游算子 / Pass | 复用 `ExecBmmOpV2`、`BatchMatMulV3` / `BatchMatMulV2`，无新增依赖 | 低 |
| 测试框架与 golden | TTK（aclnn / kernel 通路）、opapi UT、op_host UT | 中 |

---

## 12. 待确认事项

1. eager 路径 rank 7/8 的精度验收：JIT custom 包未携带 kernel config 时会回退内置 kernel，需以全量包或 CI 环境复核。
2. StreamK、L1 全载、iterbatch、mergebatch、matmul2mul 等特化策略对第 5/6 个 batch 轴的支持排期。
3. 2 维输入（无 batch 轴）是否放开，以及放开后与 `aclnnMatmul` 的边界。
4. `aclnnBatchMatMulWeightNz` 是否需要同步扩展 `self` 的 batch 维。

---

## 13. 修订记录

| 版本 | 日期 | 作者 | 说明 |
| --- | --- | --- | --- |
| v1.0 | 2026-12-03 | 黄科杰 | 依据 PR 15161 最终实现（head `4ef161d244`）整理：补充 rank 上限参数化、5/6 轴仅 BASE 策略、图模式 0 尺寸 batch 轴口径与 kernel 6 轴索引 |

---

## 附录 A：与 STC 的交叉检查清单

- [x] 每个必选 / 可选输入在 STC 中有至少一条用例（含 null / 非法路径）。
- [x] dtype × format 矩阵中每一格要么有 happy path，要么在约束中明确禁止并有用例命中报错。
- [x] Tiling 准入条件（rank 上限、0 尺寸 batch 轴、仅 BASE 策略）在 UT 或 TTK 用例中有对照。
- [x] 精度 / 性能交付标准在 PR 15161 的测试记录中可追溯到具体结果。
