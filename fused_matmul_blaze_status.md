# FusedMatMul 2D/3D 各 opType Kernel 实现 & Blaze 切换全景图

## 核心原则

1. **芯片隔离**: 仅 DAV_3510 (Ascend950) 切换 Blaze，DAV_RESV (1952) 保持 BASIC_LEVEL
2. **父模板依赖**: FMM 复用 MM/BMM 的 tiling 模板，父模板已切 Blaze 则 FMM 可切，否则不能切
3. **判断条件**: `(opType == "relu" || opType == "") && compileInfo_.npuArch != NpuArch::DAV_RESV`

---

## 一、MM/BMM 全部父模板状态

### 1.1 ASWT / FullLoad / StreamK (已切 TENSOR_LEVEL)

| # | 父类 | 节点类型 | TENSOR_LEVEL 条件 | DAV_RESV 隔离 | Kernel Binary Slot |
|---|------|----------|-------------------|---------------|-------------------|
| 1 | `MatMulV3BasicAswtTiling` | MatMulV3 | `nodeType=="MatMulV3" && !isAvoidTensorApi` | ✅ 显式 | ✅ NO/A/B FullLoad + fixpipe |
| 2 | `MatMulV3BasicStreamKTiling` | MatMulV3/FusedMatMul | 非 (FusedMatMul && !(relu\|\|empty)) | ✅ 间接 | ✅ STREAM_K / SK_SPLIT_K / fixpipe |
| 3 | `BatchMatMulV3AswBasicTiling` | BatchMatMulV3 | `nodeType=="BatchMatMulV3"` | ✅ 显式 | ✅ NO_FULL_LOAD + FOR_BATCH |
| 4 | `BatchMatMulV3AswAL1FullLoadBasicTiling` | BatchMatMulV3 | `npuArch!=DAV_RESV` | ✅ 显式 | ✅ A_FULL_LOAD + FOR_BATCH |
| 5 | `BatchMatMulV3AswBL1FullLoadBasicTiling` | BatchMatMulV3 | `npuArch!=DAV_RESV` | ✅ 显式 | ✅ B_FULL_LOAD + FOR_BATCH |
| 6 | `BatchMatMulV3BasicStreamKTiling` | BatchMatMulV3 | `npuArch!=DAV_RESV` | ✅ 显式+未注册 | ✅ STREAM_K ON_THE_FLY + FIXPIPE |

### 1.2 IterBatch / MergeBatch / K=0 / 其他 (不可切 Blaze)

| # | 父类 | 节点类型 | API Level | DAV_RESV | Blaze | 说明 |
|---|------|----------|:---------:|:--------:|:-----:|------|
| 7 | `BatchMatMulV3IterBatchBasicApiTiling` | BatchMatMulV3 | BASIC_LEVEL (硬编码) | ✅ 已注册 | ❌ | `SINGLE_BIAS_MODEL`(=1) |
| 8 | `BatchMatMulV3IterBatchTiling` | BatchMatMulV3 | HIGH_LEVEL (默认) | ❌ 未注册 | ❌ | 高阶 API |
| 9 | `BatchMatMulV3MergeBatchBasicApiTiling` | BatchMatMulV3 | BASIC_LEVEL (硬编码) | ❌ 未注册 | ❌ | `MERGE_BATCH_MODEL`(=3) |
| 10 | `BatchMatMulV3KEqZeroTiling` | BatchMatMulV3 | BASIC_LEVEL (硬编码) | ❌ 未注册 | ❌ | `K_EQUAL_ZERO`(=2), AIV-only |
| 11 | `MatMulV3KEqZeroTiling` | MatMulV3 | BASIC_LEVEL (硬编码) | ❌ 未注册 | ❌ | `K_EQUAL_ZERO`(=2), AIV-only |
| 12 | `BatchMatMulV3ToMulTiling` | BatchMatMulV3 | BASIC_LEVEL (硬编码) | ❌ 未注册 | ❌ | `BATCH_MATMUL_TO_MUL`(=2) |
| 13 | `BatchMatMulV3IterBroadcastBasicApiTiling` | BatchMatMulV3 | **TENSOR_LEVEL** | ❌ 未注册 | ✅ | 唯一 TENSOR_LEVEL 的 batch basicapi |

**结论**: #1-#6 已支持 TENSOR_LEVEL，FMM 可安全切换 relu/empty。#7-#12 均为 BASIC_LEVEL 或 HIGH_LEVEL，无 TENSOR_LEVEL 路径，FMM 不能切。

---

## 二、FMM 子模板继承关系

| FMM 子类 | 继承自 | 重写 GetTilingKey()? | API Level 逻辑 |
|----------|--------|:---:|----------------|
| `FusedMatMulAswBasicApiTiling` | MM #1 | ✅ | relu/empty → TENSOR (非 DAV_RESV)；gelu → BASIC；其他 → BASIC |
| `FusedMatMulBatchAswBasicApiTiling` | BMM #3 | ✅ | scale_add → BASIC (独立 Blaze kernel)；relu/empty → TENSOR (非 DAV_RESV)；其他 → BASIC |
| `FusedMatMulBatchAswAL1FullLoadBasicTiling` | BMM #4 | ✅ | relu/empty → TENSOR (非 DAV_RESV)；其他 → BASIC |
| `FusedMatMulBatchAswBL1FullLoadBasicTiling` | BMM #5 | ✅ | relu/empty → TENSOR (非 DAV_RESV)；其他 → BASIC |
| `FusedMatMulStreamKTiling` | MM #2 | ❌ | 继承父类：relu/empty → TENSOR (非 DAV_RESV) |
| `FusedMatMulBatchStreamKTiling` | BMM #6 | ✅ | relu/empty → TENSOR (非 DAV_RESV)；其他 → BASIC |

---

## 三、2D MM 场景 (BATCH_ITER_MODEL = FOR_BATCH = 0)

### 3.1 opType = "" (NONE) / "relu" ✅ 已切 Blaze (DAV_3510)

| Tiling 策略 | Full Load | L0C2Out | API Level | Blaze Kernel | non-Blaze Fallback |
|-----------|:---------:|:-------:|:---------:|---|---|
| ASWT | NO/A/B | ON_THE_FLY | **TENSOR** | `MatMulBasicKernel` / `MatMulAL1FullLoadKernel` / `MatMulBL1FullLoadKernel` | `MatMulActKernel` |
| ASWT | NO/B | 1V2_FIXPIPE | **TENSOR** | `MatMulFixpipeOptiTensorKernel` / `MatMulBL1FullLoadKernel` | `MatMulFixpipeOptiActKernel` |
| StreamK | NO | ON_THE_FLY / FIXPIPE | **TENSOR** | `MatMulStreamKKernel` | `MatMulStreamKActKernel` |

### 3.2 opType = "16cast32"

| Tiling 策略 | Full Load | L0C2Out | API Level | Kernel | Blaze |
|-----------|:---------:|:-------:|:---------:|--------|:-----:|
| ASWT | NO/A/B | ON_THE_FLY | BASIC | CMCT `MatMulActKernel` | ❌ |
| ASWT | NO/B | 1V2_FIXPIPE | BASIC | CMCT `MatMulFixpipeOptiActKernel` | ❌ |
| StreamK | NO | ON_THE_FLY / FIXPIPE | BASIC | CMCT `MatMulStreamKActKernel` | ❌ |

### 3.3 opType = "add" / "mul"

| Tiling 策略 | Full Load | L0C2Out | API Level | Kernel | Blaze | 说明 |
|-----------|:---------:|:-------:|:---------:|--------|:-----:|------|
| ASWT | NO | ON_THE_FLY | BASIC | CMCT `MatMulMixWithoutQueKernel` / `MatMulActKernel` | ❌ | 需 x3 |
| ASWT | A/B | ON_THE_FLY | BASIC | CMCT `MatMulMixWithoutQueKernel` | ❌ | 需 x3 |
| ASWT | NO/B | 1V2_FIXPIPE | BASIC | CMCT `MatMulFixpipeOptiActKernel` | ❌ | 需 x3 |
| StreamK | NO | ON_THE_FLY / FIXPIPE | BASIC | CMCT `MatMulStreamKActKernel` | ❌ | 需 x3 |

### 3.4 opType = "gelu_erf" / "gelu_tanh"

| Tiling 策略 | Full Load | API Level | Kernel | Blaze | 说明 |
|-----------|:---------:|:---------:|--------|:-----:|------|
| ASWT | NO | BASIC | CMCT `MatMulGeluMixWithoutQueActKernel` | ❌ | 仅 BASIC, AIV epilogue |

---

## 四、3D BMM 场景 (BATCH_ITER_MODEL = FOR_FUSED_BATCH = 4)

### 4.1 opType = "" (NONE) / "relu" ✅ 已切 Blaze (DAV_3510)

| Tiling 策略 | Full Load | API Level | Blaze Kernel | non-Blaze Fallback |
|-----------|:---------:|:---------:|---|---|
| BMM ASWT | NO | **TENSOR** | `MatMulBasicKernel` (+batch) | `MatMulActKernel` (+batch) |
| BMM A-FullLoad | A | **TENSOR** | `MatMulAL1FullLoadKernel` (+batch) | `MatMulActKernel` (+batch) |
| BMM B-FullLoad | B | **TENSOR** | `MatMulBL1FullLoadKernel` (+batch) | `MatMulActKernel` (+batch) |
| BMM StreamK | NO | **TENSOR** | `MatMulStreamKKernel` (+batch) | `MatMulStreamKActKernel` (+batch) |

### 4.2 opType = "add" / "mul"

| Tiling 策略 | Full Load | API Level | Kernel | Blaze | 说明 |
|-----------|:---------:|:---------:|--------|:-----:|------|
| BMM ASWT | NO | BASIC | CMCT `MatMulMixWithoutQueKernel` (+batch, +batchX3) | ❌ | 需 x3 |
| BMM A/B-FullLoad | A/B | BASIC | CMCT `MatMulActKernel` (+batch, +batchX3) | ❌ | 需 x3 |
| BMM StreamK | NO | BASIC | CMCT `MatMulStreamKActKernel` (+batch, +batchX3) | ❌ | 需 x3 |

### 4.3 opType = "scale_add"

| Tiling 策略 | Full Load | L0C2Out | API Level (tiling key) | Kernel 实现 | 说明 |
|-----------|:---------:|:-------:|:---------:|---|------|
| BMM ScaleAdd | NO | 1V2_FIXPIPE | BASIC (占位) | **Blaze** `FusedMatMulWithScaleAddAswBasicKernel` | kernel 入口硬编码拦截，不经过 API_LEVEL 分支 |

> scale_add 没有独立 tiling 策略文件，tiling key 硬编码为 BASIC_LEVEL。但 kernel 实现是 Blaze 原生 (`GemmUniversal` + `BlockEpilogueFmmWithScaleAdd`)。kernel 入口 `if constexpr (isScaleAdd)` 直接调用 Blaze kernel 后 `return`，不经过 API_LEVEL 分支。这是历史遗留 hack。

---

## 五、其他 Batch Model（不可切 Blaze）

### 5.1 K_EQUAL_ZERO (MODEL = K_EQUAL_ZERO) — 父模板 #10/#11

| opType | Batch Model | API Level | Kernel | Blaze | 说明 |
|--------|:---:|:---------:|--------|:-----:|------|
| "" / relu | FOR_BATCH | HIGH | `MatMulInputKEqZeroClearOutput` (AIV-only) | ❌ | 不涉及 Cube |
| gelu_erf/tanh | FOR_BATCH | HIGH | `MatMulInputKEqZeroClearOutput` (AIV-only) | ❌ | 仅 2D |
| add | FOR_BATCH / FOR_FUSED_BATCH | BASIC | `MatMulInputKEqZeroCopyX3ToOutput` (AIV-only) | ❌ | 需 x3 |
| mul | FOR_BATCH / FOR_FUSED_BATCH | BASIC | `MatMulInputKEqZeroClearOutput` (AIV-only) | ❌ | |

### 5.2 ITER_BATCH (BATCH_ITER_MODEL = 1) — 父模板 #7/#8

| opType | L0C2Out | API Level | Kernel | Blaze |
|--------|:-------:|:---------:|--------|:-----:|
| "" / relu | ON_THE_FLY / 1V2_FIXPIPE | BASIC | CMCT `BatchMatMulActIterBatchKernel` | ❌ |
| add / mul | 1V2_FIXPIPE | BASIC | CMCT `BatchMatMulActIterBatchKernel` (+x3) | ❌ |

### 5.3 MERGE_BATCH (BATCH_ITER_MODEL = 3) — 父模板 #9

| opType | L0C2Out | API Level | Kernel | Blaze |
|--------|:-------:|:---------:|--------|:-----:|
| "" / relu | ON_THE_FLY | BASIC | CMCT `BatchMatMulActMergeBatchKernel` | ❌ |
| add / mul | 1V2_FIXPIPE | BASIC | CMCT `BatchMatMulActMergeBatchKernel` (+x3) | ❌ |

---

## 六、Blaze Kernel 能力

| Blaze Kernel | ReLU 支持 | Empty 支持 | batch 参数 | ReLU 实现方式 |
|---|:---:|:---:|:---:|---|
| `MatMulBasicKernel` | ✅ | ✅ | ✅ `batch=0` | 硬件 L0C→GM CopyL0C2GMTraitRelu |
| `MatMulStreamKKernel` | ✅ | ✅ | ✅ `batch=1` | AIV epilogue `AscendC::Relu()` |
| `MatMulAL1FullLoadKernel` | ✅ | ✅ | ✅ `batch=0` | 硬件 L0C→GM CopyL0C2GMTraitRelu |
| `MatMulBL1FullLoadKernel` | ✅ | ✅ | ✅ `batch=0` | ON_THE_FLY: 硬件; Fixpipe: 软件 Relu |

> **注**: `AscendC::Relu()` 软件实现不支持 `bfloat16_t`。opType="" 时不触发 ReLU 逻辑，无此限制。
> **StreamK 的 L0C2GM 不需要适配 relu**: StreamK 的 block MMAD 始终 plain copy 到 workspace，relu 在 epilogue 累加完成后才执行。如果在 L0C2GM 阶段加 relu，会导致 `relu(a) + relu(b) ≠ relu(a+b)` 的错误。

---

## 七、TilingKey 模板声明总结 (`fused_mat_mul_tilingkey.h`)

### AIC_ONLY 区域

| 条目 | API Level | Batch Model | Full Load | OpType | Tiling Struct |
|------|:---------:|:-----------:|:---------:|--------|---------------|
| 2D basicAswt 16cast32 | BASIC | FOR_BATCH | NO/A/B | 16CAST32 | MatMulV3BasicTilingData |
| 2D basicAswt relu/empty | **TENSOR** | FOR_BATCH | NO/A/B | NONE/RELU | MatMulV3BasicTilingData |
| iterbatch | BASIC | ITER_BATCH | NO | NONE/RELU | BatchMatMulV3IterBatchBasicTilingData |
| mergebatch | BASIC | MERGE_BATCH | NO | NONE/RELU | BatchMatMulV3MergeBatchBasicTilingData |
| 3D batch no full load | **TENSOR** | FOR_FUSED_BATCH | NO | NONE/RELU | FusedMatMulTilingData |
| 3D batch AL1/BL1 full load | **TENSOR** | FOR_FUSED_BATCH | A/B | NONE/RELU | BatchMatMulV3BasicTilingData |
| K=0 | HIGH | FOR_BATCH | NO | NONE/RELU/GELU/ADD/MUL | MatMulV3KEqZeroBasicTilingData |

### AIC_MIX 区域

| 条目 | API Level | Batch Model | Full Load | L0C2Out | OpType | Tiling Struct |
|------|:---------:|:-----------:|:---------:|:-------:|--------|---------------|
| 2D basicAswt 16cast32 | BASIC | FOR_BATCH | NO/B | FIXPIPE_1V2 | 16CAST32 | MatMulV3BasicTilingData |
| 2D add/mul no fullload | BASIC | FOR_BATCH | NO | ON_THE_FLY | ADD/MUL | MatMulV3BasicTilingData |
| 2D add/mul AL1/BL1 fullload | BASIC | FOR_BATCH | A/B | ON_THE_FLY | ADD/MUL | MatMulV3BasicTilingData |
| 2D add/mul fixpipe | BASIC | FOR_BATCH | NO/B | FIXPIPE_1V2 | ADD/MUL | MatMulV3BasicTilingData |
| 2D streamk add/mul | BASIC | FOR_BATCH | NO | ON_THE_FLY/FIXPIPE | ADD/MUL | MatMulV3BasicTilingData |
| 2D streamk 16cast32 | BASIC | FOR_BATCH | NO | ON_THE_FLY/FIXPIPE | 16CAST32 | MatMulV3BasicTilingData |
| 2D streamk relu/empty | **TENSOR** | FOR_BATCH | NO | ON_THE_FLY/FIXPIPE | NONE/RELU | MatMulV3BasicTilingData |
| 3D batch add/mul no fullload | BASIC | FOR_FUSED_BATCH | NO | ON_THE_FLY | ADD/MUL | FusedMatMulTilingData |
| 3D batch add/mul AL1/BL1 | BASIC | FOR_FUSED_BATCH | A/B | ON_THE_FLY | ADD/MUL | BatchMatMulV3BasicTilingData |
| scale_add | BASIC | FOR_FUSED_BATCH | NO | FIXPIPE_1V2 | SCALE_ADD | FusedMatMulTilingData |
| MergeBatch add/mul | BASIC | MERGE_BATCH | NO | FIXPIPE_1V2 | ADD/MUL | BatchMatMulV3MergeBatchBasicTilingData |
| gelu (A16 only) | BASIC | FOR_BATCH | NO | ON_THE_FLY | GELU_ERF/GELU_TANH | MatMulV3BasicTilingData |
| 3D batch streamk add/mul | BASIC | FOR_FUSED_BATCH | NO | ON_THE_FLY/FIXPIPE | ADD/MUL | BatchMatMulV3BasicTilingData |
| 3D batch streamk relu/empty | **TENSOR** | FOR_FUSED_BATCH | NO | ON_THE_FLY/FIXPIPE | NONE/RELU | BatchMatMulV3BasicTilingData |
| iterbatch | BASIC | ITER_BATCH | NO | FIXPIPE_1V2 | NONE/ADD/MUL/RELU | BatchMatMulV3IterBatchBasicTilingData |
| K=0 | BASIC | FOR_BATCH | NO | ON_THE_FLY | ADD/MUL | MatMulV3KEqZeroBasicTilingData |
| Batch K=0 | BASIC | FOR_FUSED_BATCH | NO | ON_THE_FLY | ADD/MUL | BatchMatMulV3BasicTilingData |

---

## 八、已完成的改动清单

### Kernel 层 (`fused_mat_mul.cpp`)
- ✅ TENSOR_LEVEL 条件从 `OPTYPE == F_OPTYPE_RELU` 改为 `OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_NONE`
- ✅ 所有 Blaze kernel 调用从硬编码 `OP_TYPE_RELU` 改为模板参数 `OPTYPE`
- ✅ 清理重复 STREAM_K 块
- ✅ 修复 2D relu 全载 non-Blaze fallback `OP_TYPE_EMPTY` → `OP_TYPE_RELU` (3 处)

### Tiling 层
- ✅ `fused_matmul_asw_basic_tiling.cpp`: 2D ASWT relu/empty → TENSOR_LEVEL (含 DAV_RESV 隔离)
- ✅ `fused_matmul_batch_asw_basic_tiling.cpp`: BMM ASWT relu/empty → TENSOR_LEVEL (含 DAV_RESV 隔离)
- ✅ `fused_matmul_basic_streamk_tiling.cpp`: BMM StreamK relu/empty → TENSOR_LEVEL (含 DAV_RESV 隔离)
- ✅ `matmul_v3_basic_streamk_tiling.cpp`: 2D StreamK FMM relu/empty → TENSOR_LEVEL (含 DAV_RESV 隔离)
- ✅ `fused_matmul_batch_asw_al1_full_load_basic_tiling.cpp`: BMM A-FullLoad relu/empty → TENSOR_LEVEL (含 DAV_RESV 隔离)
- ✅ `fused_matmul_batch_asw_bl1_full_load_basic_tiling.cpp`: BMM B-FullLoad relu/empty → TENSOR_LEVEL (含 DAV_RESV 隔离)

### TilingKey 模板 (`fused_mat_mul_tilingkey.h`)
- ✅ AIC_ONLY: 2D basicAswt BASIC→TENSOR (relu/empty)，16cast32 保留 BASIC
- ✅ AIC_ONLY: 3D batch no full load BASIC→TENSOR (relu/empty)
- ✅ AIC_ONLY: 3D batch AL1/BL1 full load BASIC→TENSOR (relu/empty)
- ✅ MIX: 2D streamk 拆分为 BASIC(add/mul/16cast32) + TENSOR(relu/empty)
- ✅ MIX: 3D batch streamk 拆分为 BASIC(add/mul) + TENSOR(relu/empty)

### UT
- ✅ Tiling UT: 更新 BMM relu golden keys (ASWT/StreamK/A-FullLoad/B-FullLoad)
- ✅ Tiling UT: 更新 2D relu golden keys (ASWT/StreamK/A-FullLoad/B-FullLoad/Fixpipe)
- ✅ Tiling UT: 更新 opType="" 的 golden key (11 个 case +1)
- ✅ ACLNN UT: 新增 BMM relu fp16 / BMM relu with bias / BMM empty fp16 / BMM empty with bias 正向 case
