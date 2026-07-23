# 代码检视报告

## 检视概览
- **算子名**: inplace_apply_keras_momentum（注册名 InplaceApplyKerasMomentum）
- **代码文件**（8 个，不含 examples）:
  1. `op_kernel/inplace_apply_keras_momentum.cpp`（Kernel 入口）
  2. `op_kernel/arch35/inplace_apply_keras_momentum.h`（Kernel 实现）
  3. `op_kernel/arch35/inplace_apply_keras_momentum_tiling_data.h`（TilingData 定义）
  4. `op_kernel/arch35/inplace_apply_keras_momentum_tiling_key.h`（TilingKey 定义）
  5. `op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp`（Tiling 实现）
  6. `op_host/inplace_apply_keras_momentum_def.cpp`（OpDef 定义）
  7. `op_host/inplace_apply_keras_momentum_infershape.cpp`（Infershape 实现）
  8. `op_graph/inplace_apply_keras_momentum_proto.h`（GEIR 原型）
- **代码侧别**: 混合（Kernel + Tiling + Proto）
- **检视文档**: cpp-secure.md, ascendc-topk.md, ascendc-api.md, ascendc-perf.md, cpp-general.md
- **总条例数**: 106
- **检视时间**: 2026-07-22
- **检视方法**: ascendc-code-review skill / workflows/file-review.md（4 阶段：概要+路由+预研 → 逐条检视 → 行号校对 → 撰写报告）

## 检视统计

| 状态 | 条例数 | 占比 |
|------|--------|------|
| PASS | 99 | 93.4% |
| FAIL（发现问题 HIGH）| 4 | 3.8% |
| SUSPICIOUS（需关注 MED/LOW）| 3 | 2.8% |

> 按 finding 计：HIGH 5 个、MED 1 个、LOW 3 个（GEN-4.2 含 2 FAIL + 1 SUSPICIOUS）

---

## 发现问题（HIGH 置信度）

### [SEC-4.1] 外部输入合法性校验 — var/accum/grad shape 一致性未校验

- **问题描述**: Tiling 代码 `GetShapeAttrsInfo` 仅读取 var (index 0) 的 shape 计算 `totalElements`，未读取或校验 accum (index 1) 和 grad (index 3) 的 shape 一致性。Kernel 侧使用来自 var 的 `totalElements_` 对三个 GM tensor（var/accum/grad）执行相同偏移和长度的访问。若 accum 或 grad 的实际元素数小于 var，Kernel 会越界访问 accum/grad 的 GM 内存。
- **代码片段**（`op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp` 行 92-114）:
  ```cpp
  static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t* totalElements, ge::DataType* dataType,
                                           uint8_t* useNesterov)
  {
      auto inputVar = context->GetInputShape(0);           // 仅读取 var (index 0) shape
      OP_CHECK_NULL_WITH_CONTEXT(context, inputVar);
      auto varShape = EnsureNotScalar(inputVar->GetStorageShape());
      *totalElements = varShape.GetShapeSize();            // totalElements 仅来自 var

      // 缺失：未读取 GetInputShape(1) (accum) 和 GetInputShape(3) (grad)
      // 缺失：未校验 var/accum/grad shape 一致性

      auto inputDesc = context->GetInputDesc(0);
      OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
      *dataType = inputDesc->GetDataType();

      const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
      OP_CHECK_IF(supportedDtypes.count(*dataType) == 0, OP_LOGE(context, "Unsupported dtype"), return ge::GRAPH_FAILED);

      const bool* useNesterovAttr = context->GetAttrs()->GetAttrPointer<bool>(1);
      OP_CHECK_NULL_WITH_CONTEXT(context, useNesterovAttr);
      *useNesterov = (*useNesterovAttr) ? 1 : 0;
      return ge::GRAPH_SUCCESS;
  }
  ```
- **受影响 Kernel 代码**（`op_kernel/arch35/inplace_apply_keras_momentum.h` 行 162-166）:
  ```cpp
  varGM.SetGlobalBuffer((__gm__ T*)var + blockOffset, blockLength_);
  accumGM.SetGlobalBuffer((__gm__ T*)accum + blockOffset, blockLength_);   // blockLength_ 源自 var totalElements
  gradGM.SetGlobalBuffer((__gm__ T*)grad + blockOffset, blockLength_);     // 若 grad 实际元素数 < blockLength_ → OOB
  varOutGM.SetGlobalBuffer((__gm__ T*)var_out + blockOffset, blockLength_);
  accumOutGM.SetGlobalBuffer((__gm__ T*)accum_out + blockOffset, blockLength_);
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | SEC-4.1 要求"需要对入参进行合法性校验避免数组越界"，代码未校验 accum/grad shape |
  | 上下文防御缺失 | +30% | Tiling 和 Infershape 中均无 shape 一致性校验代码 |
  | 调用链风险 | +15% | Kernel `.h:162-166` 使用 `blockLength_`（源自 var 的 `totalElements_`）绑定 accum/grad GM |
  | 数据流风险 | +15% | `totalElements` → `tiling->totalElements` → Kernel `totalElements_` → `blockLength_` → accum/grad GM 访问偏移 |

  负向证据: 无（Grep 全仓未找到任何 shape 一致性校验代码）

  自信值 = 40% + 30% + 15% + 15% = **100%** → 判定违规（子 Agent 报 85%，校对后确认无负向证据，上调）

- **修复建议**: 在 `GetShapeAttrsInfo` 中增加 accum/grad shape 一致性校验:
  ```cpp
  auto inputAccum = context->GetInputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, inputAccum);
  OP_CHECK_IF(EnsureNotScalar(inputAccum->GetStorageShape()).GetShapeSize() != *totalElements,
              OP_LOGE(context, "accum shape size != var shape size"), return ge::GRAPH_FAILED);

  auto inputGrad = context->GetInputShape(3);
  OP_CHECK_NULL_WITH_CONTEXT(context, inputGrad);
  OP_CHECK_IF(EnsureNotScalar(inputGrad->GetStorageShape()).GetShapeSize() != *totalElements,
              OP_LOGE(context, "grad shape size != var shape size"), return ge::GRAPH_FAILED);
  ```

---

### [PERF-3] Double Buffer 使用 — SCH_MODE=0 VECIN 单缓冲

- **问题描述**: SCH_MODE=0（FP32 直算路径）的 3 个 VECIN TQue（`inVarBuf`/`inAccumBuf`/`inGradBuf`）全部使用单缓冲（N=1），作为 GM→UB 的主数据通路，无法实现 MTE2 搬入与 V 计算的重叠。PERF-3 适用场景三条件（数据量 > 8K、搬运计算相当、UB 允许双缓冲）全部满足，但未配置 double buffer。SCH_MODE=1 路径正确使用了 N=2，说明开发者知晓该机制。
- **代码片段**（`op_kernel/arch35/inplace_apply_keras_momentum.h` 行 95-97 声明 + 行 176-179 初始化）:
  ```cpp
  // 行 95-97 — 声明：FP32 VECIN 使用 N=1（单缓冲）
  TQue<TPosition::VECIN, 1> inVarBuf;
  TQue<TPosition::VECIN, 1> inAccumBuf;
  TQue<TPosition::VECIN, 1> inGradBuf;

  // 行 176-179 — 初始化：N=1 单缓冲
  pipe.InitBuffer(inVarBuf, 1, fp32Size);
  pipe.InitBuffer(inAccumBuf, 1, fp32Size);
  pipe.InitBuffer(inGradBuf, 1, fp32Size);
  pipe.InitBuffer(nesterovBuf_, fp32Size);
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | PERF-3 检视方法要求 `BUFFER_NUM >= 2`，SCH_MODE=0 全部 VECIN 为 N=1。三适用条件全满足：tile≈15K元素(>8K)、3MTE2+4V+2MTE3搬运占比高、双缓冲后28B/elem仍>8K |
  | 上下文防御缺失 | +30% | 无 UB 容量不足判断、无小数据假设、无注释解释 N=1 原因。`TQue<VECIN,1>` 硬编码阻止条件化双缓冲 |
  | 领域关联 | +10% | elementwise 优化器处理任意大 tensor，命中"大数据量算子"特征 |

  负向证据: 无有效负向证据（SCH_MODE=1 使用 N=2 不能作为 SCH_MODE=0 防御，两者数据通路不同）

  自信值 = 40% + 30% + 10% = **80%** ≥ 70% → 判定违规

- **修复建议**: 为 SCH_MODE=0 的 VECIN TQue 启用 double buffer:
  ```cpp
  // 声明改为 depth=2
  TQue<TPosition::VECIN, 2> inVarBuf;
  TQue<TPosition::VECIN, 2> inAccumBuf;
  TQue<TPosition::VECIN, 2> inGradBuf;

  // Init 中按 SCH_MODE 分别初始化
  if constexpr (SCH_MODE == 0) {
      pipe.InitBuffer(inVarBuf, 2, fp32Size);    // double buffer，MTE2↔V 重叠
      pipe.InitBuffer(inAccumBuf, 2, fp32Size);
      pipe.InitBuffer(inGradBuf, 2, fp32Size);
  } else {
      pipe.InitBuffer(inVarBuf, 1, fp32Size);    // SCH_MODE=1 保持单缓冲
      pipe.InitBuffer(inAccumBuf, 1, fp32Size);
      pipe.InitBuffer(inGradBuf, 1, fp32Size);
  }
  ```
  需同步调整 `FP32_UB_BYTES_PER_ELEM` 从 16→28 并评估 UB 容量。

---

### [TIL-3] Buffer 规划合理性 — SCH_MODE=1 half VECIN N=2 双缓冲无效

- **问题描述**: `inVarHalf`/`inAccumHalf`/`inGradHalf` 三个 half VECIN Buffer 使用 N=2（double buffer），但双缓冲完全无效——第二个 slot 从未被使用，纯粹浪费 UB 空间。原因：(1) half Buffer 不使用 EnQue/DeQue（裸 AllocTensor/FreeTensor + PipeBarrier）；(2) `PipeBarrier<PIPE_ALL>` 阻断 MTE2/V 重叠；(3) ProcessTile 顺序结构阻止跨 tile 重叠；(4) half Buffer 生命周期完全在单个 CopyIn 内。浪费 6 B/elem（约占总 UB 预算 19%），限制 tileLength 上限约 23%。
- **代码片段**（`op_kernel/arch35/inplace_apply_keras_momentum.h` 行 100-102 声明 + 行 184-186 初始化 + 行 239-262 使用）:
  ```cpp
  // 行 100-102 — 声明：half VECIN 使用 N=2
  TQue<TPosition::VECIN, 2> inVarHalf;     // double buffer (N=2)
  TQue<TPosition::VECIN, 2> inAccumHalf;
  TQue<TPosition::VECIN, 2> inGradHalf;

  // 行 184-186 — 初始化：N=2 为每个 half buffer 预留 2 个 slot
  pipe.InitBuffer(inVarHalf, 2, halfSize);      // N=2: 预留 2 slot
  pipe.InitBuffer(inAccumHalf, 2, halfSize);
  pipe.InitBuffer(inGradHalf, 2, halfSize);

  // 行 239-262 — 使用：Alloc 和 Free 全在同一 CopyIn 调用内，第二 slot 从未使用
  auto vH = inVarHalf.AllocTensor<T>();              // 分配 slot 0
  auto aH = inAccumHalf.AllocTensor<T>();
  auto gH = inGradHalf.AllocTensor<T>();
  AscendC::DataCopyPad(vH, varGM[progress * ubLength_], copyParams, padParams);
  AscendC::DataCopyPad(aH, accumGM[progress * ubLength_], copyParams, padParams);
  AscendC::DataCopyPad(gH, gradGM[progress * ubLength_], copyParams, padParams);
  AscendC::PipeBarrier<PIPE_ALL>();                  // ← 阻断 MTE2/V 重叠

  auto vF = inVarBuf.AllocTensor<float>();
  auto aF = inAccumBuf.AllocTensor<float>();
  auto gF = inGradBuf.AllocTensor<float>();
  AscendC::Cast(vF, vH, AscendC::RoundMode::CAST_NONE, K);
  AscendC::Cast(aF, aH, AscendC::RoundMode::CAST_NONE, K);
  AscendC::Cast(gF, gH, AscendC::RoundMode::CAST_NONE, K);
  inVarBuf.EnQue(vF);
  inAccumBuf.EnQue(aF);
  inGradBuf.EnQue(gF);

  AscendC::PipeBarrier<PIPE_MTE2>();
  inVarHalf.FreeTensor(vH);                          // ← 释放 slot 0，第二 slot 从未触碰
  inAccumHalf.FreeTensor(aH);
  inGradHalf.FreeTensor(gH);
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | TIL-3 要求"避免资源浪费"，N=2 预留的第二 slot 从未被分配，纯属浪费 |
  | 上下文防御缺失 | +30% | 无 EnQue/DeQue（.h:258 注释自认）、PipeBarrier<PIPE_ALL> 阻断重叠（.h:245）、顺序 ProcessTile（.h:213-214）。注释声称"并行 MTE2 与 Cast"但 PipeBarrier 显式阻止该并行 |
  | 数据流风险 | +15% | half buffer 完整生命周期 Alloc→DataCopyPad→PipeBarrier→Cast→Free 全在单个 CopyIn 内，第二个 slot 永不被并发分配 |
  | 领域关联 | +10% | 代码直接涉及 Buffer 规划（InitBuffer/AllocTensor/FreeTensor） |

  负向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 防御存在 | -15% | N=2 名义遵循 TIL-3"输入 Buffer 通常需 2 个"，但意图（流水线重叠）因 PipeBarrier 和无 EnQue/DeQue 完全未实现 |

  自信值 = 40% + 30% + 15% + 10% - 15% = **80%** ≥ 70% → 判定违规

- **修复建议**:
  1. `.h:100-102`: `TQue<TPosition::VECIN, 2>` → `TQue<TPosition::VECIN, 1>`（3 处）
  2. `.h:184-186`: `pipe.InitBuffer(inVarHalf, 2, halfSize)` → `pipe.InitBuffer(inVarHalf, 1, halfSize)`（3 处）
  3. `tiling_arch35.cpp:57`: `HALF_UB_BYTES_PER_ELEM = 32` → `HALF_UB_BYTES_PER_ELEM = 26`
  4. 更新注释，移除虚假的"并行 MTE2 搬入与 Cast 计算"声明

---

### [GEN-4.2] 禁止魔鬼数字/字符串 — 魔鬼数字 63/64（UB 元素对齐）

- **问题描述**: Kernel 侧 `.h` 文件中使用裸数字 `63` 和 `64` 进行 UB 元素对齐计算，未命名为常量。`64` 代表 256B UB 对齐 / 4B(FP32) = 64 元素，含义不直观。同一算子 Host 侧已将类似对齐因子命名为 `ELEM_ALIGN_FACTOR`/`UB_ALIGN_BITS`，Kernel 侧未遵循一致规范。
- **代码片段**（`op_kernel/arch35/inplace_apply_keras_momentum.h` 行 168-173）:
  ```cpp
  // UB Buffer 初始化（按 SCH_MODE 分支）
  uint32_t alignedLength = (static_cast<uint32_t>(ubLength_) + 63) / 64 * 64;
  if (alignedLength < 64) {
      alignedLength = 64;
  }
  uint32_t fp32Size = alignedLength * sizeof(float);

  // FP32 buffer（SCH_MODE=0/1 共用）：3 VECIN + 1 VECCALC nesterov
  pipe.InitBuffer(inVarBuf, 1, fp32Size);
  pipe.InitBuffer(inAccumBuf, 1, fp32Size);
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | `63`/`64` 为裸数字，违反 GEN-4.2"禁止使用魔鬼数字" |
  | 上下文防御缺失 | +30% | Kernel 侧无命名常量定义；`64` 含义（256B/4B=64 元素）非自解释 |
  | 领域关联 | +10% | 常量命名域 |

  负向证据: 无（Host 侧命名了 `ELEM_ALIGN_FACTOR=512`/`UB_ALIGN_BITS` 但 Kernel 侧未跟随）

  自信值 = 40% + 30% + 10% = **80%** ≥ 70% → 判定违规

- **修复建议**: 在 `.h` 文件顶部定义命名常量:
  ```cpp
  static constexpr uint32_t UB_ELEM_ALIGN = 64;           // 256B / sizeof(float) = 64 元素
  static constexpr uint32_t UB_ELEM_ALIGN_MASK = UB_ELEM_ALIGN - 1;
  // ...
  uint32_t alignedLength = (static_cast<uint32_t>(ubLength_) + UB_ELEM_ALIGN_MASK) / UB_ELEM_ALIGN * UB_ELEM_ALIGN;
  if (alignedLength < UB_ELEM_ALIGN) {
      alignedLength = UB_ELEM_ALIGN;
  }
  ```

---

### [GEN-4.2] 禁止魔鬼数字/字符串 — 魔鬼数字 1（属性索引）

- **问题描述**: `tiling_arch35.cpp` 中 `GetAttrPointer<bool>(1)` 使用裸数字 `1` 作为属性索引。该索引含义（use_nesterov 属性）不自解释，若 `def.cpp` 中属性顺序变更会静默出错。同一算子的 `infershape.cpp` 已将输入/输出索引命名为 `VAR_INDEX`/`ACCUM_INDEX`，tiling 侧未遵循。
- **代码片段**（`op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp` 行 104-114）:
  ```cpp
  const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
  OP_CHECK_IF(supportedDtypes.count(*dataType) == 0, OP_LOGE(context, "Unsupported dtype"), return ge::GRAPH_FAILED);

  // use_nesterov 属性索引为 1（属性顺序：use_locking=0, use_nesterov=1）
  const bool* useNesterovAttr = context->GetAttrs()->GetAttrPointer<bool>(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, useNesterovAttr);
  *useNesterov = (*useNesterovAttr) ? 1 : 0;

  // use_locking 属性读取后忽略（NPU 单流执行，spec.yaml attributes.use_locking.semantics）
  return ge::GRAPH_SUCCESS;
  }
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | `1` 为裸数字索引，违反 GEN-4.2 |
  | 上下文防御缺失 | +30% | 无命名常量；注释仅说明含义，非防御代码 |
  | 领域关联 | +10% | 常量命名域 |

  负向证据: 无（注释不构成防御代码；def.cpp 定义属性顺序但非"校验"同一变量）

  自信值 = 40% + 30% + 10% = **80%** ≥ 70% → 判定违规

- **修复建议**: 定义命名常量（与 `infershape.cpp` 的 `VAR_INDEX`/`ACCUM_INDEX` 风格一致）:
  ```cpp
  static constexpr size_t USE_LOCKING_ATTR_INDEX = 0;
  static constexpr size_t USE_NESTEROV_ATTR_INDEX = 1;
  // ...
  const bool* useNesterovAttr = context->GetAttrs()->GetAttrPointer<bool>(USE_NESTEROV_ATTR_INDEX);
  ```

---

## 需关注（MED 置信度）

### [TOPK-1] 必须校验函数返回值 — GetAttrs() 返回指针未判空

- **问题描述**: `tiling_arch35.cpp:108` 中 `context->GetAttrs()` 返回 `const gert::RuntimeAttrs*`（指针），未判空即通过 `->GetAttrPointer<bool>(1)` 解引用。若 GetAttrs() 返回 nullptr，将触发空指针解引用（UB/crash）。代码仅校验了 GetAttrPointer 的返回值（useNesterovAttr, line 109），但 GetAttrs() 本身的返回值未被校验。
- **代码片段**（`op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp` 行 104-114）:
  ```cpp
  const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
  OP_CHECK_IF(supportedDtypes.count(*dataType) == 0, OP_LOGE(context, "Unsupported dtype"), return ge::GRAPH_FAILED);

  // use_nesterov 属性索引为 1（属性顺序：use_locking=0, use_nesterov=1）
  const bool* useNesterovAttr = context->GetAttrs()->GetAttrPointer<bool>(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, useNesterovAttr);
  *useNesterov = (*useNesterovAttr) ? 1 : 0;

  // use_locking 属性读取后忽略（NPU 单流执行，spec.yaml attributes.use_locking.semantics）
  return ge::GRAPH_SUCCESS;
  }
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | TOPK-1 "必须校验函数返回值"，GetAttrs() 返回指针未校验 |
  | 上下文防御缺失 | +30% | GetAttrs() 与 ->GetAttrPointer 之间无任何判空 |

  负向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 上游校验 | -15% | CANN 框架契约：def.cpp:74-75 注册了 use_locking/use_nesterov 两个属性，框架对已注册属性的算子保证 GetAttrs() 返回非空 |

  自信值 = 40% + 30% - 15% = **55%** → 子 Agent 报 70%（MED），校对后确认框架契约提供部分防御，维持 MED 关注级别

- **修复建议**: 拆分为两步并分别判空:
  ```cpp
  auto attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const bool* useNesterovAttr = attrs->GetAttrPointer<bool>(USE_NESTEROV_ATTR_INDEX);
  OP_CHECK_NULL_WITH_CONTEXT(context, useNesterovAttr);
  ```

---

## 疑似（LOW 置信度）

### [PERF-5] 单次搬运量优化 — SCH_MODE=1 单次搬运量 < 16KB

- **问题描述**: SCH_MODE=1（FP16/BF16）路径下，CalcUbTiling 计算的 tileLength=7040 元素，单次 DataCopyPad 搬运量 = 7040 × 2B = 14080B ≈ 13.75KB，低于 PERF-5 条例建议的 16KB 最小搬运量。SCH_MODE=0（FP32）路径无此问题（~55.5KB）。UB fallback(192KB) 场景更差：~10.75KB。
- **代码片段**（`op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp` 行 125-143）:
  ```cpp
  static void CalcUbTiling(InplaceApplyKerasMomentumTilingData* tiling, uint64_t ubSize, uint32_t minDtypeBits,
                           ge::DataType dataType)
  {
      uint32_t bufferDivisor = (dataType == ge::DT_FLOAT) ? FP32_UB_BYTES_PER_ELEM : HALF_UB_BYTES_PER_ELEM;
      uint32_t maxElemNum = static_cast<uint32_t>(ubSize / bufferDivisor);
      maxElemNum = maxElemNum * UB_USAGE_PERCENT / PERCENTAGE_BASE;
      if (minDtypeBits == 0) {
          return;
      }
      uint32_t alignFactor = UB_ALIGN_BITS / minDtypeBits;
      if (alignFactor == 0) {
          alignFactor = 1;
      }
      tiling->tileLength = (maxElemNum / alignFactor) * alignFactor;
      if (tiling->tileLength == 0) {
          tiling->tileLength = alignFactor;
      }
      tiling->ubFormer = tiling->tileLength;
  }
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | FP16/BF16 单次搬运 14080B < 16384B(16KB)，违反 PERF-5 建议 |

  负向证据: 无 16KB 最小搬运量保护代码。缓解因素（非标准负向）：SCH_MODE=1 使用 half VECIN double buffer，MTE2/V 流水线重叠部分补偿 DMA 效率。

  自信值 = **40%** < 70% → LOW 疑似

- **修复建议**: 在 CalcUbTiling 中增加 16KB 最小搬运量保护:
  ```cpp
  uint32_t minTransferElems = 16 * 1024 / dtypeSize;  // 16KB / sizeof(T)
  if (tiling->tileLength < minTransferElems) {
      tiling->tileLength = (minTransferElems / alignFactor) * alignFactor;
      if (tiling->tileLength < alignFactor) {
          tiling->tileLength = alignFactor;
      }
  }
  ```
  需同步检查 UB 容量是否足够容纳增大后的 tileLength × bufferDivisor。

---

### [GEN-4.2] 禁止魔鬼数字/字符串 — 魔鬼数字 1.0f（恒等乘法器）

- **问题描述**: Nesterov 分支中 `Muls(savedGrad, grad_fp32, 1.0f, uK)` 使用裸 `1.0f` 作为恒等乘法器实现 LocalTensor 拷贝。`1.0f` 作为数学常量含义较直观，但仍是计算路径中的裸字面量。
- **代码片段**（`op_kernel/arch35/inplace_apply_keras_momentum.h` 行 293-302）:
  ```cpp
  } else {
      // Nesterov 模式: var_new = var + momentum * accum_new - lr * grad
      // 注：grad_fp32 已被覆写为 lr*grad，需先保存到 nesterovBuf_
      auto savedGrad = nesterovBuf_.Get<float>();
      AscendC::Muls(savedGrad, grad_fp32, 1.0f, uK);              // 保存 lr*grad
      AscendC::Muls(grad_fp32, accum_fp32, momentumValue_, uK);   // grad = momentum * accum_new
      AscendC::Sub(grad_fp32, grad_fp32, savedGrad, uK);          // nesterov_delta = mom*accum_new - lr*grad
      AscendC::Add(var_fp32, var_fp32, grad_fp32, uK);            // var_new = var + nesterov_delta
  }

  // V→MTE3 手动同步：VECIN EnQue/DeQue 不覆盖 V→MTE3，需 PipeBarrier<PIPE_ALL>
  AscendC::PipeBarrier<PIPE_ALL>();
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +30% | `1.0f` 为裸字面量（从 40% 降低，因数学恒等含义较直观） |
  | 上下文防御缺失 | +20% | 无命名常量（从 30% 降低，因注释"保存 lr*grad"解释了意图） |
  | 领域关联 | +10% | 常量命名域 |

  自信值 = 30% + 20% + 10% = **60%** < 70% → LOW 疑似

- **修复建议**（可选）: 定义 `static constexpr float IDENTITY_SCALAR = 1.0f;` 或使用 `DataCopy` 等拷贝 API 替代 `Muls` 恒等乘法。

---

### [GEN-9.1] 禁止用 memcpy_s/memset_s 初始化非 POD 对象 — memset_s 对含 NSDMI 的非 POD struct 清零

- **问题描述**: `InplaceApplyKerasMomentumTilingData` 所有 12 个成员均有 NSDMI（`= 0`），按 C++11 标准 [class.ctor]/5，NSDMI 使隐式默认构造函数变为 non-trivial，因此 `std::is_pod<>::value == false`。`memset_s` 对此非 POD 对象执行清零初始化，字面违反 GEN-9.1。但该 struct 满足 `std::is_trivially_copyable`（所有成员为标量类型，无虚函数），且 `memset_s(..., 0, ...)` 与 NSDMI 语义等价，实际风险为零。
- **代码片段**（`op_host/arch35/inplace_apply_keras_momentum_tiling_arch35.cpp` 行 206-210）:
  ```cpp
  InplaceApplyKerasMomentumTilingData* tiling = context->GetTilingData<InplaceApplyKerasMomentumTilingData>();
  OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
  OP_CHECK_IF(memset_s(tiling, sizeof(InplaceApplyKerasMomentumTilingData), 0,
                       sizeof(InplaceApplyKerasMomentumTilingData)) != EOK,
              OP_LOGE(context, "memset tiling error"), return ge::GRAPH_FAILED);
  ```
- **受影响结构体**（`op_kernel/arch35/inplace_apply_keras_momentum_tiling_data.h` 行 28-41）:
  ```cpp
  struct InplaceApplyKerasMomentumTilingData {
      uint32_t totalElements = 0;       // NSDMI → non-trivial default ctor → non-POD
      uint32_t tileLength = 0;
      uint32_t blockDim = 0;
      uint32_t blockFormer = 0;
      uint32_t blockNum = 0;
      uint32_t ubFormer = 0;
      uint32_t ubLoopOfFormerBlock = 0;
      uint32_t ubTailOfFormerBlock = 0;
      uint32_t ubLoopOfTailBlock = 0;
      uint32_t ubTailOfTailBlock = 0;
      uint8_t  dtypeSize = 0;
      uint8_t  useNesterov = 0;
  };
  ```
- **假设检验证据**:

  正向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 规范违反 | +40% | NSDMI 使 struct 非 POD，memset_s 字面违反 GEN-9.1 |

  负向证据:
  | 证据类型 | 分值 | 证据描述 |
  |---------|------|---------|
  | 风险排除 | -50% | struct 满足 trivially_copyable，memset(0) 与 NSDMI 语义等价，实际风险为零 |

  自信值 = 40% - 50% = **-10%**（子 Agent 报 ~40% LOW，校对后确认风险排除充分，但字面违规存在，维持 LOW 标记）

- **修复建议**（二选一，消除字面违规）:
  1. 移除 `tiling_data.h` 中所有成员的 NSDMI（`= 0`），使 struct 恢复严格 POD
  2. 将 `tiling_arch35.cpp:208-210` 的 `memset_s` 替换为 `*tiling = InplaceApplyKerasMomentumTilingData{};`（值初始化）

---

## 通过条例

以下 99 条条例在全部 8 个文件中检视通过（PASS）:

**安全类 (cpp-secure + ascendc-topk)**:
- SEC-1.1 保证静态类型安全
- SEC-1.2 保证内存安全
- SEC-1.3 禁止使用未定义行为
- SEC-2.1 有符号整数运算不溢出
- SEC-2.2 无符号整数运算不回绕
- SEC-2.3 除法/余数运算除零保护
- SEC-3.1 禁止未初始化变量
- SEC-3.2 资源释放后指针置新值
- SEC-3.3 数组索引校验
- SEC-3.4 禁止sizeof指针
- SEC-3.5 指针使用前判空
- SEC-3.6 字符串存储足够空间
- SEC-4.2 内存操作长度校验
- SEC-5.1 资源申请后判断成功
- SEC-5.2 资源泄露防护
- SEC-5.3 new/delete配对使用
- SEC-5.4 new操作符错误处理
- SEC-8.1 使用安全函数替代危险函数
- SEC-8.2 正确设置destMax参数
- SEC-8.3 检查安全函数返回值
- SEC-9.1 禁止逐位操作非trivially copyable对象（注: GEN-9.1 为 LOW 疑似，SEC-9.1 PASS）
- SEC-10.1 禁止空指针创建string
- SEC-10.2 不保存c_str/data指针
- SEC-10.3 敏感信息使用后清零
- SEC-10.4 结构体字段末尾添加
- SEC-10.5 接口变更考虑兼容性
- SEC-11.1 LOG API禁止空指针
- SEC-11.2 LOG API参数与格式化占位符一致
- SEC-11.3 LOG API禁止已释放内存指针
- SEC-11.4 LOG消息英语行文语法
- TOPK-2 GetInputDesc获取Dtype/context获取Shape
- TOPK-3 局部变量指针生命周期(野指针)
- TOPK-4 属性从context获取禁止CompileInfo传递
- TOPK-5 属性获取类型需与ir原型一致
- TOPK-6 nan/inf/+0/-0特殊值处理
- TOPK-7 融合规则/InferShape/Tiling外部输入校验
- TOPK-8 GM内存偏移用int64
- TOPK-9 atomic累加清零
- TOPK-10 可整数计算时不转浮点
- TOPK-11 通信算子融合需核间同步
- TOPK-12 宏定义临时变量命名冲突
- TOPK-13 dlopen管理so禁用thread_local

**API 类 (ascendc-api)**:
- API-1 禁止GlobalTensor::SetValue/GetValue
- API-2 禁止std::计算函数
- API-3 DataCopy/DataCopyPad对齐要求
- API-4 Compare API 256字节对齐
- API-6 AllocTensor/FreeTensor配对使用
- API-7 禁止动态内存分配
- API-8 repeatTimes限制(≤255)
- API-9 Cast RoundMode正确性
- API-10 DataCopyParams vs DataCopyExtParams单位差异
- API-12 CrossCoreSetFlag/WaitFlag必须对称

**性能/精度/Tiling 类 (ascendc-perf)**:
- PERF-1 循环内禁止逐元素操作
- PERF-2 禁止写死硬件参数
- PERF-4 PipeBarrier使用
- PERF-6 避免GM重复读取
- PERF-7 尾块处理正确性
- PREC-1 流水线同步正确性
- PREC-2 除零保护
- PREC-3 FP16中间精度保护
- TIL-1 多核负载均衡
- TIL-2 片上缓存容量不溢出

**通用规范类 (cpp-general)**:
- GEN-1.1 外部数据合法性检查
- GEN-1.3 清理无效冗余代码
- GEN-2.2 禁止头文件循环依赖
- GEN-2.3 避免包含用不到的头文件
- GEN-2.4 禁止extern声明引用外部接口
- GEN-2.5 禁止extern"C"中包含头文件
- GEN-2.6 避免头文件using导入命名空间
- GEN-3.1 避免滥用typedef/#define
- GEN-3.2 using而非typedef
- GEN-4.3 每个常量单一职责
- GEN-5.2 避免全局变量
- GEN-5.3 禁止变量自增自减表达式中引用
- GEN-6.1 表达式比较左变右不变
- GEN-6.2 使用括号明确优先级
- GEN-7.1 C++类型转换非C风格
- GEN-8.1 switch要有default分支
- GEN-10.2 unique_ptr而非shared_ptr
- GEN-10.3 make_shared而非new
- GEN-10.4 智能指针管理对象
- GEN-10.5 禁止auto_ptr
- GEN-10.6 指针/引用形参用const
- GEN-11.1 字符串'\0'结束符
- GEN-12.1 断言不用于运行期错误处理
- GEN-13.1 delete/delete[]配对
- GEN-13.2 禁止std::move const对象
- GEN-13.3 virtual/override/final
- GEN-14.1 RAII追踪动态分配
- GEN-14.2 非局部lambda避免引用捕获
- GEN-14.3 虚函数禁用缺省参数
- GEN-14.4 使用强类型参数避免void*
- GEN-15.1 函数传参顺序一致
- GEN-15.2 入参const T&出参T&
- GEN-15.3 不涉及所有权用T*
- GEN-15.4 传递所有权shared_ptr+move
- GEN-15.5 单参数构造函数用explicit
- GEN-15.6 拷贝构造赋值成对出现
- GEN-15.7 禁止保存delete指针参数

---

## 附录：检视产物清单

| 产物 | 路径 |
|------|------|
| 代码概要 | `tmp/checks/code_summary.md` |
| API 预研报告 | `tmp/checks/api_prestudy.md` |
| 本检视报告 | `tmp/checks/inplace_apply_keras_momentum_review_summary.md` |
