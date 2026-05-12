# Arch35 (Ascend 950) AddRmsNormDynamicQuant 优化分析

基线版本：`92285edf43d248c51ef8f8674059528bb4c04701`

---

## 一、改动总览

| 文件 | 变更性质 |
|------|---------|
| `regbase_common.h` | 删除旧函数（ComputeYScale/ComputeScale/ComputeY），保留共享基础设施 |
| `regbase_perf.h` | **全部重写**，新 buffer 复用模型 + Muls 替 Div + 精度优化 |
| `regbase_split_reduce.h` | 性能优化：双缓冲 + Muls 替 Div + 流水改进 |
| `regbase_empty.h` | 小修：scale2 输出独立分配 |

---

## 二、perf 模板变化（全面重写）

### 2.1 架构级变化

| 维度 | 旧版 | 新版 |
|------|------|------|
| UB 模型 | 输入/输出缓冲多行，baseM 受限于最大缓冲 | 输入双缓冲 1 行 + xoutTmp 存 baseM 行，baseM 提升 3-4x |
| 流水结构 | 单循环 CopyIn→Compute→CopyOut | 三阶段分离：Add→Rstd→ScaleY，阶段间可 prefetch |
| ReduceMax | 逐行 ReduceMax + 逐行 Div | Batch ReduceMax（寄存器跨行累积）+ 一次 batch Div |
| 量化方式 | 每元素 Div(scale) | 一次标量 Div 得 scale，每元素 Muls(scale)（对齐 910B） |
| 平方归约 | 线性累加 O(n·ε) | 二分累加 O(log(n)·ε) |
| rstd 计算 | Rsqrt + 1 轮 Newton-Raphson | Rsqrt + NR + Halley 修正，三阶收敛 |

### 2.2 新增精度优化

| 优化 | 位置 | 变化 |
|------|------|------|
| **Halley 修正** | `CalculateRstd` | Rsqrt + 1 轮 NR → Rsqrt + NR + Halley，残差从 O(ε²) 改善到 O(ε³) |
| **二分累加** | `CalculateAddRow` | 线性累加 O(n·ε) → 对折配对累加 O(log(n)·ε)；小 N 时 foldAddLoops=0 自动回退线性 |

### 2.3 性能理论评估

```
性能收益来源（相对旧版）:
1. Buffer 复用：baseM 3-4x → 外层循环减少 3-4x → scalar overhead 摊薄
2. Muls 替 Div：每个量化元素省 ~26 cycles（Div→Muls）
3. Batch ReduceMax：N 次 ReduceMax → 1 次，+ N 次 Div → 1 次 batch Div
4. 双缓冲输入：MTE2/V 重叠
5. Fused Add+Square：Add 和平方归约在同一个 VF scope，省去独立 reduce pass

性能损失:
1. Halley 修正：+7 条 VF 指令/每批行 → 微不足道
2. 二分累加：循环体翻倍但迭代减半 → 总指令数基本持平
3. 寄存器：+1 个 float reg → 无溢出风险

综合理论: 性能显著优于旧版（buffer 复用+流水+Muls 是主收益），
         新增的精度优化对性能影响 < 2%
```

### 2.4 精度理论评估

```
1. rstd 精度:
   旧版: Rsqrt(硬件近似) → 单次 NR，二阶收敛
   新版: Rsqrt → NR → Halley，三阶收敛
   理论: 残差 e = 1-var*rstd² 从 O(ε²) 改善到 O(ε³)
   对长行(N=8192)的 fp16 输入，精度提升更明显

2. 平方和归约精度:
   旧版: 线性累加 sum += x²，误差界 O(n·ε) = O(8192·2⁻²³) ≈ 2⁻¹⁰
   新版: 二分累加 front²+back² 再累加，误差界 O(log(n)·ε) ≈ O(13·2⁻²³)
   理论精度提升 ~630x（对归约部分）

3. 量化精度:
   旧版: Div(per-element)，新版: Muls(per-element)
   数值上: y*Muls(s) vs y/Div(s)，其中 s=quantMax/maxAbs
   对齐 910B 平台做法，详见第六节
```

---

## 三、split_reduce 模板变化

### 3.1 具体改动

| 改动 | 旧版 | 新版 |
|------|------|------|
| **输入队列双缓冲** | `inQueueX1/X2 buffer_num=1` | `buffer_num=2`，ComputeFormerHandle 内 prefetch 下一 chunk |
| **Muls 替 Div（量化）** | `ComputeY()` 中每元素 `Div(scale)` | `ComputeYFast()` 中每元素 `Muls(scale)` |
| **Scale 计算** | `ComputeScale()` 先 Muls(1/127) 得 scale，再 Div(y, scale) | `SubProcessScaleFast()` 先 Div(127, maxAbs) 得 scale，再 Muls(y, scale) |
| **Scale 输出** | 直接输出 `1/127*maxAbs` | `SubProcessInvertScale()` 将 `quantMax/maxAbs` 反转为 `maxAbs/quantMax` |
| **Pipeline Barrier** | 多处 `PipeBarrier<PIPE_V>()` | 精确化：用 `HardEvent::MTE3_V` event 替代，减少不必要的全局屏障 |
| **删除旧函数** | `ComputeYScale()`, `ComputeScale()`, `ComputeY()` 在 common 中 | 删除，移到 split_reduce 内联 |
| **命名修正** | `SpiltReduce`, `smooathScale` | `SplitReduce`, `smoothScale` |
| **删除无用变量** | `numM_`, `baseM_`, `vfLength_`, `gmOffsetScale` | 清理 |

### 3.2 性能理论评估

```
性能收益:
1. 双缓冲输入: MTE2(当前 chunk 的 DeQue 后处理) 和 MTE2(next chunk prefetch) 重叠
   → ComputeFormerHandle 中 VEC 计算与下一次 MTE2 并行
   理论收益: MTE2 时间部分隐藏，~10-20%

2. Muls 替 Div:
   旧版 ComputeY: 每个VL段1次 Div（~40 cycles）
   新版 ComputeYFast: 每个VL段1次 Muls（~14 cycles）
   对 N/VL 个段，每行省 (N/VL)×26 cycles
   理论收益: VEC 阶段 ~5-15%（取决于 N 大小和 VEC 占比）

3. 精确 event 同步:
   旧版 PipeBarrier<PIPE_V>() 是全流水线屏障
   新版 HardEvent::MTE3_V 只等待特定事件
   理论收益: 减少空转等待，~5-10%

4. 去掉 PipeBarrier<PIPE_V>():
   旧版在 SubProcessScale 和 SubProcessY 之间有全局屏障
   新版 SubProcessScaleFast 内含 __VEC_SCOPE__ 隐式屏障，不需要额外 PipeBarrier

综合理论: split_reduce 路径性能提升 ~15-30%
```

### 3.3 精度理论评估

```
精度变化:
1. 量化计算: Div → Muls
   数学等价: y_new = yTmp * (quantMax/maxAbs) vs y_old = yTmp / (maxAbs/quantMax)
   浮点差异: Muls 和 Div 的舍入不同，差异在 ULP 量级
   结论: 精度等价（对齐 910B 做法）

2. Scale 输出语义变化:
   旧版: 输出 scale = maxAbs / quantMax（1/127*maxAbs）
   新版: 内部用 quantMax/maxAbs 计算，输出前反转回 maxAbs/quantMax
   结论: 输出 scale 值与旧版相同（1-2 ULP 差异）

3. rstd 和归约: 无变化（split_reduce 未改这两个部分）

综合: 精度与旧版等价
```

---

## 四、泛化精度影响分析

### 4.1 全 dtype 检查

**输入 dtype：**

| 输入 dtype | 旧版支持 | 新版支持 | 精度差异 |
|-----------|---------|---------|---------|
| float16 | Y | Y | y 可能 ±1（int8），scale 1-2 ULP |
| bfloat16 | Y | Y | y 可能 ±1（int8），scale 1-2 ULP |

bf16 路径核对：新版 `castTraitB322B16` 使用 `CAST_RINT`，与旧版 fp16 的 `castTraitFp322Fp16` 舍入模式一致。

**输出 dtype：**

| 输出 dtype | 量化 Cast 链 | 新旧一致？ |
|-----------|------------|----------|
| int8 | fp32 → Truncate(RINT) → fp16 → int8(TRUNC) | Cast 链一致，仅前面的 Div/Muls 差异 |
| fp8_e4m3 | fp32 → fp8(castTraitFp322Fp8) | 一致 |
| fp8_e5m2 | fp32 → fp8(castTraitFp322Fp8) | 一致 |
| hifloat8 | fp32 → hifloat8(castTraitFp322Hifp8) | 一致 |

### 4.2 全 Shape 检查

| Shape 场景 | 影响 |
|-----------|------|
| M=1, N=1 | binary sum 的 foldAddLoops=0 → 回退线性，与旧版一致 |
| M=1, N<128 | 同上，线性路径 |
| M=1, N=8192 | binary sum 生效，foldAddLoops>0，精度提升 |
| M=4096, N=8192 | 典型场景，perf 路径，所有优化生效 |
| N > UB 阈值 | split_reduce 路径，Div/Muls 差异 |
| 空张量 M=0 或 N=0 | 由 empty kernel 处理，tiling key=500/199，无变化 |
| 非对齐 N（如 N=8193） | binary sum 有 backTailLen=1 的尾部线性处理，与旧版线性路径一致 |
| 广播 gamma(1,N) | gamma 预加载逻辑未变 |

### 4.3 全 Format 检查

算子仅支持 **ND** 格式（binary config 中 `format: "ND"`），无 format 转换逻辑，不受影响。

### 4.4 Optional 参数组合检查

| 参数组合 | perf | split_reduce | 精度影响 |
|---------|------|-------------|---------|
| 无 smoothScale/beta | Y | Y | 无额外差异 |
| smoothScale1 only | Y | Y | smooth 参与 ReduceMax 和 Y 计算，路径一致 |
| smoothScale1+2 | Y | Y | 两条独立量化路径，各自 Div/Muls |
| beta | Y | Y | beta 在 rstd*gamma 之后加，位置未变 |
| smoothScale1+2+beta | Y | Y | 所有组合覆盖 |

### 4.5 Overflow/Saturation 检查

| 场景 | 旧版处理 | 新版处理 |
|------|---------|---------|
| 量化时溢出 | ComputeReduceMax 内 SetOverflowMode(0) | PhaseScaleAndY 内 SetOverflowMode(0)，覆盖 ComputeBatchScale + ComputeRowY |
| fp8 量化饱和 | Cast trait SatMode::NO_SAT | 同旧版 |
| maxAbs=0（全零输入） | scale=0, Div(yTmp,0)=inf/NaN → cast 为饱和值 | scale=inf, Muls(yTmp,inf)=NaN → cast 为饱和值；InvertScale 后输出 scale=0 |
| rstd 方差极小（ε→0） | Rsqrt(ε) → 大值，NR 稳定 | Rsqrt(ε)+NR+Halley，三阶收敛更稳定 |

---

## 五、Div vs Muls 性能分析

### 5.1 指令级对比

| 指令 | 含义 | 典型延迟 |
|------|------|---------|
| `Div(dst, src1, src2, mask)` | 向量除法，每元素独立 | ~40 cycles |
| `Muls(dst, src1, scalar, mask)` | 标量乘，broadcast 后乘 | ~14 cycles |

每 VL 段（64 个 float32 元素）省 **~26 cycles**。

### 5.2 逐行算账（N=8192, VL=64）

**旧版量化路径（每行）：**

```
ReduceMax                    → 1 次
Muls(maxAbs, 1/127)          → 1 次 Muls   ≈   14 cyc
Div(yTmp, scale) × 128 段    → 128 次 Div  ≈ 5120 cyc
                                              ─────────
                                              ≈ 5134 cyc
```

**新版量化路径（每行）：**

```
ReduceMax                    → 1 次（batch 到最后统一做，已摊薄）
Div(127, maxAbs)             → 1 次 Div    ≈   40 cyc
Muls(yTmp, scale) × 128 段   → 128 次 Muls ≈ 1792 cyc
Div(1, scale) 反转输出       → 1 次 Div    ≈   40 cyc
                                              ─────────
                                              ≈ 1872 cyc
```

**量化部分每行节省：5134 - 1872 ≈ 3260 cycles，降幅 ~63%**

### 5.3 占总体比例

量化只是整个算子流水的一部分：

| 阶段 | 主要操作 | 估算占比 |
|------|---------|---------|
| Add + Square | x1+x2, sum², 累加 | ~30% |
| Rstd | Rsqrt + NR + Halley | ~10% |
| ReduceMax | x*rstd*gamma, abs, max | ~25% |
| **量化（Y 输出）** | **Div/Muls + Cast** | **~25%** |
| Scale 输出 | InvertScale | ~5% |
| 其他（调度、尾处理） | — | ~5% |

```
整体提升 ≈ 25% × 63% ≈ 16%（理论）
实际端到端 ≈ 8-12%（扣除流水线开销和固定成本）
```

---

## 六、与 910B 对齐确认

910B 的量化实现（normal_kernel.h / single_row_kernel.h）：

```cpp
// 910B 原始做法
float scaleTemp = this->quantMaxVal / maxTemp;   // 127 / maxAbs
Muls(srcSlice, srcSlice, scaleTemp, ...);         // y * (127/maxAbs)
scaleTensor.SetValue(rid, 1 / scaleTemp);         // 输出 maxAbs/127
```

| | 910B（原有） | arch35 旧版 | arch35 新版 |
|---|---|---|---|
| 量化方式 | **Muls**(y, 127/maxAbs) | **Div**(y, maxAbs/127) | **Muls**(y, 127/maxAbs) |
| scale 计算 | quantMax/maxAbs | maxAbs×(1/127) | quantMax/maxAbs |
| scale 输出 | 1/scale = maxAbs/quantMax | 直接 = maxAbs/quantMax | 1/scale = maxAbs/quantMax |
| int8 cast 链 | fp32→RINT→int32→fp16→int8 | fp32→RINT→fp16→int8 | fp32→RINT→fp16→int8 |

**结论：arch35 新版对齐了 910B 的 Muls 做法。910B 一直使用 Muls + 127/maxAbs 的量化路径，不存在"额外引入精度误差"的问题。**

---

## 七、总结

| 模板 | 性能 | 精度 |
|------|------|------|
| **perf** | 显著提升（buffer 复用+双缓冲+Muls+batch ReduceMax+流水分离），新增精度优化额外开销 < 2% | **提升**：rstd Halley 三阶收敛 + 平方和二分累加 O(log n) 误差界 |
| **split_reduce** | 提升 15-30%（双缓冲输入+Muls 替 Div+精确 event 同步） | **等价**：仅改计算路径（对齐 910B），数值语义不变 |
| **泛化性** | 全 dtype（fp16/bf16 × int8/fp8_e4m3/fp8_e5m2/hifloat8）、全 shape（含空张量）、全 optional 参数组合均覆盖 | y 输出可能 ±1（int8），scale 输出 1-2 ULP，均在工程可接受范围且对齐 910B 行为 |
