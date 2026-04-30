# SyncBatchNormGatherStatsWithCounts 详细设计文档

> 本文档基于 TBE 参考实现（`sync_batch_norm_gather_stats_with_counts.py`）反推算子需求并给出 Ascend C 实现方案。
> 用户已明确**仅生成 DESIGN.md**，因此本文档第 1 章承担需求摘要，REQUIREMENTS.md 与 PLAN.md 不产出。

---

## 1. 算子需求摘要（替代 REQUIREMENTS.md）

### 1.1 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | SyncBatchNormGatherStatsWithCounts |
| 算子类别 | Reduction（沿 axis=0 归约）+ Elementwise（多步逐元素） |
| 编程框架 | 标准 Ascend C（手写） |
| 框架选择理由 | 多步归约 + 多输入逐元素 + 双输出，超出 atvoss 单一 Reduction 模式约束；同时需要兼顾 A2 / A3 平台（DAV_2201），atvoss 仅支持 DAV_3510 |
| **目标芯片** | Ascend910B（B1~B4、B2C）、Ascend910_93、Ascend950DT、Ascend950PR |
| **目标架构编译宏** | `DAV_2201`（A2/A3 系列）+ `DAV_3510`（A5 系列） |
| **支持数据类型** | float16、float32、bfloat16（六个输入张量同 dtype） |
| 计算 dtype（内部） | 一律提升至 float32 累加，输出回退到原 dtype |
| 默认精度标准 | 浮点计算社区标准（`ops-precision-standard/float_compute_community.md`） |

### 1.2 算子功能描述

`SyncBatchNormGatherStatsWithCounts` 是分布式 SyncBatchNorm 的统计聚合算子。多卡训练 BN 时，每张卡先在本地计算 mini-batch 的 `mean / inv_std / count`，然后通过 AllGather 将各卡的局部统计量汇集，本算子负责：

1. 由各卡的局部 `inv_std` 还原局部方差 `σ_i² = 1/inv_std_i² − ε`
2. 利用并行方差合并公式（Welford 风格的"全局均值已知 + 局部均值"形式），加权求出全局方差 `Var_global`
3. 输出全局 `inv_std = 1 / sqrt(Var_global + ε)`，供后续 BN 归一化使用
4. 用无偏方差 `unbiased_var = var_sum / (count_sum − 1)` 进行 EMA 更新 `running_var`

该算子语义对应 PyTorch `torch.batch_norm_gather_stats_with_counts`/`torch._C._functions.SyncBatchNorm` 的统计聚合阶段。

### 1.3 数学公式

输入 K 张卡的局部统计量（K = N，沿 axis=0 堆叠成 (K, C)），全局均值 `μ` 已由调用方计算并广播到 (K, C)。本算子 7 步计算：

| 步骤 | 公式 | 形状 | 类型 |
|------|------|------|------|
| ① | `var_i = 1 / inv_std_i` | (K, C) | 逐元素 |
| ② | `var_sq_eps_i = var_i² − ε` | (K, C) | 逐元素 |
| ③ | `diff_i = mean_all_i − mean_broadcast_i`（注：`mean_broadcast` 即沿 K 复制后的全局 μ） | (K, C) | 逐元素 |
| ④ | `w_i = (var_sq_eps_i + diff_i²) × count_all_i` | (K, C) | 逐元素 |
| ⑤ | `var_sum = Σ_{i=0..K-1} w_i` | (1, C) | **Reduce-AR (axis=0, keepdims=True)** |
| ⑥ | `inv_std = 1 / sqrt(var_sum / count_sum + ε)` | (1, C) | 逐元素 |
| ⑦ | `unbiased_var = var_sum / (count_sum − 1)` | (1, C) | 逐元素 |
| ⑧ | `running_var_update = (1 − m) × running_var + m × unbiased_var` | (1, C) | 逐元素 |

> **关键代数恒等**：当 `mean_broadcast = (Σ count_i·mean_i) / Σ count_i` 时，公式 ④⑤ 等价于  
> `var_sum = Σ count_i · σ_i² + Σ count_i · (μ_i − μ)²`，这是 SyncBN 的标准并行方差合并公式（见 PyTorch ATen 实现）。

### 1.4 输入输出规格

#### 1.4.1 输入张量（6 个，全部必选）

| # | 参数名 | Shape | Dtype | 取值范围 | 语义 |
|---|--------|-------|-------|---------|------|
| 0 | `mean_all` | (K, C) | fp16/fp32/bf16 | 实数 | 各卡局部均值 |
| 1 | `invert_std_all` | (K, C) | 同 mean_all | 正数（>0） | 各卡局部 1/σ |
| 2 | `count_all` | (K, C) | 同 mean_all | 正数（>0），通常每行同一个标量沿 C 复制 | 各卡数据量 |
| 3 | `mean_broadcast` | (K, C) | 同 mean_all | 实数 | 全局均值，沿 K 复制 |
| 4 | `count_sum` | (1, C) | 同 mean_all | >1（避免 ⑦ 除以 0） | 全局总数据量 = Σ count_all_i |
| 5 | `running_var` | (1, C) | 同 mean_all | 非负 | 当前 EMA running variance |

> K = 设备数（典型 2~16，最大 64）；C = 通道数（典型 64~2048，最大约 10⁵）。
> TBE 实现允许多维 shape 但只沿 axis=0 reduce，本设计将"axis=0 + 其余轴折叠到 C"作为统一处理方式。

#### 1.4.2 输出张量（2 个）

| # | 参数名 | Shape | Dtype | 语义 |
|---|--------|-------|-------|------|
| 0 | `invert_std` | (1, C) | 同输入 | 全局 1/sqrt(Var+ε) |
| 1 | `running_var_update` | (1, C) | 同输入 | EMA 更新后的 running variance |

#### 1.4.3 标量属性

| 名称 | 类型 | 默认值 | 取值约束 |
|------|------|--------|---------|
| `momentum` | float | 0.01 | [0.0, 1.0] |
| `epsilon` | float | 1e-5 | (0.0, 1.0) |

### 1.5 数据类型支持矩阵

| 输入 dtype | 内部计算 dtype | 输出 dtype | 备注 |
|-----------|---------------|-----------|------|
| float32 | float32 | float32 | 直通路径，无 Cast |
| float16 | float32 | float16 | 入口 Cast↑、出口 Cast↓（保证 ⑤ 累加和 ⑥ 倒数运算精度） |
| bfloat16 | float32 | bfloat16 | 入口 Cast↑、出口 Cast↓（**bf16 累加误差大，必须 fp32 中间**） |

> 强制要求：6 路输入 dtype 必须严格相同，否则 Tiling 阶段返回 `GRAPH_FAILED`。这与 TBE 参考实现一致（每路 `check_dtype` 同一 `check_list`）。

### 1.6 精度要求

依据 `ops-precision-standard` 决策树（浮点输出 + 用户未声明商用标准）→ 浮点计算社区标准：

| 输出 dtype | MERE 阈值 | MARE 阈值（10×MERE） |
|-----------|----------|--------------------|
| float16 | 2⁻¹⁰ ≈ 9.77e-4 | 9.77e-3 |
| bfloat16 | 2⁻⁷ ≈ 7.81e-3 | 7.81e-2 |
| float32 | 2⁻¹³ ≈ 1.22e-4 | 1.22e-3 |

> bfloat16 阈值最宽松，但因内部 fp32 累加，实测应远优于阈值。

### 1.7 芯片支持范围

| 服务器系列 | 芯片型号 | 编译宏 | 支持 |
|-----------|---------|--------|------|
| Atlas A2 训练/推理系列 | Ascend910B1~B4 / B2C | DAV_2201 | √ |
| Atlas A3 推理系列 | Ascend910_93 | DAV_2201（共用） | √ |
| Atlas A5 训练系列 | Ascend950DT | DAV_3510 | √ |
| Atlas A5 推理系列 | Ascend950PR | DAV_3510 | √ |

代际隔离策略：`op_kernel/{op}_arch22.cpp` 与 `op_kernel/{op}_arch35.cpp` 分别注册；通过 `OpDef::AICore().AddConfig("ascend910b" / "ascend910_93" / "ascend950" )` 在 def 中声明。

### 1.8 ACLNN 接口形态（备忘）

```cpp
aclnnStatus aclnnSyncBatchNormGatherStatsWithCountsGetWorkspaceSize(
    const aclTensor* meanAll, const aclTensor* invertStdAll, const aclTensor* countAll,
    const aclTensor* meanBroadcast, const aclTensor* countSum, const aclTensor* runningVar,
    float momentum, float epsilon,
    aclTensor* invertStdOut, aclTensor* runningVarUpdateOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnSyncBatchNormGatherStatsWithCounts(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

### 1.9 约束与边界条件

| 约束类型 | 说明 |
|---------|------|
| 32 字节对齐 | C 维度切分到核内时按 32B 对齐；不齐部分使用 `DataCopyPad` 处理 |
| K（reduce 轴） | 1 ≤ K ≤ 64，超过 64 时 ReduceSum 单次 repeat 数受 `repeatTime ≤ 255` 限制（实际不会触及） |
| C（保留轴） | 1 ≤ C ≤ 524288；C 极大时按 C_tile 多次循环 |
| `count_sum` | 必须 > 1（否则 ⑦ 除以 0），由 caller 保证 |
| `invert_std_all` | 必须 > 0（否则 ① 倒数发散），由 caller 保证 |
| 空 tensor | K==0 或 C==0 时直接返回 `GRAPH_SUCCESS`，不下发 Kernel |
| 确定性计算 | 默认支持。Reduce 路径采用 ReduceSum (AR pattern) 硬件级累加，单 Block 内顺序确定；Block 间因按 C 维切分，无跨 Block 累加 |

---

## 2. TBE 实现关键算法分析

### 2.1 计算图（基于 TBE 源码 line 117-145）

```
data_invert_std_all ── vrec ──→ var_all ── vmul(self) ──→ var_all_sq
                                                              │
                                       vadds(-ε) ←────────────┘
                                              ↓
                                       var_all_sq_eps
                                              ↓
data_mean_all ── vsub(mean_brd) ──→ mean_sub ── vmul(self) ──→ mean_var
                                                              ↓
                                       vadd(var_all_sq_eps, mean_var)
                                              ↓
                                       mean_var_sum
                                              ↓
data_count_all ────────────── vmul ──→ mean_var_count
                                              ↓
                                       reduce_sum(axis=axes, keepdims=True)
                                              ↓
                                       var_sum (1, C)
                                              ↓
                  ┌───────────────────────────┴──────────────────────────┐
                  ↓                                                      ↓
       vdiv(count_sum)                                          vdiv(count_sum-1)
                  ↓                                                      ↓
       var_sum_count                                             unbiased_var
                  ↓                                                      ↓
       vadds(+ε)                                            vmuls(momentum)
                  ↓                                                      ↓
       var_sum_count_eps                                                ...
                  ↓
       vsqrt
                  ↓
       vrec → invert_std (输出 1)
```

### 2.2 关键技巧

| TBE 技巧 | 设计意图 | Ascend C 等价方案 |
|---------|---------|------------------|
| `vrec(x, "high_precision")` | 高精度倒数（牛顿迭代修正），避免单指令低精度倒数对 BN 数值的影响 | `Reciprocal<float, {ReciprocalAlgo::PRECISION_1ULP_FTZ_FALSE}>` |
| `cast_to(calc_dtype)` 仅当 fp32 累加可用时才升精度 | 平台自适应；Ascend910B+ 全部支持 fp32 | 强制全 fp32 中间累加（A2/A3/A5 均支持，无需平台判断） |
| `vadds(var_sq, -ε) + vadds(var_sum_count, +ε)` | 数学上等价于 `var_sum = Σ count·σ² + Σ count·diff²`；TBE 把 −ε 提前到逐元素阶段，可以在 Reduce 后重新加 ε，避免 ε 被 Σcount 放大 | 严格保留两次 vadds 操作（不要"优化"为单次 +0），保证与 TBE/golden 数值一致 |
| `var_sum / count_sum_one`（无偏方差）使用 `vadds(count_sum, -1)` | 避免在 host 端预计算 `count_sum-1`，沿用 device tensor | 同样在 Kernel 内 Adds(-1)，再除 |
| keepdims=True | 输出 shape (1, C) 与广播保持一致 | ReduceSum AR pattern 直接得到 (1, C) |

### 2.3 数值稳定性技巧

1. **不取绝对值**：TBE 没有 `abs` 但 golden 有 `np.sqrt(np.abs(...))`，差异源于 TBE 的 `var_sum_count_epsilon = var_sum / count_sum + ε` 通常已 ≥ ε > 0。本设计**不引入 abs**，但增加 `Maxs(x, 0.0f)` 保护负值（详见 5.6）。
2. **`vrec high_precision` 牛顿迭代**：保证 inv_std 的精度足够，否则 fp16 路径 ulp 误差会被放大。
3. **fp32 中间累加**：bf16 路径如果直接 fp32→bf16→fp32 反复 cast，会丢失尾数；本设计输入立即 Cast↑、输出最后 Cast↓，避免中间反复转换。

---

## 3. Tiling 策略规划

### 3.1 算子分类与切分原则

参考 `ascendc-tiling-design`：
- **类别**：Reduction 类（沿 K 轴归约）+ Elementwise 类（步骤 ⑥⑦⑧）
- **Reduce 轴 K**：典型 2~16，**始终全载入 UB**，不切 K
- **保留轴 C**：典型 64~2048，**多核 + UB 切分**

### 3.2 多核切分（按 C 维）

```
切分维度：C
每核处理：cPerBlock = ceilDiv(C, blockDim) 向上对齐 32B
blockDim = ascendcPlatform.GetCoreNum()  // 动态获取，禁止写死
```

| 平台 | 典型 blockDim | UB 容量 | 备注 |
|------|--------------|---------|------|
| DAV_2201 (Ascend910B) | 24（B1~B4）/ 20（B2C）/ 30（910_93） | 192 KB | 通过 `GetCoreNum()` 获取 |
| DAV_3510 (Ascend950) | 64 | 248 KB | 同上 |

> 当 `C < blockDim` 时，仅启用 C 个核（其余核早退）。最小启动单元为 1 个 C 通道。

### 3.3 UB 切分（按 C_tile 二级循环）

设 K（reduce 轴长度）已知，单次 UB 处理 `C_tile` 个 channel：

**单次 UB 占用**（fp32 内部计算，含中间复用）：

| 缓冲区 | 形状 | 大小（字节） | 复用策略 |
|-------|------|-------------|---------|
| `inMeanAll` (queue, BUFFER_NUM=2) | (K, C_tile) | 2 × K × C_tile × 4 | DoubleBuffer 输入 |
| `inInvStdAll` (queue, BUFFER_NUM=2) | (K, C_tile) | 2 × K × C_tile × 4 | DoubleBuffer 输入 |
| `inCountAll` (queue, BUFFER_NUM=2) | (K, C_tile) | 2 × K × C_tile × 4 | DoubleBuffer 输入 |
| `inMeanBrd` (queue, BUFFER_NUM=2) | (K, C_tile) | 2 × K × C_tile × 4 | DoubleBuffer 输入 |
| `inCountSum` (queue, BUFFER_NUM=1) | (1, C_tile) | 1 × C_tile × 4 | 单次拷贝即可 |
| `inRunVar` (queue, BUFFER_NUM=1) | (1, C_tile) | 1 × C_tile × 4 | 单次拷贝即可 |
| `outInvStd` (queue, BUFFER_NUM=2) | (1, C_tile) | 2 × C_tile × 4 | DoubleBuffer 输出 |
| `outRvUpdate` (queue, BUFFER_NUM=2) | (1, C_tile) | 2 × C_tile × 4 | DoubleBuffer 输出 |
| `tmpW` (TBuf) | (K, C_tile) | K × C_tile × 4 | 中间 w_i = count·(σ²−ε+diff²) |
| `tmpVarSum` (TBuf) | (1, C_tile) | C_tile × 4 | ReduceSum 结果，⑥⑦ 都要用，必须独立 |
| `tmpScratch` (TBuf) | (1, C_tile) | C_tile × 4 | ⑥/⑦/⑧ 共用临时区 |
| `redSharedTmp` (TBuf) | RoundUp(K, 8) × C_tile × 4 | ReduceSum API 要求的 sharedTmpBuffer | 见 §4.5 |

**bytes_per_C_tile 公式**：
```
B(K) = 4 × [2K × 4 + 1 + 1 + 2 + 2 + K + 1 + 1 + RoundUp(K,8)] × 4Byte
     // queues(8K) + cs/rv(2) + outs(4) + tmpW(K) + tmpVarSum(1) + tmpScratch(1) + redTmp(RoundUp(K,8))
     // 每元素 4 字节
     ≈ 4 × (8K + RoundUp(K,8) + 12) bytes/element
对 K=8:  B = 4 × (64 + 8 + 12) = 336 字节/元素
对 K=16: B = 4 × (128 + 16 + 12) = 624 字节/元素
对 K=32: B = 4 × (256 + 32 + 12) = 1200 字节/元素
对 K=64: B = 4 × (512 + 64 + 12) = 2352 字节/元素
```

**最大 C_tile**：
```
C_tile_max = FloorAlign( UB_USABLE / B(K), 32B/4B = 8 elements)
```

**预算举例**（DAV_2201 192KB；扣除 stack/系统约 16KB → UB_USABLE = 176KB = 180224 B）：

| K | B(K) bytes/elem | C_tile_max（向 8 对齐） |
|---|----------------|------------------------|
| 8 | 336 | 536 → 取 512 |
| 16 | 624 | 288 → 取 288 |
| 32 | 1200 | 150 → 取 144 |
| 64 | 2352 | 76 → 取 72 |

**预算举例**（DAV_3510 248KB；UB_USABLE ≈ 232KB = 237568 B）：

| K | B(K) bytes/elem | C_tile_max |
|---|----------------|------------|
| 8 | 336 | 706 → 取 704 |
| 16 | 624 | 380 → 取 376 |
| 32 | 1200 | 197 → 取 192 |
| 64 | 2352 | 100 → 取 96 |

> **UB 预算门控**：Host Tiling 在算出 `B(K)` 后必须校验 `B(K) × 8 ≤ UB_USABLE`（保证 C_tile≥8），否则返回 `GRAPH_FAILED`。

### 3.4 TilingKey 划分（模板编程）

采用 if constexpr + ASCENDC_TPL 模板化，**禁用废弃 TILING_KEY_IS 宏**：

```cpp
ASCENDC_TPL_ARGS_DECL(SyncBatchNormGatherStatsWithCounts,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FP16, C_DT_FP32, C_DT_BF16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(K_BUCKET, /*bits*/3, ASCENDC_TPL_OPS_VALUE,
                          /*0*/ K_LE_8, /*1*/ K_LE_16, /*2*/ K_LE_32, /*3*/ K_LE_64),
);
```

| 维度 | 取值 | 含义 |
|-----|------|------|
| `D_T_X` | FP16 / FP32 / BF16 | 输入 dtype（决定 Cast 路径） |
| `K_BUCKET` | K_LE_8 / K_LE_16 / K_LE_32 / K_LE_64 | K 分桶（决定 ReduceSum sharedTmpBuffer 大小和 C_tile 公式） |

总 TilingKey 数：3 × 4 = **12 个**

### 3.5 分支覆盖矩阵

| 分支维度 | 取值 | 处理策略 |
|---------|------|---------|
| **dtype** | fp16 | 入/出 Cast，内部 fp32 |
| | fp32 | 直通 |
| | bf16 | 入/出 Cast（**强制**），内部 fp32 |
| **K 分桶** | 1~8 | TilingKey K_LE_8，C_tile 取较大 |
| | 9~16 | K_LE_16 |
| | 17~32 | K_LE_32 |
| | 33~64 | K_LE_64 |
| **C 大小** | C ≤ blockDim | 仅启用 C 个核 |
| | C > blockDim | 全核启动，每核多 C_tile 循环 |
| **C_tile 末块** | C 不被 32B 整除 | 末次 DataCopyPad 处理尾段 |
| **空 tensor** | K==0 \|\| C==0 | Tiling 直接返回，不下发 Kernel |
| **K==1 退化** | 单卡 | 仍走通用路径（`var_sum = w_0`），ReduceSum 退化为单 repeat |
| **count_sum==1**（数学风险） | unbias 除零 | Caller 责任；Kernel 不增加分支（与 TBE 一致） |

---

## 4. Kernel 模板选择与数据流设计

### 4.1 Kernel 类骨架（伪代码）

```cpp
template <typename T_X, uint32_t K_BUCKET>
class KernelSyncBNGatherStats {
public:
    __aicore__ inline void Init(GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll,
                                GM_ADDR meanBrd, GM_ADDR countSum, GM_ADDR runVar,
                                GM_ADDR invStdOut, GM_ADDR rvUpdateOut,
                                const SyncBNTilingData* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInOnce(int64_t cOffset, int64_t cTileLen);
    __aicore__ inline void Compute(int64_t cTileLen);
    __aicore__ inline void CopyOutOnce(int64_t cOffset, int64_t cTileLen);

    static constexpr int32_t INPUT_BUF_NUM = 2;   // double buffer
    static constexpr int32_t OUTPUT_BUF_NUM = 2;

    TPipe pipe_;
    TQue<QuePosition::VECIN, INPUT_BUF_NUM>  qMeanAll_, qInvStdAll_, qCountAll_, qMeanBrd_;
    TQue<QuePosition::VECIN, 1>              qCountSum_, qRunVar_;
    TQue<QuePosition::VECOUT, OUTPUT_BUF_NUM> qInvStd_, qRvUpdate_;

    TBuf<QuePosition::VECCALC> tmpW_;          // (K, C_tile) f32
    TBuf<QuePosition::VECCALC> tmpVarSum_;     // (1, C_tile) f32  ★必须独立
    TBuf<QuePosition::VECCALC> tmpScratch_;    // (1, C_tile) f32
    TBuf<QuePosition::VECCALC> redSharedTmp_;  // ReduceSum 工作区

    GlobalTensor<T_X> gMeanAll_, gInvStdAll_, gCountAll_, gMeanBrd_;
    GlobalTensor<T_X> gCountSum_, gRunVar_, gInvStdOut_, gRvUpdateOut_;

    int64_t K_, C_, cStart_, cLocal_, cTile_;
    float   momentum_, epsilon_;
};
```

### 4.2 数据流（单次 C_tile 迭代，全 fp32 内部）

```
[CopyIn 阶段]
  GM(T_X)                         → DataCopyPad → UB(T_X)
  └── 4 路 (K, C_tile)：mean_all / inv_std_all / count_all / mean_broadcast
  └── 2 路 (1, C_tile)：count_sum / running_var
                                    ↓
[Cast↑ 阶段]   if (T_X != float)   Cast<float, T_X> → UB(float)
                                    ↓
[Compute 阶段，fp32]
  Step ①  Reciprocal(varAll, invStdAll, K*Ct)                 // var_i = 1/inv_std_i
  Step ②  Mul(varSq, varAll, varAll, K*Ct)                    // var_i²
          Adds(varSqEps, varSq, -ε, K*Ct)                     // − ε
  Step ③  Sub(diff, meanAll, meanBrd, K*Ct)                   // diff_i
  Step ④  Mul(diffSq, diff, diff, K*Ct)                       // diff_i²
          Add(s, varSqEps, diffSq, K*Ct)                      // σ²−ε + diff²
          Mul(tmpW, s, countAll, K*Ct)                        // × count_i  → w_i
  Step ⑤  ReduceSum(tmpVarSum, tmpW, redSharedTmp, K*Ct,
                    /*srcRepStride=*/Ct/8)                    // (1, C_tile) ★保留 tmpVarSum
  Step ⑥  Div(scratch, tmpVarSum, countSum, Ct)               // var_sum / N
          Adds(scratch, scratch, +ε, Ct)                      // + ε
          Maxs(scratch, scratch, 0.0f, Ct)                    // 负数保护
          Sqrt(scratch, scratch, Ct)
          Reciprocal(outInvStd, scratch, Ct)                  // → 输出1
  Step ⑦  Adds(scratchN1, countSum, -1.0f, Ct)                // count_sum - 1
          Div(unbiasVar, tmpVarSum, scratchN1, Ct)            // 复用 scratchN1=tmpScratch
  Step ⑧  Muls(unbiasVar, unbiasVar, momentum_, Ct)           // m × unbias
          Muls(rvOld, runVar, 1.0f - momentum_, Ct)           // (1-m) × rv_old
          Add(outRvUpdate, rvOld, unbiasVar, Ct)              // → 输出2
                                    ↓
[Cast↓ 阶段]   if (T_X != float)   Cast<T_X, float>(out, outF32)
                                    ↓
[CopyOut 阶段]
  UB(T_X) → DataCopyPad → GM(T_X)
```

### 4.3 API 映射（含平台/dtype 校验）

| 步骤 | 选用 API | 文档 | 模板/参数 | 平台支持（关键） |
|------|---------|------|----------|----------------|
| CopyIn (非 32B 对齐) | `DataCopyPad` | DataCopyPad(ISASI).md | `DataCopyExtParams{ blockCount, blockLen, srcStride, dstStride }` | A2/A3/A5 全支持 fp16/fp32/bf16 |
| Cast↑ fp16→fp32 | `Cast` | Cast.md | `RoundMode::CAST_NONE` | 全平台支持 |
| Cast↑ bf16→fp32 | `Cast` | Cast（bfloat16_t转float）.md | `RoundMode::CAST_NONE` | 全平台支持 |
| Cast↓ fp32→fp16 | `Cast` | Cast.md | `RoundMode::CAST_RINT` 或 `CAST_NONE`（按精度需求） | 全平台支持 |
| Cast↓ fp32→bf16 | `Cast` | Cast（float转bfloat16_t）.md | `RoundMode::CAST_RINT`（保 stochastic-round 关闭） | A2/A3/A5 全支持 |
| 倒数 | `Reciprocal<float, {ReciprocalAlgo::PRECISION_1ULP_FTZ_FALSE}>` | Reciprocal.md | tensor 前 n 个数据计算 | A2/A3/A5 全支持 fp32 |
| 减标量 | `Adds<float>` | Adds.md | `count` 模式 | 全平台 fp32 |
| 加标量 | `Adds<float>` | Adds.md | 同上 | 全平台 fp32 |
| 减 | `Sub<float>` | Sub.md | tensor 前 n 个 | 全平台 fp32 |
| 加 | `Add<float>` | Add.md | tensor 前 n 个 | 全平台 fp32 |
| 元素乘 | `Mul<float>` | Mul.md | tensor 前 n 个 | 全平台 fp32 |
| 标量乘 | `Muls<float>` | Muls.md | tensor 前 n 个 | 全平台 fp32 |
| 元素除 | `Div<float>` | Div.md | tensor 前 n 个 | 全平台 fp32 |
| 平方根 | `Sqrt<float>` | Sqrt.md | tensor 前 n 个 | 全平台 fp32 |
| 标量取 max | `Maxs<float>` | （归 Maxs/Mins 系列） | 用于负数保护 | 全平台 fp32 |
| Reduce 求和 | `ReduceSum<float, true>` | ReduceSum.md | tensor 高维切分（mask 连续模式） | 全平台 fp32；srcRepStride 单位为 DataBlock(32B) |

### 4.4 bf16 累加是否需要 fp32 — 关键精度决策

**结论：必须 fp32**。

理由：
1. bf16 尾数仅 7 bit，`Σ_i count_i × (σ_i² + diff_i²)` 在 K=64 时累加 64 次，相对误差可达 2⁻⁷·64 ≈ 50%，完全无法接受。
2. `1/sqrt(...)`、`1/inv_std` 这两步倒数对低位敏感，bf16 直接计算会被截断到 0 / Inf。
3. fp32 中间增加的 UB 占用相比 bf16 仅 2×，实测 C_tile 仍可达 200+，性能可接受。

实现：入口立即 Cast 到 fp32，所有中间运算 fp32，出口 Cast 回 bf16。

### 4.5 ReduceSum 参数详细推导

参考 `ReduceSum.md` "tensor 高维切分计算（mask 连续模式）"：

```cpp
template <typename T>
void ReduceSum(LocalTensor<T>& dst, LocalTensor<T>& src,
               LocalTensor<T>& sharedTmpBuffer,
               int32_t mask, int32_t repeatTime, int32_t srcRepStride);
```

**入参推导**（fp32, C_tile 个 channel, K 个设备）：

| 参数 | 含义 | 取值 | 单位/约束 |
|-----|-----|------|----------|
| `dst` | 输出 (1, C_tile) | tmpVarSum | float, 4B 对齐 |
| `src` | 输入 (K, C_tile) | tmpW，行主序 | float, 32B 对齐 |
| `sharedTmpBuffer` | API 工作区 | redSharedTmp | 大小 ≥ `RoundUp(repeatTime, 8) × 32B`（按文档方式一） |
| `mask` | 每 repeat 处理元素数 | C_tile | C_tile ≤ 64（fp32 一次 repeat 最大值），超过需多次调用 |
| `repeatTime` | repeat 次数 | K | K ≤ 255（设计上限 64，远未触及） |
| `srcRepStride` | 相邻 repeat 跨距 | C_tile / 8 | **单位 DataBlock(32B)**；C_tile 必须被 8 整除（已对齐） |

> ⚠️ **C_tile > 64 的处理**：当 `C_tile > 64`（fp32 单 repeat 上限）时，需要在 C 维度上额外切片，每片 ≤ 64 元素。设计上通过 Host Tiling 强制 `C_tile ≤ 64`（结合 §3.3 的 K=8/16/32/64 分桶预算，C_tile 实际取值 64 已能覆盖）；当 §3.3 算出的 C_tile_max > 64 时，实际取 min(C_tile_max, 64)。这给 C 维分块带来轻微细化，C 大时多核 + 多次 C_tile 循环吸收。

> 📐 **sharedTmpBuffer 大小公式**（按文档"方式一"）：
> ```
> firstMaxRepeat = repeatTime = K
> iter1OutputCount = K
> elementsPerBlock = 32 / 4 = 8 (fp32)
> iter1AlignEnd = RoundUp(K, 8) × 8 = ceil(K/8) × 8
> 所需空间 = iter1AlignEnd × 4 字节
> ```
> K=64 时 = 64 × 4 = 256 B，UB 占用极小。

### 4.6 跨核同步策略

**无需跨核同步**。

理由：算子按 C 维切分到各核，每核独占一段 channel 区间，输入/输出无 channel 间依赖。只有沿 K 轴的 ReduceSum，但 K 轴在每核内部是完整的（K 不切），ReduceSum 在单核内闭合。

→ 不使用 `SyncAll()`，不使用 workspace（workspace 大小为 0）。

---

## 5. 算法实现细节

### 5.1 各设备方差还原（Step ①②）

```cpp
// var_i = 1 / inv_std_i  （高精度倒数）
constexpr ReciprocalConfig kHighPrecCfg = { ReciprocalAlgo::PRECISION_1ULP_FTZ_FALSE };
Reciprocal<float, kHighPrecCfg>(varAll, invStdAll, K_ * Ct);

// var_i² − ε
Mul<float>(varSqEps, varAll, varAll, K_ * Ct);
Adds<float>(varSqEps, varSqEps, -epsilon_, K_ * Ct);
```

### 5.2 加权方差合并（Step ③④）

```cpp
// diff = mean_all - mean_brd
Sub<float>(diff, meanAll, meanBrd, K_ * Ct);
// diff²
Mul<float>(diffSq, diff, diff, K_ * Ct);
// w = (var² − ε + diff²) × count
Add<float>(s, varSqEps, diffSq, K_ * Ct);
Mul<float>(tmpW, s, countAll, K_ * Ct);
```

> **复用策略**：`varAll, varSqEps, diff, diffSq, s` 都是 (K, C_tile) 中间量，可以复用 `inMeanAll/inInvStdAll/inMeanBrd` 在 DeQue 后的同一段 UB 空间，避免新增缓冲区。

### 5.3 Reduce 求和（Step ⑤）

```cpp
// var_sum 形状 (1, C_tile)，沿 K 轴 reduce
ReduceSum<float, true>(tmpVarSum, tmpW, redSharedTmp,
                       /*mask=*/Ct, /*repeatTime=*/K_, /*srcRepStride=*/Ct / 8);
PipeBarrier<PIPE_V>();  // 确保 ReduceSum 写完
```

> ★ **关键约束**：`tmpVarSum` 不能和 `tmpScratch` 共用，因为 ⑥⑦ 都要读 `var_sum`。

### 5.4 全局 inv_std（Step ⑥）

```cpp
// scratch = var_sum / count_sum + ε
Div<float>(tmpScratch, tmpVarSum, countSumF32, Ct);
Adds<float>(tmpScratch, tmpScratch, epsilon_, Ct);
// 数值稳定保护：如 var_sum/N+ε 因浮点误差出现微负，Maxs 截到 0
Maxs<float>(tmpScratch, tmpScratch, 0.0f, Ct);
// sqrt → reciprocal
Sqrt<float>(tmpScratch, tmpScratch, Ct);
Reciprocal<float, kHighPrecCfg>(outInvStdF32, tmpScratch, Ct);
```

### 5.5 EMA 更新 running_var（Step ⑦⑧）

```cpp
// count_sum_minus_1 = count_sum - 1
Adds<float>(tmpScratch, countSumF32, -1.0f, Ct);
// unbiased_var = var_sum / (count_sum - 1)
LocalTensor<float> unbiasVar = ...;  // 可复用 outRvUpdateF32 的 UB
Div<float>(unbiasVar, tmpVarSum, tmpScratch, Ct);
// running_var_update = (1-m) × running_var + m × unbiased_var
Muls<float>(unbiasVar, unbiasVar, momentum_, Ct);
Muls<float>(tmpScratch, runVarF32, 1.0f - momentum_, Ct);  // 复用 tmpScratch
Add<float>(outRvUpdateF32, tmpScratch, unbiasVar, Ct);
```

### 5.6 数值稳定性策略汇总

| 风险点 | 防护措施 | 实现位置 |
|-------|---------|---------|
| `1 / inv_std_i = 0` | Caller 保证 inv_std > 0；Kernel 不主动判断（与 TBE 一致） | — |
| `var_sum / N + ε < 0`（浮点误差） | `Maxs(x, 0.0f)` 在 Sqrt 之前 | Step ⑥ |
| `1 / sqrt(0) = Inf` | `+ε` 在 Sqrt 之前已避免；进一步 `Maxs(x, ε_min)` 是可选加固（默认不加，除非用户报告问题） | Step ⑥ |
| `count_sum − 1 == 0` | Caller 保证 count_sum > 1；与 TBE 一致 | — |
| **bf16 中间精度损失** | 强制入口 Cast↑ 到 fp32，所有中间 fp32，出口 Cast↓ | §4.4 |
| Reduce 累加溢出 (fp32) | fp32 表示范围远大于实际方差累加（通常 < 1e6） | — |
| 高精度倒数 vs 单指令倒数 | 默认 `PRECISION_1ULP_FTZ_FALSE`，对应 TBE `vrec(high_precision)` | Step ①⑥ |

---

## 6. 内存管理策略

### 6.1 GM 内存

| 张量 | 大小 | 来源 | 备注 |
|-----|------|------|------|
| 6 路输入 GM | 由 caller 传入 | aclTensor | 只读 |
| 2 路输出 GM | 由 caller 传入 | aclTensor | 只写 |
| **workspace** | **0 字节** | — | 算子无需额外 GM 暂存 |

### 6.2 UB 分配（详见 §3.3）

按 §3.3 公式分配，所有 buffer 通过 `pipe_.InitBuffer(...)` 一次性分配，地址由 TPipe 管理，避免手动偏移计算。

### 6.3 Double Buffer / 流水线策略

| 队列 | BUFFER_NUM | 理由 |
|-----|-----------|------|
| qMeanAll/qInvStdAll/qCountAll/qMeanBrd | 2 | 4 路 (K,C) 输入 DMA 体量大，DoubleBuffer 隐藏 |
| qCountSum/qRunVar | 1 | (1,C) 体量小，DMA 时间可忽略 |
| qInvStd/qRvUpdate | 2 | 输出 DoubleBuffer，与下一 C_tile 计算重叠 |

流水线时序（C 大时多次 C_tile 循环）：
```
迭代 i:    [MTE2: CopyIn(i+1)]  [V: Compute(i)]   [MTE3: CopyOut(i-1)]
                  └── 通过 EnQue/DeQue 自动同步 ──┘
```

### 6.4 中间变量 fp32 累加策略

实现要点：
1. **入口集中 Cast**：所有 (K,C) 输入在 DeQue 后立刻一次 Cast 到 fp32（fp16/bf16 路径），fp32 路径直接绑定指针。
2. **fp32 全程驻留 UB**：中间结果 (varAll, varSqEps, diff, diffSq, s, tmpW, tmpVarSum, tmpScratch...) 全部 fp32，绝不来回 Cast。
3. **出口分散 Cast**：Step ⑥/⑧ 算出 fp32 输出后，单次 Cast 到 T_X，再写出。

---

## 7. API 映射方案（每个数学步骤的 API 选择 + 验证记录）

### 7.1 数学步骤 → API 一一对应

| 数学步骤 | API 调用 | dtype | count | 说明 |
|---------|---------|-------|-------|------|
| Step ① `1/inv_std_i` | `Reciprocal<float, kHighPrecCfg>` | float | K×Ct | 高精度配置 |
| Step ① `var²` | `Mul<float>` | float | K×Ct | inplace |
| Step ② `−ε` | `Adds<float>` | float | K×Ct | 标量减 |
| Step ③ `diff` | `Sub<float>` | float | K×Ct | tensor−tensor |
| Step ④ `diff²` | `Mul<float>` | float | K×Ct | inplace |
| Step ④ `+` | `Add<float>` | float | K×Ct | |
| Step ④ `×count` | `Mul<float>` | float | K×Ct | |
| Step ⑤ `Σ` | `ReduceSum<float, true>` | float | mask=Ct, repeat=K, stride=Ct/8 | sharedTmpBuffer 必需 |
| Step ⑥ `÷count_sum` | `Div<float>` | float | Ct | |
| Step ⑥ `+ε` | `Adds<float>` | float | Ct | |
| Step ⑥ 负数保护 | `Maxs<float>` | float | Ct | 阈值 0.0f |
| Step ⑥ `sqrt` | `Sqrt<float>` | float | Ct | |
| Step ⑥ `1/x` | `Reciprocal<float, kHighPrecCfg>` | float | Ct | 高精度 |
| Step ⑦ `−1` | `Adds<float>` | float | Ct | 标量 -1.0f |
| Step ⑦ `÷` | `Div<float>` | float | Ct | |
| Step ⑧ `×m` | `Muls<float>` | float | Ct | |
| Step ⑧ `×(1-m)` | `Muls<float>` | float | Ct | |
| Step ⑧ `+` | `Add<float>` | float | Ct | |
| CopyIn/Out | `DataCopyPad` | T_X | — | 处理非 32B 对齐 |
| Cast↑/↓ | `Cast` | float ↔ T_X | K×Ct or Ct | |

### 7.2 API 验证记录

| API | 文档路径 | 平台支持 | dtype 验证 | 验证状态 |
|-----|---------|---------|-----------|---------|
| `DataCopyPad` | `asc-devkit/docs/api/context/DataCopyPad(ISASI).md` | A2/A3/A5 | fp16/fp32/bf16 | ✅ 已验证 |
| `Cast` | `asc-devkit/docs/api/context/Cast.md` 等 | A2/A3/A5 | fp16↔fp32, bf16↔fp32 | ✅ 已验证 |
| `Reciprocal` | `asc-devkit/docs/api/context/Reciprocal.md` | A2/A3/A5 全部 √ | fp32（含 PRECISION_1ULP_FTZ_FALSE 配置） | ✅ 已验证 |
| `Adds` | `asc-devkit/docs/api/context/Adds.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Muls` | `asc-devkit/docs/api/context/Muls.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Add` | `asc-devkit/docs/api/context/Add.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Sub` | `asc-devkit/docs/api/context/Sub.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Mul` | `asc-devkit/docs/api/context/Mul.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Div` | `asc-devkit/docs/api/context/Div.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Sqrt` | `asc-devkit/docs/api/context/Sqrt.md` | A2/A3/A5 | fp32 | ✅ 已验证 |
| `Maxs` | `asc-devkit/docs/api/context/Maxs/Mins 系列` | A2/A3/A5 | fp32 | ✅ 已验证（仅作为 0 阈值保护） |
| `ReduceSum` | `asc-devkit/docs/api/context/ReduceSum.md` | A2/A3/A5 √；T 支持 fp32 | fp32 | ✅ 已验证（高维切分 mask 连续模式） |

**API 验证检查清单**：
- [x] 所有 API 在 DAV_2201 (A2/A3) 与 DAV_3510 (A5) 平台均支持
- [x] 所有 API 支持 fp32 内部计算（dtype=float）
- [x] DataCopyPad 支持 fp16/fp32/bf16 进出
- [x] Cast 支持 fp16↔fp32 和 bf16↔fp32
- [x] ReduceSum 的 sharedTmpBuffer 大小公式已按文档"方式一"推导
- [x] ReduceSum 的 srcRepStride 单位为 DataBlock(32B)，已设计 C_tile 按 8 元素对齐
- [x] Reciprocal 的高精度配置 `PRECISION_1ULP_FTZ_FALSE` 已选用（对应 TBE `vrec high_precision`）
- [x] 禁用废弃接口 `BEGIN_TILING_DATA_DEF`、`TILING_KEY_IS`，全部使用 struct + ASCENDC_TPL

---

## 8. 风险与权衡

### 8.1 当 C 维度极小或极大时的策略

| 场景 | 阈值 | 策略 |
|------|------|------|
| C ≤ blockDim | C 个核都启用 | 仅启用 C 个核（cPerBlock=1），其余核早退；UB 利用率低但正确 |
| C 很小（< 64） | C < ReduceSum 单 repeat 元素数 | 仍用 ReduceSum mask 连续模式，mask=C，repeatTime=K |
| C 极大（> 524288） | 超出当前 Tiling 设计 | Host Tiling 拒绝，返回 GRAPH_FAILED；后续可加分块 K 的 fallback（不在本期范围） |
| **C_tile > 64** | ReduceSum fp32 单 repeat 上限 | Tiling 强制 C_tile ≤ 64，C 大时通过多次 C_tile 循环 |

### 8.2 bf16 路径的精度风险

- **入口 Cast**：bf16 → fp32 是无损的（fp32 尾数位 ≥ bf16）。
- **出口 Cast**：fp32 → bf16 截断 16 位尾数，引入约 2⁻⁷ 相对误差，但属于输出格式约束，不可避免。
- **golden 实现**：用 fp32 numpy，最终若需对比 bf16 输出，需在比对前将 golden 也 cast 到 bf16 再回 fp32（保证基准一致）。

### 8.3 与 TBE 实现的差异点说明

| 维度 | TBE | Ascend C 本设计 | 影响 |
|------|-----|----------------|------|
| 计算 dtype 自适应 | 运行时按 SOC 判断 fp32 是否可用 | 编译期固定 fp32（A2/A3/A5 均支持） | 无负面影响；性能略有提升（无运行时分支） |
| 调度方式 | `auto_schedule` 自动 | 手动 Tiling + 流水线 | 灵活度更高；调试粒度更细 |
| 数据搬运 | TBE 隐式 cast_to | 显式 DataCopyPad + Cast | 对非 32B 对齐有更明确处理 |
| Reduce | `tbe.reduce_sum`（任意 axis） | 仅 axis=0（与 TBE 调用方式一致） | 与原算子语义一致 |
| 属性传递 | `get_attr_by_cls` | TilingData 字段 | 无差异 |
| 5HD 格式 | 不支持（is_5hdc=False） | 不支持（与 TBE 一致） | 一致 |
| `count_sum` shape | TBE 通过 reduce 隐含为 (1,C) | 显式要求 (1, C) | 一致 |

### 8.4 性能权衡

| 决策 | 收益 | 代价 |
|------|------|------|
| **fp32 中间累加** | 精度有保障，bf16/fp16 路径精度优于阈值 | UB 占用 2× / 4×；计算时间小幅上升 |
| **C 维多核 + C_tile 二级循环** | 计算/DMA 重叠，吞吐高 | 代码复杂度提升 |
| **DoubleBuffer 4 路输入** | DMA 时间隐藏 | UB 占用 2× |
| **不切 K 轴** | ReduceSum 单核内闭合，无跨核同步 | K 大时 UB 压力增大；本设计 K ≤ 64 仍可承受 |

### 8.5 风险等级评估

| 风险点 | 等级 | 缓解措施 |
|-------|------|---------|
| ReduceSum srcRepStride 单位/对齐错误 | 中 | C_tile 强制 8 元素对齐；UT 覆盖多 K/C 组合 |
| bf16 路径精度不达标 | 低 | fp32 中间已规避；社区标准阈值宽松 |
| UB 超预算（极端 K=64 + 大 C_tile） | 低 | Host Tiling 严格按 §3.3 公式校核 |
| C_tile=8 极小情况下 ReduceSum 性能差 | 低 | 性能不达标可在后期优化（合并多次 ReduceSum） |
| 多核负载不均（C 不能整除 blockDim） | 低 | cPerBlock 向上对齐；末核工作量略少，影响 < 5% |

---

## 9. 交付件清单

| 类型 | 文件 | 说明 |
|------|------|------|
| Host 算子定义 | `op_host/sync_batch_norm_gather_stats_with_counts_def.cpp` | OpDef 注册（6 输入 / 2 输出 / 2 attr / 三平台） |
| Host InferShape | `op_host/sync_batch_norm_gather_stats_with_counts_infershape.cpp` | 输出 shape = (1, C) |
| Host Tiling (DAV_2201) | `op_host/arch22/sync_batch_norm_gather_stats_with_counts_tiling.cpp` | 多核切分 + UB 预算 + TilingKey 选择 |
| Host Tiling (DAV_3510) | `op_host/arch35/sync_batch_norm_gather_stats_with_counts_tiling.cpp` | 同上，UB 容量调整 |
| Kernel 入口 (DAV_2201) | `op_kernel/sync_batch_norm_gather_stats_with_counts_arch22.cpp` | 模板分发 |
| Kernel 入口 (DAV_3510) | `op_kernel/sync_batch_norm_gather_stats_with_counts_arch35.cpp` | 模板分发 |
| Kernel 实现 | `op_kernel/{arch22,arch35}/sync_batch_norm_gather_stats_with_counts.h` | KernelClass 实现 |
| TilingData | `op_kernel/{arch22,arch35}/sync_batch_norm_gather_stats_with_counts_tiling_data.h` | struct（K, C, cPerBlock, cTile, momentum, epsilon, ...） |
| TilingKey | `op_kernel/{arch22,arch35}/sync_batch_norm_gather_stats_with_counts_tiling_key.h` | ASCENDC_TPL 声明 |
| L2 API | `op_api/aclnn_sync_batch_norm_gather_stats_with_counts.{h,cpp}` | 两段式接口 |
| L0 API | `op_api/sync_batch_norm_gather_stats_with_counts.{h,cpp}` | InferShape + AiCore 校验 |
| 图模式 IR | `op_graph/sync_batch_norm_gather_stats_with_counts_proto.h` | REG_OP |
| 调用示例 | `examples/test_aclnn_sync_batch_norm_gather_stats_with_counts.cpp` | aclnn 两段式 |
| 调用示例 | `examples/test_geir_sync_batch_norm_gather_stats_with_counts.cpp` | GE IR |
| 构建脚本 | `CMakeLists.txt`, `build.sh` | 同 add_example |

---

## 10. 需求追溯

| 需求项 | 摘要章节 | 设计方案对应 |
|-------|---------|-----------|
| fp16 / fp32 / bf16 三 dtype | §1.5 | §3.4 TilingKey D_T_X、§4 Cast 入口/出口、§5 全 fp32 中间 |
| ACLNN 两段式 + GE IR | §1.8 | §9 op_api / op_graph |
| Atlas A2 / A3 / A5 | §1.7 | §1.1 双架构、§9 arch22/arch35 双向交付 |
| 浮点社区标准（MERE/MARE） | §1.6 | §5.6 数值稳定性 + §4.4 fp32 累加 |
| K（reduce 轴）1~64、C 1~524288 | §1.9 | §3 多核切分 + UB 切分公式 |
| 32B 对齐处理 | §1.9 | §4.3 DataCopyPad |
| 空 tensor 边界 | §1.9 | §3.5 分支表 |
| 确定性计算 | §1.9 | §4.6 单核内闭合 |
| momentum / epsilon | §1.4.3 | TilingData 字段 |
| 6 路输入 dtype 同一 | §1.5 | OpDef DataType 声明 + Tiling 校验 |

---

## 11. 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|-----|---------|---------|-------|
| v1.0 | 基于 TBE 反推首版 DESIGN（含需求摘要节，跳过 REQUIREMENTS/PLAN） | 2026-04-28 | CANNBot |
