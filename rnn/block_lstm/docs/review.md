# BlockLSTM / BlockLSTMGrad 算子需求评审文档

## 1. 需求概述

### 1.1 背景

TensorFlow 提供两个 BlockLSTM 前向算子和对应的反向算子：

| TF 接口 | gate 列序 | forget_bias | cell_clip | 备注 |
|---------|-----------|-------------|-----------|------|
| `tf.raw_ops.BlockLSTM` (V1) | icfo | 有（默认 1.0） | 有（默认 3.0） | 旧接口 |
| `tf.raw_ops.BlockLSTMV2` (V2) | ifco | 无（固定 0.0） | 有（默认 0.0） | 新接口 |

本需求在 Ascend 950PR (dav_3510) 上实现**统一**的前向/反向算子，通过 `gate_order` 属性区分 V1/V2，一次 launch 完成 LSTM cell 的全部计算。

### 1.2 目标平台

| 项 | 值 |
|----|-----|
| 芯片 | Ascend 950PR (dav_3510) |
| 架构 | arch35 |
| CANN 版本 | 9.2.0 |
| 数据类型 | fp32 |
| 数据格式 | ND |
| Kernel 类型 | MIX_AIC_1_2（1 AIC + 2 AIV per cluster） |

### 1.3 标杆

- **Golden**：TensorFlow CPU（`tf.raw_ops.BlockLSTM` / `BlockLSTMV2`）
- **Third-party**：TensorFlow GPU（NVIDIA A100，同 TF 接口）
- 精度标准：cross_check L1（三方对比）

---

## 2. 需求规格

### 2.1 前向 BlockLSTM

#### 2.1.1 OpDef

| 项 | 名称 | 类型 | ParamType | Shape | 说明 |
|----|------|------|-----------|-------|------|
| IN 0 | seq_len_max | int64 | REQUIRED | [1] | 实际序列长度，≤ T；ValueDepend(OPTIONAL) |
| IN 1 | x | float32 | REQUIRED | [T, B, I] | 输入序列 |
| IN 2 | cs_prev | float32 | REQUIRED | [B, H] | 初始 cell state |
| IN 3 | h_prev | float32 | REQUIRED | [B, H] | 初始 hidden state |
| IN 4 | w | float32 | REQUIRED | [I+H, 4H] | 融合权重（TF 原始布局） |
| IN 5 | wci | float32 | REQUIRED | [H] | peephole 权重 i（不用时传零张量） |
| IN 6 | wcf | float32 | REQUIRED | [H] | peephole 权重 f |
| IN 7 | wco | float32 | REQUIRED | [H] | peephole 权重 o |
| IN 8 | b | float32 | REQUIRED | [4H] | bias |
| OUT 0-6 | i, cs, f, o, ci, co, h | float32 | REQUIRED | [T, B, H] | 七个输出平面 |

#### 2.1.2 属性

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| forget_bias | float | 0.0 | forget gate 的 bias 偏移（V1 默认 1.0） |
| cell_clip | float | 0.0 | cell state 裁剪阈值（0 = 不裁剪） |
| use_peephole | bool | false | 是否启用 peephole 连接 |
| gate_order | string | "ifco" | 门排列顺序："ifco"(V2) / "icfo"(V1) |

#### 2.1.3 计算公式

```
igates = x @ w[0:I] + b                      # 输入投影（一次批量 GEMM）
hgates = h_{t-1} @ w[I:]                      # hidden 投影（T 步串行）

# 门计算（按 gate_order 顺序）
i_t = sigmoid(igates_i + hgates_i + wci * cs_{t-1})    # peephole 仅 use_peephole=true
f_t = sigmoid(igates_f + hgates_f + wcf * cs_{t-1} + forget_bias)
ci_t = tanh(igates_g + hgates_g)
o_t = sigmoid(igates_o + hgates_o + wco * cs_t)

cs_t = f_t * cs_{t-1} + i_t * ci_t
if cell_clip > 0: cs_t = clamp(cs_t, -cell_clip, cell_clip)
co_t = tanh(cs_t)
h_t = o_t * co_t
```

#### 2.1.4 seq_len_max 语义

- `seq_len_max < T` 时，`t >= seq_len_max` 的七个输出平面全部置零
- `seq_len_max` 未提供时退回 `T`

#### 2.1.5 InferShape

所有 7 个输出：`[T, B, H]`，其中 T 来自 x.dim(0)，B 来自 x.dim(1)，H 来自 cs_prev.dim(1)。

### 2.2 反向 BlockLSTMGrad

#### 2.2.1 OpDef

| 项 | 名称 | 类型 | ParamType | Shape | 说明 |
|----|------|------|-----------|-------|------|
| IN 0 | seq_len_max | int64 | REQUIRED | [1] | ValueDepend(OPTIONAL) |
| IN 1-8 | x, cs_prev, h_prev, w, wci, wcf, wco, b | float32 | REQUIRED | 同前向输入 | 前向输入 |
| IN 9-15 | i, cs, f, o, ci, co, h | float32 | REQUIRED | [T,B,H] | 前向输出 |
| IN 16 | cs_grad | float32 | REQUIRED | [T, B, H] | cell state 梯度 |
| IN 17 | h_grad | float32 | REQUIRED | [T, B, H] | hidden state 梯度 |
| OUT 0 | x_grad | float32 | REQUIRED | [T, B, I] | 输入梯度 |
| OUT 1 | cs_prev_grad | float32 | REQUIRED | [B, H] | 初始 cell state 梯度 |
| OUT 2 | h_prev_grad | float32 | REQUIRED | [B, H] | 初始 hidden state 梯度 |
| OUT 3 | w_grad | float32 | REQUIRED | [I+H, 4H] | 权重梯度 |
| OUT 4 | wci_grad | float32 | REQUIRED | [H] | peephole 权重梯度 i |
| OUT 5 | wcf_grad | float32 | REQUIRED | [H] | peephole 权重梯度 f |
| OUT 6 | wco_grad | float32 | REQUIRED | [H] | peephole 权重梯度 o |
| OUT 7 | b_grad | float32 | REQUIRED | [4H] | bias 梯度 |

#### 2.2.2 属性

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| use_peephole | bool | false | 与前向一致 |
| gate_order | string | "ifco" | 与前向一致 |

> **注意**：反向没有 `forget_bias` 和 `cell_clip` 属性（与 TF 对齐）。`cell_clip` 的导数被刻意忽略——TF 自身就是这样实现的。

#### 2.2.3 计算公式

反向分三阶段：

**Phase A — 反向递归（T 步串行，逆序）**

```
for t = T-1 downto 0:
    dh = dh_carry + h_grad[t]
    dcs = dcs_carry + cs_grad[t]
    dcs += (1 - co^2) * dh * o
    do = dh * co * o * (1-o)       → go
    if use_peephole: dcs += wco * do
    dci = dcs * (1 - ci^2) * i     → t1
    di = dcs * ci * i * (1-i)      → t2
    df = dcs * c_prev * f * (1-f)  → t3
    if use_peephole: dcs_carry += wci * di + wcf * df
    dcs_carry = dcs * f
    dG[t] = [di, df, dci, do]      # 写入 workspace
    db += sum_rows(dG[t])           # UB 累加
    if use_peephole: dwci += di * c_prev; dwcf += df * c_prev; dwco += do * cs_t
```

**Phase B — dX（一次批量 GEMM，逐行独立）**

```
dX[t, b, :] = dG[t, b, :] @ w[0:I]^T
```

**Phase C — dW（跨 cluster 归约）**

```
dW[j, n] = sum over (t, b) of xh[t, b, j] * dG[t, b, n]
```

#### 2.2.4 确定性 Reduction

w_grad、b_grad、peephole_grad 的跨 cluster 归约采用**确定性 reduction**：

1. 每个 AIV 将自己的 partial 写入 workspace 独立槽位
2. `SyncAll<true>()` 同步所有 AIV（AIC 不参与）
3. Cluster 0 的 AIV-0 按固定顺序读取所有 partial 并求和

| 输出 | workspace 布局 | 槽位数 |
|------|---------------|--------|
| w_grad | `[blockDim, I+H, 4H]` per-cluster | blockDim |
| b_grad | `[blockDim*2, 4H]` per-AIV | blockDim × 2 |
| peephole_grad | `[blockDim*2, 3H]` per-AIV | blockDim × 2 |

> b_grad 和 peephole_grad 使用 per-AIV 槽位（而非 per-cluster），因为同 cluster 的两个 AIV 各自累加不同行的 dG，写到同一个 partial 会互相覆盖。

---

## 3. 标杆与对标

### 3.1 对标接口

| 方向 | NPU 接口 | TF 对标接口 | 对标方式 |
|------|----------|------------|---------|
| 前向 V1 | `aclnnBlockLstm(gate_order="icfo")` | `tf.raw_ops.BlockLSTM` | 逐 output 比对 |
| 前向 V2 | `aclnnBlockLstm(gate_order="ifco")` | `tf.raw_ops.BlockLSTMV2` | 逐 output 比对 |
| 反向 V1 | `aclnnBlockLstmGrad(gate_order="icfo")` | `tf.raw_ops.BlockLSTMGrad` | 逐 output 比对 |
| 反向 V2 | `aclnnBlockLstmGrad(gate_order="ifco")` | `tf.raw_ops.BlockLSTMGradV2` | 逐 output 比对 |

### 3.2 三方对比方案

```
NPU (Ascend 950PR)  ←→  Golden (TF CPU)  ←→  Third-party (TF GPU A100)
```

- Golden 和 Third-party 均使用 TensorFlow 原生算子
- `seq_len_max < T` 时，三方均在比对前将 `t >= seq_len_max` 区域置零
- TF `BlockLSTMV2` 没有 `forget_bias` 参数（固定 0.0）

### 3.3 精度标准

cross_check L1 级别：

| 指标 | 阈值 | 说明 |
|------|------|------|
| mare | ≤ 5.0 | 最大绝对相对误差比 |
| mere | ≤ 1.5 | 平均相对误差比 |
| rmse | ≤ 1.5 | 均方根误差比 |
| small_value | 2⁻¹⁴ ≈ 6.1e-5 | 小值判定阈值 |
| small_value_atol | 2⁻³⁰ ≈ 9.3e-10 | 小值绝对容差 |
| small_err_ratio | ≤ 2.0 | 小值误差计数比 |

---

## 4. 实现方案

### 4.1 文件组织

#### 前向

| 文件 | 职责 |
|------|------|
| `op_host/block_lstm_def.cpp` | OpDef 注册 + InferShape + InferDataType |
| `op_host/block_lstm_tiling.cpp` | TilingFunc（容量判定 + 切分 + workspace 规划） |
| `op_host/proj_budget.h` | 片上容量预算（g++ 可编译，无 AscendC 依赖） |
| `op_kernel/arch35/block_lstm.cpp` | Kernel entry（MIX_AIC_1_2） |
| `op_kernel/arch35/block_lstm_tiling.h` | TilingData 结构体 |
| `op_kernel/arch35/fwd_loop_impl.h` | 持久递归（Phase B） |
| `op_kernel/arch35/proj_impl.h` | 输入投影（Phase A） |
| `op_kernel/arch35/cube_helper.h` | Cube 侧数据搬运与 Mmad |
| `op_kernel/arch35/vec_helper.h` | Vector 侧 gate 激活与 scatter |
| `op_kernel/arch35/sync_helper.h` | AIC↔AIV 跨核同步 |
| `op_kernel/arch35/onchip_budget.h` | 片上容量常量（L1/L0A/L0B/L0C/UB） |
| `op_kernel/arch35/fwd_layout.h` | UB/L1 布局计算 |
| `op_api/aclnn_block_lstm.cpp` | ACLNN 两段式接口实现 |
| `op_api/aclnn_block_lstm.h` | ACLNN 接口声明 |
| `op_api/block_lstm.cpp` | BaseOp 编排 |
| `op_api/block_lstm.h` | BaseOp 声明 |

#### 反向

| 文件 | 职责 |
|------|------|
| `op_host/block_lstm_grad_def.cpp` | OpDef 注册 + InferShape |
| `op_host/block_lstm_grad_tiling.cpp` | TilingFunc |
| `op_host/grad_budget.h` | 反向片上容量预算 |
| `op_kernel/arch35/block_lstm_grad.cpp` | Kernel entry |
| `op_kernel/arch35/block_lstm_grad_tiling.h` | TilingData 结构体 |
| `op_kernel/arch35/blstm_grad_impl.h` | 三阶段实现 + 确定性 reduction |
| `op_kernel/arch35/blstm_grad_layout.h` | UB/L1 布局计算 |
| `op_api/aclnn_block_lstm_grad.cpp` | ACLNN 两段式接口实现 |
| `op_api/aclnn_block_lstm_grad.h` | ACLNN 接口声明 |

#### 共享文件

反向算子复用前向的 `cube_helper.h`、`vec_helper.h`、`sync_helper.h`、`onchip_budget.h`、`fwd_layout.h`、`proj_budget.h`。

### 4.2 ACLNN 接口

两段式 C ABI：

```
// 前向
aclnnStatus aclnnBlockLstmGetWorkspaceSize(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
    forgetBias, cellClip, usePeephole, gateOrder,
    iOut, csOut, fOut, oOut, ciOut, coOut, hOut,
    workspaceSize, executor);

aclnnStatus aclnnBlockLstm(workspace, workspaceSize, executor, stream);

// 反向
aclnnStatus aclnnBlockLstmGradGetWorkspaceSize(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
    i, cs, f, o, ci, co, h, csGrad, hGrad,
    usePeephole, gateOrder,
    xGradOut, csPrevGradOut, hPrevGradOut, wGradOut,
    wciGradOut, wcfGradOut, wcoGradOut, bGradOut,
    workspaceSize, executor);

aclnnStatus aclnnBlockLstmGrad(workspace, workspaceSize, executor, stream);
```

### 4.3 Kernel 架构

#### 4.3.1 编译配置

```
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)
-DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2
```

#### 4.3.2 前向三阶段

| 阶段 | 计算 | 多核切分 | 关键设计 |
|------|------|---------|---------|
| A | `igates = x @ w[0:I] + b` | batch 行 | 自写 GEMM，K 按 gate 分块 |
| B | T 步持久递归 | batch 行 | `W_hh^T` 常驻 L1，h/c 常驻 UB，`h_t` 经 L0C→UB→L1 回灌不落 GM |
| C | 散开 7 个 TF 平面 | batch 行 | `seq<T` 尾部置零 |

#### 4.3.3 反向三阶段

| 阶段 | 计算 | 多核切分 | 关键设计 |
|------|------|---------|---------|
| A | 反向递归 → dG, dh/dcs carries, db UB 累加 | batch 行 | `W_hh` 常驻 L1，dc 常驻 UB |
| B | `dX = dG @ w[0:I]^T` | batch 行 | 逐行独立，无跨 cluster |
| C | `dW += xh^T @ dG` + db/peephole 落盘 | batch 行 + SyncAll | per-AIV workspace partial → 确定性求和 |

#### 4.3.4 AIC↔AIV 同步

| 方向 | API | Pipe | 语义 |
|------|-----|------|------|
| AIC→AIV | `CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_C2V=8)` | FIX | cube drain 完成通知 AIV |
| AIV→AIC | `CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C=9)` | MTE3 | AIV feedback 完成通知 cube（barrier，两 AIV 都 set，cube consume 一次） |

#### 4.3.5 多核切分

- **切分轴**：batch 行（`mBlk = PickRowsPerBlock(B, 32)`，必须整除 B）
- **blockDim** = B / mBlk，最大 32 cluster
- 递归逐行独立 → 时间步循环内无跨 cluster barrier
- 反向 Phase C 的跨 cluster 归约通过 `SyncAll<true>()` + workspace partial 实现

### 4.4 容量约束

| 资源 | 容量 | 约束来源 |
|------|------|---------|
| L1 | 512 KB | `W_hh` 常驻 + A/B tile |
| L0A | 64 KB | 单门 `[H,H]` fp32 tile：`H*H*4 ≤ 64KB` → H ≤ 128 |
| L0B | 64 KB | 同上 |
| L0C | 256 KB | Mmad 累加器 |
| UB | 248 KB/AIV | dh/dc/cprev/gates/temp + db accumulator |

**支持范围**：
- H ∈ {8, 16, 32, 48, 64, 128}（H % 8 == 0）
- H > 128 由 TilingFunc 返回 `GRAPH_FAILED` 拒绝（片上容量不足）

### 4.5 Workspace 布局

#### 前向

| 偏移 | 用途 | 大小 |
|------|------|------|
| offIgates | 输入投影结果 | T × B × 4H |
| offHAll | h 历史（slot 0 = h_prev） | (T+1) × B × H |
| offCAll | cs 历史（slot 0 = cs_prev） | (T+1) × B × H |
| offStore | 激活后门值 | T × B × 4H |

#### 反向

| 偏移 | 用途 | 大小 |
|------|------|------|
| offDg | dG 逐时间步 | T × B × 4H |
| offXhT | xh 转置（per-cluster） | blockDim × (I+H) × T×mBlk |
| offWPar | w_grad partial（per-cluster） | blockDim × (I+H) × 4H |
| offBPar | b_grad partial（per-AIV） | blockDim×2 × 4H |
| offPeepPar | peephole grad partial（per-AIV） | blockDim×2 × 3H |

---

## 5. 测试用例设计

### 5.1 用例总览

| 算子 | 用例数 | PASS | FAIL | 通过率 |
|------|--------|------|------|--------|
| 前向 BlockLSTM | 74 | 74 | 0 | 100% |
| 反向 BlockLSTMGrad | 64 | 64 | 0 | 100% |
| **合计** | **138** | **138** | **0** | **100%** |

### 5.2 维度覆盖

| 维度 | 取值 | 数量 |
|------|------|------|
| T (时间步) | 1, 2, 4, 5, 8, 16, 24, 32 | 8 |
| B (batch) | 1, 4, 8, 16, 32, 64 | 6 |
| H (hidden) | 8, 16, 32, 48, 64, 128 | 6 |
| I (input) | 8, 16, 32, 64 | 4 |
| gate_order | icfo (V1), ifco (V2) | 2 |
| use_peephole | false, true | 2 |
| forget_bias | 0.0, 1.0, 5.0, 10.0 | 4 |
| cell_clip | 0.0, 0.1, 0.5, 3.0, 5.0, 10.0 | 6 |
| seq_len_max < T | false, true | 2 |

### 5.3 形状矩阵

16 种 T×B×I×H 组合，V1/V2 完全对称：

| T | B | I | H | 特征 |
|---|---|---|---|------|
| 1 | 8 | 16 | 64 | T=1 极端短序列 |
| 2 | 4 | 8 | 8 | 最小可用形状 |
| 4 | 8 | 8 | 8 | H=8 最小 hidden |
| 4 | 8 | 16 | 16 | H=16 |
| 4 | 8 | 16 | 32 | 基准形状 |
| 4 | 8 | 64 | 16 | I≠H 非对称 |
| 4 | 8 | 64 | 128 | I≠H 大输入 |
| 4 | 32 | 16 | 32 | B=32 大 batch |
| 4 | 64 | 16 | 32 | B=64 最大 cluster 数 |
| 5 | 1 | 16 | 32 | B=1 单 cluster |
| 8 | 4 | 32 | 48 | H=48 非 2 幂 |
| 8 | 8 | 64 | 128 | 大形状 |
| 8 | 16 | 32 | 64 | 中等形状 |
| 16 | 4 | 32 | 64 | T=16 长序列 |
| 24 | 4 | 16 | 32 | T=24 非 2 幂 |
| 32 | 4 | 16 | 32 | T=32 超长序列 |

### 5.4 V1/V2 × Peephole 对称性

| 变体 | peephole | 前向 | 反向 |
|------|----------|------|------|
| V2 (ifco) | false | 21 | 19 |
| V2 (ifco) | true | 14 | 13 |
| V1 (icfo) | false | 21 | 17 |
| V1 (icfo) | true | 19 | 15 |

### 5.5 边界用例

| 类别 | 用例 | 覆盖目的 |
|------|------|---------|
| T=1 | v2_t1, v1_t1, peep_t1 | 单步序列，无递归依赖 |
| B=1 | v2_b1, v1_b1, peep_b1 | 单 cluster，无跨 cluster 归约 |
| H=8 | v2_h8, v1_h8, peep_h8 | 最小 hidden（C0 对齐边界） |
| H=48 | v2_h48, v1_h48, peep_h48 | 非 2 幂 hidden |
| B=64 | v2_xlarge_b, v1_xlarge_b, peep_xlarge_b | 32 cluster，SyncAll 极限 |
| T=32 | v2_t32, v1_t32, peep_t32 | 超长序列 |
| I≠H | v2_ineq_h, v1_ineq_h, peep_ineq_h | 非对称输入/隐藏维度 |
| seq<T | seq_lt 系列 | 变长序列尾部置零 |
| cell_clip 边界 | clip_tiny(0.1), clip_small(0.5), clip(5.0), clip_large(10.0) | 裁剪阈值极端值 |
| forget_bias 边界 | fb_huge(10.0), fb_large(5.0) | forget bias 极端值 |
| peephole + clip | peep_clip, peep_clip_tiny | peephole + cell_clip 组合 |
| peephole + 属性边界 | peep_nofb, peep_nocc, peep_nofb_nocc | V1 peephole × forget_bias/cell_clip 全组合 |

### 5.6 测试方法

**cross_check 三方对比**：

1. TTK 生成随机输入（范围 [-1, 1]）
2. NPU 执行 `aclnnBlockLstm[Grad]` 获取输出
3. TF CPU 执行 `tf.raw_ops.BlockLSTM[V2]` / `BlockLSTMGrad[V2]` 获取 golden
4. TF GPU (A100) 执行同接口获取 third_party
5. `pre_compare`：三方均在 `t >= seq_len_max` 区域置零
6. 逐 output 按 cross_check L1 指标比对

**Golden/third_party 函数内联在 spec 文件中**（TTK spec loader 不支持跨文件 import）。

---

## 6. 已知限制

| 限制 | 原因 | 影响 |
|------|------|------|
| H ≤ 128 | L0B 64KB 约束：单门 `[H,H]` fp32 tile = `H²×4` | H=256 等大 hidden shape 被 TilingFunc 拒绝 |
| H % 8 == 0 | C0 对齐（fp32 C0 = 8 elements） | H=7 等非对齐 shape 被拒绝 |
| B % mBlk == 0 | batch 行必须整除切分 | 部分非标准 B 值被拒绝 |
| TF 图映射插件未实现 | RNN 范式 SKILL 标注为可选 | `tf.raw_ops.BlockLSTM` 不会自动路由到本算子；需通过 ACLNN API 显式调用 |
| 性能未测 | 当前聚焦精度验证 | 无性能数据 |

---

## 7. 交付物清单

| 交付项 | 前向 | 反向 | 状态 |
|--------|------|------|------|
| OpDef (与 TF 逐字一致) | ✅ | ✅ | 完成 |
| InferShape / InferDataType | ✅ | ✅ | 完成 |
| TilingFunc (含容量判定与拒绝) | ✅ | ✅ | 完成 |
| Kernel (arch35, MIX_AIC_1_2) | ✅ | ✅ | 完成 |
| ACLNN 两段式 C ABI | ✅ | ✅ | 完成 |
| cross_check 精度验证 | ✅ 74/74 | ✅ 64/64 | 100% PASS |
| GEIR通路 | ⬜ | ⬜ | 可选，未实现 |
| TF-Plugin通路 | ⬜ | ⬜ | 可选，未实现 |
| 性能测试 | ⬜ | ⬜ | 未测 |
