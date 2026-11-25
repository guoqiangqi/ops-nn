# DynamicGRUV2HiddenV2 设计说明

> 目标平台：Atlas A2/A3（`arch22`，DAV_2201，单核 UB 192KB，AIC=24 / AIV=48）
> 算子：`DynamicGruV2HiddenV2`（legacy `DynamicGRUV2Hidden` 的开源 AscendC 实现，新增 FLOAT32 hidden 通路）
> 公共 aclnn 接口：`aclnnDynamicGRUV2HiddenV2`

## 1. 算子分类

属于「MatMul + 逐元素门控」的混合型：每个时间步做一次 `[B, H] × [H, 3H]` 的小矩阵乘，再做 sigmoid/tanh 与
`h = n + z*(h_prev - n)` 的逐元素更新。计算密度低、访存密集，时间维（T）严格串行，**并行维度只有 batch**。

## 2. 多核切分策略

- 切分维度：**batch（B）**。`T` 存在步间数据依赖（`h_t` 依赖 `h_{t-1}`），不可并行。
- 每个 AI Core 处理 `rowsPerCore = ceil(B / L)` 行，`L = min(B, AIV_num)`（910_93 上 AIV=48）。
- 核数：`L` 个 AIV block；kernel 类型 `KERNEL_TYPE_AIV_ONLY`，`SetBlockDim(usedCoreNum)`。
- 负载均衡：只有最后一个 block 出现尾块（`curRows = B - rowStart`）。
- tiling key：单 kernel、无 key 分支，固定 `0`（与编译产物 `..._0` 一致）。

## 3. UB 切分策略

设 `H` 为 hidden，`HP = AlignUp(H, 8)`（fp32 32B 对齐）。每个 block 的 tile 行数 `tr = tileRows`：

| Buffer | 元素数 | 字节 |
|---|---|---|
| xw（3 门输入门控） | `tr * 3 * HP` | `tr*3*HP*4` |
| gates（hidden 贡献） | `tr * 3 * HP` | 同上 |
| tmp / nTmp | `tr * 3 * HP` / `tr * HP` | 同上 / `tr*HP*4` |
| h0 / h1（double buffer） | `2 * tr * HP` | `2*tr*HP*4` |
| r / z / n / hn | `4 * tr * HP` | `4*tr*HP*4` |
| wRow / bias | `3*HP` each | `6*HP*4` |
| halfTmp（fp16 cast 中转） | `AlignUp(3H,16)` | 2B/elem |

`tr` 由 UB 预算反解：

```
perRowBytes = (3*3*HP + 7*HP) * 4                      // xw/gates/tmp + h0/h1/r/z/n/mask/nTmp
fixedBytes  = 2*3*HP*4 + AlignUp(3*HP, 16) * 2          // wRow/bias + halfTmp
budget      = UB - UB_RESERVE - fixedBytes
tr          = min(rowsPerCore, budget / perRowBytes)    // budget<=0 或 tr<1 时报错
chunks      = ceil(rowsPerCore / tr)
```

当前实现 UB 占用约 1.6KB（H=8, tr=1），H=128 时约 20KB，远低于 192KB。

## 4. 乘加实现路径

| 路径 | 机制 | 状态 |
|---|---|---|
| A. 向量模拟 | 逐 `k` 用 `Muls`+`Add` 累加，`h` 从 UB 标量读取 | **当前交付实现**。纯 AIV、结构简单，小 shape 精确到 1e-7 |
| B. KFC Matmul | `matmul::Matmul`：A=h(rows×H) in GM，B=W(H×3H) in GM，C=gates(rows×3H) fp32 in GM | 已按 `rnn/gru` 结构 fork 验证，workspace / block 映射两轮未收敛（cube 输出不可见），已回退；代码归档在仓外，作为后续大 shape 的优化方向 |

选择 A 的原因：本算子每个时间步只有一次小矩阵乘，且 step 间有 `SyncAll` 级串行，cube 收益有限；先把 FP32
语义与接口闭环，再按需替换为 cube 路径。

## 5. 同步设计（关键正确性点）

时间步内的流水：
`MTE2(xw/weight/init) -> V(门控/激活/状态更新) -> MTE3(输出) -> 下一步`。

所有复用同一 UB buffer 的跨 pipe 依赖都必须显式建 flag，顺序为：

| 依赖 | 场景 | 同步 |
|---|---|---|
| MTE2 → V | `xw_` / `wRow_` / `bias_` / `h0_` 刚搬入即参与向量计算 | `SyncM2toV()` |
| MTE2 → S | 首步 `h0_` 由 DMA 搬入后被 `GetValue` 标量读取 | `SyncM2toS()` |
| V → S | 上一步 `curH` 由向量写、下一步标量读 `prevH` | `SyncVtoS()` |
| V → MTE3 | 向量算完后写出 GM | `SyncVtoM3()` |
| MTE3 → V | 下一时间步覆盖被 MTE3 读过的 buffer | `SyncM3toV()` |
| **V → MTE2** | **k 循环复用 `wRow_`、每步复用 `xw_`、每个 tile 复用 `h0_`** | **`SyncVtoM2()`** |

`V→MTE2` 是最容易漏的一条：`LoadWeightRow(k)` 每个 k 都用 MTE2 覆盖 `wRow_`，而上一个 k 的 `Muls` 可能仍在读
同一 buffer；缺这条同步时 DMA 会静默覆盖，表现为「部分 k 的权重读到 0」，即 `H` 非 8 对齐、`H≥128`、`B≥32`
时出现 0.1~1.0 量级误差且结果不可复现（已实测：同一输入多次运行输出不同）。

## 6. 分支覆盖与验证状态

设备端（910C，`ascend910_93`）与 CPU float64 参考实现对比，9 个用例全部通过（阈值 5e-3，实测 ≤ 3e-7）：

| 分支 | 处理 | 状态 |
|---|---|---|
| FP32 基础（bias + init + training） | 完整门控输出 | ✅ y 6.6e-8 |
| FP16 隐层通路（weight/bias/init/输出 FP16） | FP32 中间精度，结果舍回 FP16 | ✅ 4 组用例 ≤2.5e-4（fp16 量化误差内） |
| 无 bias / 无 init | 缺省全零 | ✅ 9.7e-8 |
| `gate_order=rzh` | xw/weight/bias 三处同序 | ✅ 1.1e-7 |
| `direction=REDIRECTIONAL` | 逆序计算、写回原时间槽 | ✅ 1.0e-7 |
| `seq_length` int32 长度表 | `t >= len[b]` 冻结隐状态 | ✅ 1.2e-7 |
| `seq_length` fp16 逐元素掩码 | `h = prev + (h_new - prev) * mask` | ✅ 8.4e-8 |
| seq_length 形态 × 计算 dtype | 4 种实例组合（FP32/FP16 × INT32/FLOAT16） | ✅ 全部覆盖 |
| 多 tile（B=40，`tileChunks>1`） | 多核 + 分块 | ✅ 9.6e-8 |
| `H=13`（非 8 对齐） | padding 到 `HP=16` | ✅ 1.4e-7 |
| `H=128` 大 hidden | tileRows/chunks 变化 | ✅ 2.3e-7 |

## 7. 后续工作

1. 用 KFC Matmul（路径 B）替换向量路径，消除 `GetValue` 标量读与 k 循环的 MTE2 反复搬运；重点是 workspace 尺寸 =
   `mCoreLoop*nCoreLoop*singleCoreM*singleCoreN`、双向 `DataCacheCleanAndInvalid`、`SetBlockDim` = AIC 数。
2. 评估 `H` 很大时的 tiling（当前 `tileRows` 只按 UB 预算取，未按 L2/带宽调优）。

## 8. 接口契约

- 输入：`x_weight_input (T,B,3H) FP32`、`weight_hidden (H,3H) FP32/FLOAT16`；可选 `bias_hidden (3H,)`、
  `seq_length (B,) INT32 或 (T,B,H) FLOAT16`、`init_h (1,B,H) 或 (B,H)`。
- 输出：`y`、`output_h`、`update`、`reset`、`new`、`hidden_new`，均为 `(T,B,H)`，dtype 与 `weight_hidden` 一致。
- 实例：op def 声明 4 种组合——FLOAT32/FLOAT16 计算 × INT32/FLOAT16 seq_length。
- 属性：`direction`、`cell_depth=1`、`keep_prob=1.0`、`cell_clip=-1.0`、`num_proj=0`、`time_major=true`、
  `activation="tanh"`、`gate_order ∈ {zrh,rzh}`、`reset_after=true`、`is_training`。
- `direction=BIDIRECTIONAL` 不支持，由调用方拆成 `UNIDIRECTIONAL` + `REDIRECTIONAL` 两次调用。
