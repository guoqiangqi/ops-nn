# DynamicGRUV2HiddenV2设计说明

> 目标平台：Atlas A2/A3（`arch22`，DAV_2201，单核UB 192KB，AIC=24 / AIV=48）
> 算子：`DynamicGruV2HiddenV2`（legacy`DynamicGRUV2Hidden`的开源AscendC实现，新增FLOAT32 hidden通路）
> 公共aclnn接口：`aclnnDynamicGRUV2HiddenV2`

## 1. 算子分类

属于「MatMul + 逐元素门控」的混合型：每个时间步做一次`[B, H] × [H, 3H]`的小矩阵乘，再做sigmoid/tanh与
`h = n + z*(h_prev - n)`的逐元素更新。计算密度低、访存密集，时间维（T）严格串行，**并行维度只有batch**。

## 2. 多核切分策略

- 切分维度：**batch（B）**。`T`存在步间数据依赖（`h_t`依赖`h_{t-1}`），不可并行。
- 每个AI Core处理`rowsPerCore = ceil(B / L)`行，`L = min(B, AIV_num)`（910_93上AIV=48）。
- 核数：`L`个AIV block；kernel类型`KERNEL_TYPE_AIV_ONLY`，`SetBlockDim(usedCoreNum)`。
- 负载均衡：只有最后一个block出现尾块（`curRows = B - rowStart`）。
- tiling key：单kernel、无key分支，固定`0`（与编译产物`..._0`一致）。

## 3. UB切分策略

设`H`为hidden，`HP = AlignUp(H, 8)`（fp32 32B对齐）。每个block的tile行数`tr = tileRows`：

| Buffer | 元素数 | 字节 |
|---|---|---|
| xw（3门输入门控） | `tr * 3 * HP` | `tr*3*HP*4` |
| gates（hidden贡献） | `tr * 3 * HP` | 同上 |
| tmp / nTmp | `tr * 3 * HP` / `tr * HP` | 同上 / `tr*HP*4` |
| h0 / h1（double buffer） | `2 * tr * HP` | `2*tr*HP*4` |
| r / z / n / hn | `4 * tr * HP` | `4*tr*HP*4` |
| wRow / bias | `3*HP`each | `6*HP*4` |
| halfTmp（fp16 cast中转） | `AlignUp(3H,16)` | 2B/elem |

`tr`由UB预算反解：

```
perRowBytes = (3*3*HP + 7*HP) * 4                      // xw/gates/tmp + h0/h1/r/z/n/mask/nTmp
fixedBytes  = 2*3*HP*4 + AlignUp(3*HP, 16) * 2          // wRow/bias + halfTmp
budget      = UB - UB_RESERVE - fixedBytes
tr          = min(rowsPerCore, budget / perRowBytes)    // budget<=0 或 tr<1 时报错
chunks      = ceil(rowsPerCore / tr)
```

当前实现UB占用约1.6KB（H=8, tr=1），H=128时约20KB，远低于192KB。

## 4. 乘加实现路径

| 路径 | 机制 | 状态 |
|---|---|---|
| A. 向量模拟 | 逐`k`用`Muls`+`Add`累加，`h`从UB标量读取 | **当前交付实现**。纯AIV、结构简单，小shape精确到1e-7 |
| B. KFC Matmul | `matmul::Matmul`：A=h(rows×H) in GM，B=W(H×3H) in GM，C=gates(rows×3H) fp32 in GM | 已按`rnn/gru`结构fork验证，workspace / block映射两轮未收敛（cube输出不可见），已回退；代码归档在仓外，作为后续大shape的优化方向 |

选择A的原因：本算子每个时间步只有一次小矩阵乘，且step间有`SyncAll`级串行，cube收益有限；先把FP32
语义与接口闭环，再按需替换为cube路径。

## 5. 同步设计（关键正确性点）

时间步内的流水：
`MTE2(xw/weight/init) -> V(门控/激活/状态更新) -> MTE3(输出) -> 下一步`。

所有复用同一UB buffer的跨pipe依赖都必须显式建flag，顺序为：

| 依赖 | 场景 | 同步 |
|---|---|---|
| MTE2 → V | `xw_` / `wRow_` / `bias_` / `h0_`刚搬入即参与向量计算 | `SyncM2toV()` |
| MTE2 → S | 首步`h0_`由DMA搬入后被`GetValue`标量读取 | `SyncM2toS()` |
| V → S | 上一步`curH`由向量写、下一步标量读`prevH` | `SyncVtoS()` |
| V → MTE3 | 向量算完后写出GM | `SyncVtoM3()` |
| MTE3 → V | 下一时间步覆盖被MTE3读过的buffer | `SyncM3toV()` |
| **V → MTE2** | **k循环复用`wRow_`、每步复用`xw_`、每个tile复用`h0_`** | **`SyncVtoM2()`** |

`V→MTE2`是最容易漏的一条：`LoadWeightRow(k)`每个k都用MTE2覆盖`wRow_`，而上一个k的`Muls`可能仍在读
同一buffer；缺这条同步时DMA会静默覆盖，表现为「部分k的权重读到0」，即`H`非8对齐、`H≥128`、`B≥32`
时出现0.1~1.0量级误差且结果不可复现（已实测：同一输入多次运行输出不同）。

## 6. 分支覆盖与验证状态

设备端（910C，`ascend910_93`）与CPU float64参考实现对比，9个用例全部通过（阈值5e-3，实测 ≤ 3e-7）：

| 分支 | 处理 | 状态 |
|---|---|---|
| FP32基础（bias + init + training） | 完整门控输出 | ✅ y 6.6e-8 |
| FP16隐层通路（weight/bias/init/输出FP16） | FP32中间精度，结果舍回FP16 | ✅ 4组用例 ≤2.5e-4（fp16量化误差内） |
| 无bias / 无init | 缺省全零 | ✅ 9.7e-8 |
| `gate_order=rzh` | xw/weight/bias三处同序 | ✅ 1.1e-7 |
| `direction=REDIRECTIONAL` | 逆序计算、写回原时间槽 | ✅ 1.0e-7 |
| `seq_length`int32长度表 | `t >= len[b]`冻结隐状态 | ✅ 1.2e-7 |
| `seq_length`fp16逐元素掩码 | `h = prev + (h_new - prev) * mask` | ✅ 8.4e-8 |
| seq_length形态 × 计算dtype | 4种实例组合（FP32/FP16 × INT32/FLOAT16） | ✅ 全部覆盖 |
| 多tile（B=40，`tileChunks>1`） | 多核 + 分块 | ✅ 9.6e-8 |
| `H=13`（非8对齐） | padding到`HP=16` | ✅ 1.4e-7 |
| `H=128`大hidden | tileRows/chunks变化 | ✅ 2.3e-7 |

## 7. 后续工作

1. 用KFC Matmul（路径B）替换向量路径，消除`GetValue`标量读与k循环的MTE2反复搬运；重点是workspace尺寸 =
   `mCoreLoop*nCoreLoop*singleCoreM*singleCoreN`、双向`DataCacheCleanAndInvalid`、`SetBlockDim` = AIC数。
2. 评估`H`很大时的tiling（当前`tileRows`只按UB预算取，未按L2/带宽调优）。

## 8. 接口契约

- 输入：`x_weight_input (T,B,3H) FP32`、`weight_hidden (H,3H) FP32/FLOAT16`；可选`bias_hidden (3H,)`、
  `seq_length (B,) INT32 或 (T,B,H) FLOAT16`、`init_h (1,B,H) 或 (B,H)`。
- 输出：`y`、`output_h`、`update`、`reset`、`new`、`hidden_new`，均为`(T,B,H)`，dtype与`weight_hidden`一致。
- 实例：op def声明4种组合——FLOAT32/FLOAT16计算 × INT32/FLOAT16 seq_length。
- 属性：`direction`、`cell_depth=1`、`keep_prob=1.0`、`cell_clip=-1.0`、`num_proj=0`、`time_major=true`、
  `activation="tanh"`、`gate_order ∈ {zrh,rzh}`、`reset_after=true`、`is_training`。
- `direction=BIDIRECTIONAL`不支持，由调用方拆成`UNIDIRECTIONAL` + `REDIRECTIONAL`两次调用。
