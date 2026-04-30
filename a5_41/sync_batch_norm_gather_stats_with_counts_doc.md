# SyncBatchNormGatherStatsWithCounts 算子文档

## 一、算子功能

本算子用于**分布式同步批归一化（SyncBatchNorm）**中的统计量聚合阶段。在多卡分布式训练中，每张卡（设备）各自计算出本地的均值、方差倒数和数据数量后，需要将这些局部统计量汇总为**全局统计量**，并更新运行时方差（running variance）。

简单来说：**将多个设备的局部均值/方差按数据量加权，合并为全局均值和全局方差，同时用指数移动平均（EMA）更新 running variance。**

---

## 二、输入输出

### 输入

| 参数 | 类型 | 说明 |
|------|------|------|
| `mean_all` | Tensor (float16/float32/bfloat16) | 各设备的本地均值，shape 为 `(N, C)`，沿 axis=0 为设备维度 |
| `invert_std_all` | Tensor (float16/float32/bfloat16) | 各设备的本地标准差倒数（1/σ），shape 同上 |
| `count_all` | Tensor (float16/float32/bfloat16) | 各设备的数据数量，shape 同上 |
| `mean_broadcast` | Tensor (float16/float32/bfloat16) | 全局均值（已广播到各设备维度），shape 同上 |
| `count_sum` | Tensor (float16/float32/bfloat16) | 所有设备数据数量之和（标量或广播 shape） |
| `running_var` | Tensor (float16/float32/bfloat16) | 当前运行时方差 |
| `momentum` | float | EMA 动量系数，默认 0.01 |
| `epsilon` | float | 防零微小量，默认 0.00001 |

### 输出

| 参数 | 类型 | 说明 |
|------|------|------|
| `invert_std` | Tensor | 全局标准差的倒数，用于后续归一化 |
| `running_var_update` | Tensor | 更新后的运行时方差 |

---

## 三、计算公式

### 符号定义

| 符号 | 含义 |
|------|------|
| μᵢ | 第 i 个设备的本地均值 |
| 1/σᵢ | 第 i 个设备的标准差倒数 |
| nᵢ | 第 i 个设备的数据数量 |
| μ_global | 全局均值 |
| N | 全局数据总数，N = Σnᵢ |
| ε | epsilon 防零参数 |
| m | momentum 动量系数 |

### 步骤 1：恢复各设备方差

```
σᵢ² = (1 / (1/σᵢ))² = (σᵢ)²
```

代码中：
```python
var_all = 1 / invert_std_all          # 恢复标准差
var_all_square = var_all²              # 标准差的平方 = 方差
var_all_square_ε = var_all_square - ε  # 减去之前加的 ε，得到原始方差
```

> **注意**：输入的 `invert_std_all` 对应的是 `1/sqrt(σ²_local + ε)`，所以需要先减去 ε 恢复真实方差。

### 步骤 2：计算全局方差（并行方差公式）

利用**并行方差合并公式**：

```
Var_global = Σᵢ [nᵢ × (σᵢ² + (μᵢ - μ_global)²)] / N
```

展开：

```
diff_i = μᵢ - μ_global                          # 均值偏差
weighted_var_i = (σᵢ² + diff_i²) × nᵢ           # 加权方差
Var_global = Σᵢ weighted_var_i / N               # 全局方差
```

代码对应：
```python
mean_sub = mean_all - mean_broadcast         # μᵢ - μ_global
mean_var = mean_sub²                          # (μᵢ - μ_global)²
mean_var_sum = var_all_square_ε + mean_var    # σᵢ² + (μᵢ - μ_global)²
mean_var_count = mean_var_sum × count_all     # 乘以 nᵢ
var_sum = reduce_sum(mean_var_count, axis=0)  # 沿设备维度求和
var_sum_count = var_sum / count_sum           # 除以 N
```

### 步骤 3：计算全局标准差倒数（输出 1）

```
invert_std = 1 / sqrt(Var_global + ε)
```

代码对应：
```python
var_sum_count_ε = var_sum_count + ε
var_sqrt = sqrt(var_sum_count_ε)
invert_std = 1 / var_sqrt
```

### 步骤 4：计算无偏方差估计

```
unbiased_var = Σᵢ [nᵢ × (σᵢ² + (μᵢ - μ_global)²)] / (N - 1)
```

代码对应：
```python
count_sum_one = count_sum - 1     # N - 1（Bessel 校正）
unbiased_var = var_sum / (N - 1)  # 无偏估计
```

### 步骤 5：更新运行时方差（输出 2）

使用指数移动平均（EMA）更新：

```
running_var_new = (1 - m) × running_var_old + m × unbiased_var
```

代码对应：
```python
running_var_tmp = running_var × (1 - momentum)
running_var_update_tmp = unbiased_var × momentum
running_var_update = running_var_tmp + running_var_update_tmp
```

---

## 四、完整公式总结

### 输出 1：全局标准差倒数

$$
\text{invert\_std} = \frac{1}{\sqrt{\displaystyle\sum_{i=1}^{K} \frac{n_i \cdot \left(\sigma_i^2 + (\mu_i - \mu_{\text{global}})^2\right)}{N} + \varepsilon}}
$$

其中 $K$ 为设备数，$N = \sum n_i$。

### 输出 2：更新后的运行时方差

$$
\text{running\_var}_{\text{new}} = (1 - m) \cdot \text{running\_var}_{\text{old}} + m \cdot \frac{\displaystyle\sum_{i=1}^{K} n_i \cdot \left(\sigma_i^2 + (\mu_i - \mu_{\text{global}})^2\right)}{N - 1}
$$

---

## 五、数据类型支持

支持 float16、float32、bfloat16 输入。内部计算会根据硬件平台能力自动选择最优计算精度（float32 或 float16）。

## 六、使用场景

本算子是 **SyncBatchNorm** 的子步骤，用于分布式训练中跨设备同步 BN 统计量。典型流程：

1. 各设备计算本地 `mean`、`var`（转为 invert_std）、`count`
2. 通过集合通信（AllGather）收集所有设备的统计量
3. 计算全局均值并广播 → 作为 `mean_broadcast` 输入
4. **本算子**：根据收集到的统计量计算全局方差和更新 running_var
5. 用全局均值和全局标准差完成归一化

