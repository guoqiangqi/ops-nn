---
name: "overflow-risk-analyzer"
description: "Analyze NPU/DSA operator kernel code for integer overflow risks. Invoke when user asks to check '溢出风险', 'overflow risk', 'integer overflow', or similar for C++ operator/accelerator code."
---

# Overflow Risk Analyzer

分析 NPU/DSA 算子（operator kernel）C++ 代码中的整数溢出风险。

## 分析流程

### 第一步：了解目录结构

使用 `LS` 工具扫描目标目录，识别：
- `op_kernel/` — 设备侧 kernel 实现（核心分析对象）
- `op_host/op_tiling/` — 主机侧 tiling 配置
- 区分不同架构路径（如 `arch22/` vs `arch35/`）
- 判断算子类型

### 第一步半：判断乘法操作数的实际可达范围

在深入代码前先建立数值上限心智模型：

1. **NPU 显存上限**：通常 64GB，FP16 下最多 ~3.2e10 个元素
2. **单个 tensor 约束**：`k * n`（weight 矩阵）受单 tensor 显存上限约束，两个维度不能同时极大
3. **跨 group 累加不受单 tensor 约束**：`groupNum * k * n` 涉及所有 group 的总 workspace，循环中的 `+= m * k` 累加同样不受单 tensor 约束
4. **Tiling→Kernel 收窄**：tiling 侧即使用 uint64_t 校验，kernel struct 中的 M/K/N 通常是 uint32_t，意味着 kernel 侧所有基于这些字段的乘法和累加都在 32 位域

### 第二步：定位核心计算文件

优先读取以下类型文件：
- 主 kernel 入口（`*.h` 中的 `Process()` 方法）
- `*_util.h` — 工具类，含 tiling 参数设置和缓冲区管理
- `*matmul.hpp` / `*quant_matmul.hpp` — 矩阵乘核心实现
- `*_tiling.h` — tiling 数据结构定义

### 第三步：系统化溢出检查

#### 3.1 核心溢出模式

**模式 A：int32_t 乘法链溢出后赋给 int64_t**

```cpp
// 错误：乘法链全为 int32_t，中间结果在 int32_t 域溢出后才转为 int64_t
int64_t result = a * b * c;  // a, b, c 都是 int32_t

// 正确：在乘法链开头显式转换为 int64_t
int64_t result = static_cast<int64_t>(a) * b * c;
```

**模式 B：跨循环累加溢出 — int32_t 累加器溢出**

```cpp
// 错误：uint64_t 的 offset 在循环中对每个 group 做 int32 域加法累加
uint64_t xBaseOffset = 0;
for (uint32_t i = 0; i < groupNum; ++i) {
    xBaseOffset += m * k;  // m,k 为 uint32_t, m*k 在 uint32 域计算, 再 += 仍在 uint32 域
}

// 正确：累加前确保操作数已提升
uint64_t xBaseOffset = 0;
for (uint32_t i = 0; i < groupNum; ++i) {
    xBaseOffset += static_cast<uint64_t>(m) * k;
}
```

**关键区分**：
- 单次 `a * b` 是否溢出取决于操作数类型 → 模式 A
- 循环 `+= a * b` 即使单次不溢出，多轮累加也可能溢出 → 模式 B
- 模式 B 更隐蔽：每次 `m * k` 单独看不大，但 128 轮累加后总量远超 uint32

#### 3.2 重点检查的代码位置

| 检查项 | 典型代码模式 | 风险判断 |
|--------|-------------|---------|
| 跨 group 累加偏移(kernel) | `xBaseOffset += m * k` (uint64+=uint32\*uint32) | m,k 为 uint32, 乘积+累加都在 32 位域 |
| 跨 group 累加偏移(kernel) | `yBaseOffset += m * n` (uint64+=uint32\*uint32) | 同上, 多轮累加放大量更大 |
| weight 偏移(kernel) | `wBaseOffset += k * n` (uint64+=uint32\*uint32) | k,n 均可达 INT32_MAX |
| tile 内偏移(kernel) | `uint64_t xOffset = mIdx * singleM * k` | 全 uint32 乘法链 |
| Ping-pong buffer 大小 | `gmPingpongSize = m0 * n * pValue` (int32=int32\*int32\*int32) | m0≥256, n>8M 时溢出 |
| token 总量 | `token_total = pValue * m0 * n` (int32) | pValue 来自 tiling, n 无显式上限 |
| Tiling workspace | `workspace = groupNum * k * n * sizeof(T)` (size_t=uint32\*uint32\*uint32) | 跨 group 乘积, 不受单 tensor 约束 |
| CopyGMToGM size | `copy_size` 参数类型 | 类型为 int32_t 且数据量可能超 2GB |
| Tiling→Kernel 类型收窄 | tiling 侧 uint64 → kernel struct 中 uint32 | 乘法在 kernel 侧退化为 32 位 |
| 缓冲区越界 | 固定大小数组 `buff[N]` + `for (i < rank_size)` 循环 | N 是否匹配 rank 上限

#### 3.3 缓冲区越界检查

- 固定大小数组（如 `buff[8]`）是否匹配实际 rank 数量上限
- `for (int i = 0; i < rank_size; i++)` 循环中 rank_size 上限是否超过数组容量
- `SUPPORT_RANK_SIZE` 等常量定义是否与数组大小一致

#### 3.4 Tiling→Kernel 类型收窄检查

tiling 侧常使用 `uint64_t` / `int64_t` 做 shape 分析和校验，但下发给 kernel 的 tiling 数据结构中 M/K/N 常被收窄为 `uint32_t` 或 `int32_t`。必须追踪这个收窄链：

1. 找到 kernel 侧 tiling struct 定义（如 `MatmulAlltoAllInfo`、`CoCTiling`、`MNConfig`）
2. 确认其中 M/K/N 字段的实际类型（通常为 `uint32_t`）
3. 回溯 tiling 侧如何填充这些字段 → 校验条件是否充分
4. 此类收窄本身不一定是 bug，但意味着 kernel 侧所有基于这些字段的乘法都在 32 位域

**需要区分**：
- tiling struct 中 `uint64_t mmResultLen` 之类的字段 → 如果赋值时用了 `a * b`（a,b 为 uint32_t），溢出仍会发生
- tiling struct 中 `uint32_t rankM` 是故意收窄（单 rank 值不会超 32 位），但 `rankM * rankN` 可能超 32 位

#### 3.5 交叉验证：对比不同架构路径

- 对比 `arch22/` 和 `arch35/` 中同类计算的处理方式
- 如果新架构使用了 `static_cast<uint64_t>` 显式转换而旧架构没有，通常旧架构有风险
- 不同架构可能有不同的 rank 上限、不同的 buff 数组大小、不同的通信模式，不能混用结论

#### 3.6 Tiling 侧上限校验追溯

对每个风险点涉及的变量（M/K/N、groupNum、pValue 等），**必须**追溯到 `op_host/op_tiling/` 侧的赋值路径，确认是否存在显式的上限校验：

1. 从 kernel 侧 tiling struct 字段 → 找到 tiling 侧对应的 `set_xxx()` 调用
2. 向上追溯到该值的来源（`GetDim()`, `GetAttrPointer()`, 计算赋值等）
3. 检查是否有 `OP_CHECK_IF(xxx > MAX_VAL)` 或类似的显式校验
4. 区分以下情况：
   - **有显式上限**：tiling 侧已校验，kernel 侧该值绝不超过上限 → 风险可降级
   - **无显式上限但有间接约束**：如受 64GB 显存约束 → 需说明间接约束条件
   - **无任何约束**：值可达 INT32_MAX → 风险保持原评级

**输出格式**：对每个风险点注明"tiling 侧校验情况"。

#### 3.7 触发条件具体化

对每个风险点，必须给出**具体的输入 shape 举例**说明在什么条件下溢出，而不是仅说"超过 2^31 时溢出"：

```
// 不好的写法：
"m * n > 2^31 时溢出"

// 好的写法：
"假设 FP16 输入，64GB 显存下，当 x.shape=[4, 65536, 8192]（M=65536, K=8192），
 weight.shape=[128, 8192, 65536]（N=65536, groupNum=128）时：
 m * n = 65536 * 65536 = 4,294,967,296 > UINT32_MAX(4,294,967,295)，溢出 1"
```

举例必须包含：
- 每个操作数的具体取值
- 该取值在当前硬件（64GB）下是否可达
- 溢出前后的对比（正确值 vs 溢出后值）

#### 3.8 显存硬件约束校准

分析完代码风险后，用 NPU 显存上限（通常 64GB）校准每个风险的实际可达性：

- **单 tensor 约束**: FP16 下单个 tensor 最多 ~3.2e10 元素。`k*n` 类乘积受此约束：单个 weight tensor 无法同时拥有极大的 k 和 n
- **跨 group 累加不受此约束**: `groupNum * k * n` 涉及所有 group 的总 workspace，无单 tensor 上限。`xBaseOffset` 等循环累加同样不受单 tensor 约束
- 如果一个乘法在 64GB 约束下乘积 < UINT32_MAX，则实际风险可降级；否则保持原评级

### 第四步：风险分级

分两级判断：先看代码模式是否存在问题，再用硬件约束校准实际风险。

| 等级 | 条件 |
|------|------|
| 🔴 高 | 典型模型参数即可触发，且会导致内存越界或数据损坏 |
| 🟡 中 | 需要极端参数组合，当前典型模型不会触发；或代码有风险模式但在 64GB 显存约束下实际无法达到触发阈值 |
| ✅ 安全 | 已使用显式类型转换，或数值范围严格受限 |

**硬件约束校准**: NPU 显存通常为 64GB。以 FP16 为例，单个 tensor 最多约 3.2e10 个元素。如果某个乘积（如 `k*n`）在单 expert 场景下受此约束无法超过 UINT32_MAX，则该风险从高降为中或低。但跨 expert/跨 group 的累加（如 `groupNum * k * n`、`m_total * n`）不受单 expert 显存量约束，即使 64GB 下仍可触发。


### 第五步：输出分析报告

对每个发现的风险点，需包含：
1. 文件路径和行号（使用可点击的链接格式 `[file](file:///path/to/file#L123-L130)`）
2. tiling 侧校验情况（op_host 中是否存在该变量的上限校验，校验条件是什么）
3. **具体触发举例**（给出可触发溢出的输入 shape，标注每个操作数的取值，说明该取值在 64GB 下是否可达，溢出前后的数值对比）
4. 后果（内存越界 / 数据损坏 / 计算错误）
5. 修复建议（具体的代码修改方案）

报告格式示例：

```
### 🔴 R1: UpdateMnConfig wBaseOffset 溢出

**tiling 侧校验**: ❌ 无显式上限。op_host/op_tiling/grouped_matmul_tiling.cpp:184 仅校验
单个 M/K/N ≤ INT_MAX/numInOneBlk，不校验 k*n 乘积。

**触发举例**: FP16 输入，64GB 显存。
  x.shape=[4, 7168, 7168] → M=7168, K=7168
  weight.shape=[128, 7168, 7168] → N=7168, groupNum=128
  → k*n = 7168*7168 = 51,380,224 (safe for this example)
  → 增大到 k=65536, n=65536:
     k*n = 4,294,967,296 > UINT32_MAX(4,294,967,295)
     溢出后 = 4,294,967,296 - 2^32 = 1，偏移 1 而非 4.3e9

**后果**: weight 偏移错误 → 读取错误的 weight 数据 → 结果数据损坏

**修复**: mnConfig.wBaseOffset += static_cast<uint64_t>(mnConfig.k) * mnConfig.n;
```

## 常见溢出场景速查表

| 变量类型 | 最大值 | 典型溢出场景 |
|---------|--------|------------|
| `int32_t` | 2,147,483,647 | `256 × 4 × 2,097,152 = 2,147,483,648` 刚好溢出 |
| `uint32_t` | 4,294,967,295 | `256 × 8 × 2,097,152 = 4,294,967,296` 刚好溢出 |
| `int64_t` | 9.22 × 10^18 | 在 NPU 场景几乎不会溢出 |

## 修复模式

```cpp
// 模式 1：乘法链起始位置加 static_cast<int64_t>
// Before:
int64_t gmOffsetA = layoutA.GetOffset(offsetA) + commIdx * L1TileShape::M * pValue * K;
// After:
int64_t gmOffsetA = layoutA.GetOffset(offsetA) + static_cast<int64_t>(commIdx) * L1TileShape::M * pValue * K;

// 模式 2：变量类型从 int32_t 改为 int64_t
// Before:
int32_t token_total = p_value * m0 * n;
// After:
int64_t token_total = static_cast<int64_t>(p_value) * m0 * n;

// 模式 3：循环累加前确保操作数已提升
// Before:
uint64_t xBaseOffset = 0;
for (...) { xBaseOffset += m * k; }
// After:
uint64_t xBaseOffset = 0;
for (...) { xBaseOffset += static_cast<uint64_t>(m) * k; }

// 模式 4：固定数组大小匹配最大 rank
// Before:
GM_ADDR buff[8];
// After:
GM_ADDR buff[MAX_RANK_NUM];  // 或至少 16
```