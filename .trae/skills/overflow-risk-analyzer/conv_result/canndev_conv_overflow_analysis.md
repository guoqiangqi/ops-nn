# Ascend C 代码检视报告：canndev 卷积算子整数溢出风险分析

## 检视类别
数值运算安全 — 整数溢出（AscendC 算子溢出模式）

## 检视范围
`/root/workspace/canndev/ops/built-in/op_tiling/` 下所有卷积正向代码（已排除 backward/backprop/transpose/deconv）

## 参考规范
- `01_numeric_operations.md` — C++安全编码规范 - 数值运算安全
- `02_ascendc_overflow_patterns.md` — AscendC算子溢出模式

---

## 风险点汇总

| # | 缩略标签 | 文件:行号 | 问题描述 | 严重级别 |
|---|---------|----------|---------|---------|
| 1 | `OVF-MUL` | `conv2d_fast_tiling.cc:442,446` | filter/fmap 原始大小 uint32 乘法链溢出（5因子/4因子） | 🔴 高 |
| 2 | `OVF-MUL` | `conv2d_fast_tiling.cc:603-633` | 分块维度成本计算 uint32 多因子乘法链溢出 | 🔴 高 |
| 3 | `OVF-MUL` | `conv2d_fast_tiling.cc:784-786,964,1118,1415` | L0/L1 缓冲区大小 uint32 乘法链溢出 | 🔴 高 |
| 4 | `OVF-MUL` | `cube/algorithm/calculator/conv3d_cycle_calculator.cc:548,584,588` | L0C 字节计算 int32 乘法链溢出 | 🔴 高 |
| 5 | `OVF-MUL` | `cube/algorithm/dw_cache_tiling_impl.cc:162-164` | L0A/L0B/L0C 缓冲区使用量 int32 溢出 | 🔴 高 |
| 6 | `OVF-MUL` | `conv2d_fast_tiling.cc:1060,2195,2485` | uint64 赋值但 uint32 乘法链先溢出 | 🟡 中 |
| 7 | `OVF-MUL` | `conv2d.cc:1796,1838,1858` | tilingPosM 计算 uint32→uint64 转换滞后 | 🟡 中 |
| 8 | `OVF-MUL` | `cube/util/cube_util.cc:164` | bl1_n = n_bl1 * n 中间 int32 溢出 | 🟡 中 |
| 9 | `OVF-CHK` | 全局 | 缺少 MulWithOverflowCheck 统一工具函数使用；手动除法校验覆盖不全 | 🟡 中 |

---

## 详细分析

### 风险点 #1 🔴 `OVF-MUL` — filter/fmap 原始大小计算 uint32 溢出

**文件**: `op_tiling/conv2d_fast_tiling.cc`

```cpp
// 行 442: 5 个 uint32 因子相乘
uint32_t filterOriginSize = opInfo_.wci * opInfo_.kh * opInfo_.kw * opInfo_.n *
                            byteForDtype_.at(opInfo_.bType);

// 行 446: 4 个 uint32 因子相乘
uint32_t fmOriginSize = opInfo_.hi * opInfo_.wi * opInfo_.fmci *
                        byteForDtype_.at(opInfo_.aType);
```

**假设检验**:
- **H0**: 乘积不超过 uint32_t 上限
- **H1**: 大型卷积下溢出

**证据**: `wci=16384, kh=7, kw=7, n=2048, byte=2` → `16384×7×7×2048×2 = 3,289,808,896`，已接近 uint32_t 上限。若 `byte=4 (FP32)` 则为 6.5×10⁹，已溢出。

**自信值**: 90% → **高风险**

**修复建议** (修复模式 1):
```cpp
uint64_t filterOriginSize = static_cast<uint64_t>(opInfo_.wci) * opInfo_.kh * opInfo_.kw *
                            opInfo_.n * byteForDtype_.at(opInfo_.bType);
```

---

### 风险点 #2 🔴 `OVF-MUL` — 分块维度成本计算 uint32 多因子链

**文件**: `op_tiling/conv2d_fast_tiling.cc:603-633`

```cpp
// 行 603-604: 4 因子
uint32_t bnmg = shapeInfo_.oShape5D.at(0) * shapeInfo_.oShape5D.at(1) * alignedM * opInfo_.groups;
uint32_t bnmgDim = tiling.batchDim * tiling.nDim * tiling.mDim * tiling.groupDim;

// 行 609-612: 5 因子除法前相乘
uint32_t blockdimOuterCost = bnmgDim * ((...) / tiling.batchDim) * ((...) / tiling.nDim) *
                             ((...) / tiling.mDim) * ((...) / tiling.groupDim) / bnmg;

// 行 616-630: dataMoveIn, dataCompute 各含 4-6 个 uint32 因子
uint32_t dataCompute = shapeInfo_.oShape5D.at(SHAPE_INDEX_2) * shapeInfo_.oShape5D.at(SHAPE_INDEX_3) *
                       shapeInfo_.wShape5D.at(1) * reduceKAxisBL1KhKwCi0_ * shapeInfo_.oShape5D.at(1) *
                       resourceUsage / bnmgDim / (GetCi0() * CUBE_UNIT_16 * CUBE_UNIT_16);
```

**假设检验**: 成本计算使用多个 uint32_t shape 维度和分块参数相乘，产生 4-6 个因子链。溢出导致分块决策错误，直接影响运行时正确性和性能。

**自信值**: 85% → **高风险**

**修复建议**: 将中间变量类型改为 `uint64_t`，并在链路开头加 `static_cast<uint64_t>`。

---

### 风险点 #3 🔴 `OVF-MUL` — L0/L1 缓冲区大小 uint32 计算

**文件**: `op_tiling/conv2d_fast_tiling.cc`

```cpp
// 行 784-786: L0C/L0A 大小
uint32_t l0cSize = msizePerCore * nsizePerCore *
                   CONST_256 * byteForDtype_.at(opInfo_.madType) * pbCL0Value;
uint32_t l0aSize = msizePerCore * GetCi0() * CUBE_UNIT_16 *
                   byteForDtype_.at(opInfo_.aType) * pbAL0Value;

// 行 1118: L0C 当前大小（6 因子）
uint32_t l0c_current = mL0 * nL0 * CUBE_UNIT_16 * CUBE_UNIT_16 *
                       byteForDtype_.at(opInfo_.madType) * pbCL0Value;

// 行 1415: L0C 最大可用
uint32_t l0csize_with_nmax = nMaxAvail * mMaxAvail * CONST_256 *
                             byteForDtype_.at(opInfo_.madType);
```

**假设检验**: msizePerCore/nMaxAvail 可达 4096+，乘以 256 再乘以 dtype 大小和 double buffer 因子，容易溢出 uint32_t。溢出后与硬件 L0 缓冲区大小比较会得出错误结论。

**自信值**: 80% → **高风险**

**修复建议**: 使用 `uint64_t` 类型并确保乘法链从第一个因子开始提升。

---

### 风险点 #4 🔴 `OVF-MUL` — Conv3D 周期计算器 int32 链

**文件**: `op_tiling/cube/algorithm/calculator/conv3d_cycle_calculator.cc`

```cpp
// 行 548: 4 个 int32 因子相乘赋给 int64_t（转换滞后）
int64_t l0c_bytes = l0_status_.m * l0_status_.n * kFractalSize * kMmadResBytes;

// 行 584: 除法前 Intel32 溢出
return l0_status_.m * l0_status_.n * kFractalSize * kMmadResBytes / k1980VectorBandWidth;

// 行 588: 同上
return l0_status_.m * l0_status_.n * kFractalSize * params_->c_dtype_bytes / k1980Mte3BandWidth;
```

**假设检验**: `m=512, n=4096, kFractalSize=256, kMmadResBytes=4` → `512×4096×256×4 = 2,147,483,648`，刚好超过 `INT32_MAX`。有符号整数溢出是未定义行为，导致周期估算完全错误，影响分块算法的正确选择。

**自信值**: 95% → **高风险**

**修复建议** (修复模式 1):
```cpp
int64_t l0c_bytes = static_cast<int64_t>(l0_status_.m) * l0_status_.n * kFractalSize * kMmadResBytes;
```

---

### 风险点 #5 🔴 `OVF-MUL` — Depthwise Conv 缓存分块 int32 缓冲区溢出

**文件**: `op_tiling/cube/algorithm/dw_cache_tiling_impl.cc:162-164`

```cpp
int32_t l0a_used = l0_status.m * l0_status.k * l0_status.db_l0a * params_->a_dtype_bytes *
                   (kBlockSize * params_->k0);
int32_t l0b_used = l0_status.k * l0_status.n * l0_status.db_l0b * params_->b_dtype_bytes *
                   (kBlockSize * params_->k0);
int32_t l0c_used = l0_status.m * l0_status.n * l0_status.db_l0c * params_->c_dtype_bytes *
                   kCubeTileNumSize;
```

**假设检验**: 6 个 int32_t 因子相乘，`m×n` 代表 tile 大小可达百万级，乘以 `kBlockSize×k0=256×16=4096` 和 `dtype_bytes=4` 后，easily > `INT32_MAX`。计算结果用于与硬件上限比较，溢出导致无效的 tiling 选择。

**自信值**: 90% → **高风险**

**修复建议**: 将变量类型改为 `int64_t`，在链首加 `static_cast<int64_t>`。

---

### 风险点 #6 🟡 `OVF-MUL` — uint64_t 赋值但 uint32_t 乘法链先溢出

**文件**: `op_tiling/conv2d_fast_tiling.cc`

```cpp
// 行 1060: uint64_t 接收，但操作数全为 uint32_t
uint64_t weightBroadcastSizeOneCore = groupPerCore * cin1 * reduceKAxisL0KhKwCi0_ *
                                      nPerCore * CUBE_UNIT_16 * byteForDtype_.at(opInfo_.bType) * pbBL1Value;

// 行 2485: 同上模式
uint64_t tmpFactorCommon = tilingRangeL0_.pbufferOn * minKl0ForLoad3dv2 * GetCi0() * CUBE_UNIT_16;
```

**分析**: 结果类型是 `uint64_t`，但乘法链中所有操作数为 `uint32_t`，C++ 按操作数类型逐级求值，溢出在 32 位域已完成。实际值（pbufferOn=1-2, minKl0ForLoad3dv2≤65535, GetCi0()=16-32, CUBE_UNIT_16=16）在当前参数范围内较保守，但代码模式不安全。

**自信值**: 40% → **中风险**

**修复建议**: 在乘法链开头加 `static_cast<uint64_t>`。

---

### 风险点 #7 🟡 `OVF-MUL` — conv2d.cc tilingPosM 计算 uint32→uint64 滞后

**文件**: `op_tiling/conv2d.cc:1796,1838,1858`

```cpp
const uint64_t mal1Size = fastTiling.mAl1 * fastTiling.ma * CUBE_UNIT_16;
uint64_t tilingPosM = (fastTiling.mAl1 - 1) * fastTiling.ma * CUBE_UNIT_16;
const uint64_t tilingPosMEnd = tilingPosM + fastTiling.ma * CUBE_UNIT_16;
```

**分析**: `fastTiling.mAl1` 和 `fastTiling.ma` 为 `uint32_t`，`CUBE_UNIT_16=16`，三者相乘结果在 M≥32768 时可能溢出。虽然大多数情况下 M 分块不至于这么大，但无保护措施。

**自信值**: 35% → **中风险**

**修复建议**: 在乘法链开头加 `static_cast<uint64_t>`。

---

### 风险点 #8 🟡 `OVF-MUL` — cube_util.cc bl1_n 中间 int32 溢出

**文件**: `op_tiling/cube/util/cube_util.cc:164`

```cpp
int32_t bl1_n = l1_status.n_bl1 * l0_status.n;
```

**分析**: `n_bl1`（每核心 N 分块数）和 `l0_status.n`（L0 N 维度）都是 int32_t，乘积赋值给 int32_t。大型 N 维度下 n_bl1 可能很大，乘积溢出会导致后续计算使用错误的分块参数。

**自信值**: 40% → **中风险**

**修复建议**: 改用 `int64_t` 存储。

---

### 风险点 #9 🟡 `OVF-CHK` — 缺少统一溢出校验工具函数

**文件**: 全局

**分析**: 代码库中未使用 `MulWithOverflowCheck` 类统一工具函数。手动校验（`(a*b)/b != a` 模式）仅在以下 8 处存在：
- `conv2d.cc:862,1229,1234,1244,1274`
- `conv2d_fast_tiling.cc:2164,2169,2294`

覆盖范围远小于风险面（上述风险点 #1-#8 均未被校验覆盖）。

**修复建议**: 在各风险点接入 `MulWithOverflowCheck` 或等效校验。

---

## 现有防护措施

代码中已存在 8 处手动溢出校验（`(a*b)/b != a` 模式）：

| 文件 | 行号 | 保护内容 |
|------|------|---------|
| `conv2d.cc` | 862-863 | L1 fmap 大小溢出 |
| `conv2d.cc` | 1229-1231 | hi × wi 溢出 |
| `conv2d.cc` | 1234-1236 | hiwiMul × c0Ratio 溢出 |
| `conv2d.cc` | 1244 | maxL1size + bias 溢出 |
| `conv2d.cc` | 1274 | maxL1size + minFilterL1 溢出 |
| `conv2d_fast_tiling.cc` | 2164-2166 | cout1 × biasCi0Size 溢出 |
| `conv2d_fast_tiling.cc` | 2169-2171 | fullLoadBiasSize × groups 溢出 |
| `conv2d_fast_tiling.cc` | 2294-2296 | minC1KhKwC0 × minMAL1K0Bytes 溢出 |

---

## 扫描文件清单

### Host Tiling 侧（已分析的关键文件）

| 文件 | 风险等级 | 说明 |
|------|---------|------|
| `conv2d_fast_tiling.cc` | 🔴 高 | 大量 uint32 乘法链，缓冲区/成本计算 |
| `conv2d.cc` | 🟡 中 | uint32→uint64 转换滞后，少量已保护 |
| `conv2d_fast_tiling.h` | 🟢 无风险 | 声明文件 |
| `conv2d_fast_tiling_variable.h` | 🟢 无风险 | 结构体/常量 |
| `conv2d_cache_tiling.cc` | 🟢 无风险 | 缓存管理 |
| `conv2d_cache_tiling.h` | 🟢 无风险 | 缓存管理 |
| `conv2d_cache_tiling_const.h` | 🟢 无风险 | 常量定义 |
| `conv2d_tiling_util.h` | 🟢 无风险 | 格式解析 |
| `conv2d.h` | 🟢 无风险 | 常量 |
| `conv3d.cc` | 🟢 低风险 | 委托 tiling，本地代码量小 |

### Cube 子目录（已分析的关键文件）

| 文件 | 风险等级 | 说明 |
|------|---------|------|
| `cube/algorithm/calculator/conv3d_cycle_calculator.cc` | 🔴 高 | int32 乘法链溢出 L0C bytes 计算 |
| `cube/algorithm/dw_cache_tiling_impl.cc` | 🔴 高 | int32 缓冲区使用量溢出 |
| `cube/util/cube_util.cc` | 🟡 中 | bl1_n 中间 int32 溢出 |
| `cube/algorithm/calculator/conv3d_tiling_calculator.cc` | 🟢 低 | 部分 int64 转换不完整但恰好安全 |

### Kernel 侧
正向卷积 Kernel 侧（`op_kernel/`）未发现独立的正向卷积内核文件，内核逻辑集成在 tiling 侧。`tbe/impl/ascendc/quant_conv2d/` 无明显溢出模式。

### 已排除的文件（非正向/反传/转置/反卷积）
`conv2d_backprop_filter.cc`, `conv2d_backprop_input.cc`, `conv2d_backprop_input.h`, `conv2d_transpose.cc`, `conv2dtranspose_ub_cache_tiling.cc`, `conv2dtranspose_ub_cache_tiling.h`, `conv3d_backprop_filter.cc`, `conv3d_backprop_input.cc`, `conv3d_backprop_input.h`, `conv3d_transpose.cc`, `deconvolution.cc`

---

## 整体评估

| 维度 | 评价 |
|------|------|
| conv2d_fast_tiling 数值安全 | 🔴 差 — 大量 uint32 乘法链在成本计算和缓冲区大小路径中无溢出保护 |
| cube 周期计算器 | 🔴 差 — int32 乘法链在有符号溢出时产生未定义行为 |
| conv2d.cc 手动校验 | 🟡 中等 — 有 5 处手动校验但覆盖不全 |
| MulWithOverflowCheck 使用 | 🔴 缺失 — 未使用统一工具函数 |
| 总体 | 🔴 高风险 — 5 个高风险点需立即修复，建议全面接入 MulWithOverflowCheck |

**结论**: 与 `ops-nn/conv/conv3d_v2`（使用 `CheckParamsOverflow` + `MulWithOverflowCheck`）不同，canndev 中的卷积 tiling 代码对整数溢出的防护明显不足。核心风险集中在 `conv2d_fast_tiling.cc`（uint32 乘法链）和 `cube/algorithm/calculator/`（int32 有符号溢出）两个模块。建议优先修复 5 个高风险点，并建立统一的 `MulWithOverflowCheck` 接入规范。
