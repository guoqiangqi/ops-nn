# BatchMatMulV3 AswBasic Tiling — baseM/baseN 计算与限制总结

> 分析对象：`batch_matmul_v3_asw_basic_tiling.cpp` (arch35)
> 核心实现：`matmul_v3_tiling_helper.cpp`

---

## 一、计算流程概览

`DoOpTiling()` 中 `baseM/baseN` 经历三个阶段：

```
ResetBase (初值)  →  GetRebalanceBlock (搜索最优解)  →  CalL1Tiling (仅定 stepK, 不动 baseM/baseN)
```

### 阶段 1：ResetBase — 设初值（按架构分发）

arch35 走 `ResetBaseDav3510`（`matmul_v3_tiling_helper.cpp:144`），先调用 `ResetBaseDefault` 再覆盖：

- `ResetBaseDefault`：`baseM=128, baseN=256, baseK=128B/aDtypeSize, stepM=stepN=1, dbL0C=2`
- `ResetBaseDav3510` 覆盖：`baseM=256`（`singleCoreM` 同步置 256）

**初值：`baseM=256, baseN=256`**

### 阶段 2：GetRebalanceBlock — 真正搜索最优解（核心）

位于 `matmul_v3_tiling_helper.cpp:367-472`，基于**计算-访存 roofline + 负载均衡**联合寻优。

#### ① 算性能边界 cubeBoundEdge（line 376-399）

- 读取平台信息：HBM 带宽 `hbmBW`、L2 带宽 `l2BW`、单核算力 `singleCoreComputePower = cubeFreq * 8`（FP32 时除 16）
- 总算力 `computePower = singleCoreComputePower * aicNum`
- L2 缓存利用率 `l2CacheUsage = max(batch*(M+N)*K*dtypeSize / l2Size, 1.0)`
- `cmr = (M+N)/(M*N)`（计算访存比）
- `cubeBoundEdge = l2BW/computePower + l2CacheUsage*(1 - l2BW/hbmBW)*cmr - (1 + l2BW/hbmBW)/K`

#### ② 算候选上界 maxBaseM/maxBaseN（line 400-418，调用 GetMaxBaseWithLimit）

- 初始最优：`baseMBest = min(CeilAlign(M,16), 256)`，`baseNBest = min(CeilAlign(N,16), floorAlign(l0CSize/4/baseMBest,16))`
- `cubeBoundParamBest = 1/baseMBest + 1/baseNBest`，判定 `isMemoryBound = cubeBoundParamBest > cubeBoundEdge`
- 对齐单元：`innerAlignUnit = isMemoryBound ? 128 : 64`；再结合转置/fixpipe bound 调整 `baseMAlignUnit/baseNAlignUnit`
- `GetMaxBaseWithLimit` 综合约束取最小值并按对齐单元向下对齐

#### ③ 双重循环穷举搜索（line 428-463）

- `curBaseM` 从 `maxBaseM` 递减到 1（步长 `baseMAlignUnit`），`curBaseN` 从对应 `curMaxBaseN` 递减（步长 `baseNAlignUnit`）
- 对每组 `(curBaseM, curBaseN)` 算 `curCubeBoundParam = 1/M + 1/N` 和 `curBalanceRate`（`GetBalanceRateWithTail`，考虑尾轮分块负载均衡）
- **剪枝 skipCond**：当前最优已达标(`balanceRate>=0.9`)且本轮计算访存更差；或 FP32 cubeBound 但 base 过小且 `mCnt*nCnt > aicNum`
- **更新 updateCond**：①`cubeBoundCond`（达到 cubeBound 且均衡率更高）或 ②`balanceCond`（`cubeBoundParam/balanceRate` 比值更优）

#### ④ 收尾（line 464-471）

- `baseM = min(CeilAlign(M,16), baseM)`；`baseN = min(CeilAlign(N,16), baseN)`
- 调 `GetBaseK` 算 `baseK`
- `usedCoreNum = min(batchNum * ceil(M/baseM) * ceil(N/baseN), aicNum)`
- `dbL0C = baseM*baseN*4*2 <= l0CSize ? 2 : 1`；`ubDB = baseM*baseN*4 <= ubSize ? 2 : 1`

### 阶段 3：CalL1Tiling — 仅算 stepK，不动 baseM/baseN

arch35 走 `CalL1TilingDefault`（line 45-80）：在 L1 容量约束下穷举 `stepK(1..8)`，选满足对齐（256B/512B）和 issue queue 约束的最大 `resKL1`，得 `stepKa=stepKb=resKL1/baseK`、`depthA1=stepKa*2`。

---

## 二、baseM/baseN 的限制

分为**硬性上限、范围裁剪、对齐、剪枝**四类。

### 1. 硬性上限（GetMaxBaseWithLimit 决定 maxBaseM/maxBaseN）

| 约束来源 | 公式 | 说明 |
|---|---|---|
| **L0A/L0B size** | `maxBaseBlock <= l0ASize / (DB_SIZE * minKL0)` | `minKL0 = min(kLimitValue, kAlignValue)*aDtypeSize`；memoryBound 时 `kLimitValue=16`，否则 `128B/aDtypeSize` |
| **L0C/UB buffer** | `maxBaseBlock <= baseMNBufferLimit / 4 / 16` | `baseMNBufferLimit = 切K ? min(l0CSize, ubSize) : l0CSize`；即 `baseM*baseN*4` 不能超 L0C（切K时还受限 UB） |
| **bias table**（仅 baseN, hasBias） | `maxBaseBlock <= btSize / (DB_SIZE * 4)` | bias table 容量限制 |
| **L1 K内轴对齐** | `maxBaseBlock <= l1Size / (2 * DB_SIZE * aDtypeSize * min(kAlignUnit, kAlignValue))` | K 为内轴(`!isATrans \|\| isBTrans`)时，要求 `kL1` 至少 256B（memoryBound 且无 batch）或 512B 对齐 |
| **输入 shape** | `maxBaseBlock <= CeilAlign(shapeValue, baseAlignUnit)` | 不超过实际 M/N 向上对齐值；当 `shape < baseAlignUnit` 时进一步 `<= CeilAlign(shape, 16)` |

### 2. 范围裁剪（GetRebalanceBlock line 420-423, 464-465）

- **baseM**：`max(16, min(maxBaseM, 256))` — 上限 **256**，下限 **16**
- **baseN**：`max(16, min(maxBaseN, floorAlign(l0CSize/4/baseM, baseNAlignUnit)))` — 受 `baseM` 联动约束（`baseM*baseN*4 <= l0CSize`），下限 16
- 最终收口：`baseM = min(CeilAlign(M,16), baseM)`；`baseN = min(CeilAlign(N,16), baseN)` — **不超过实际 M/N**

### 3. 对齐约束（决定搜索步长）

- **baseMAlignUnit**：`isATrans ? innerAlignUnit/aDtypeSize : 16`，其中 `innerAlignUnit = isMemoryBound ? 128 : 64`
- **baseNAlignUnit**：`kValue < fixpBoundEdge ? 256B/bDtypeSize : (isBTrans ? 16 : innerAlignUnit/bDtypeSize)`（fixpipe bound 时要求 baseN 256B 对齐以发挥搬出带宽）
- 搜索以对齐单元为步长递减，最终结果至少 **16 对齐**

### 4. 剪枝条件（line 435-441，跳过不优解）

- **cubeBound 剪枝**：当前最优 `balanceRate >= 0.9` 且本轮 `cubeBoundParam` 更差且大于 `cubeBoundEdge` 时跳过
- **FP32 cubeBound 下限剪枝**：FP32 且 cubeBound 场景，当 `baseM < 64` 或 `baseN < 64` 且 `mCnt*nCnt > aicNum` 时跳过（强制 base 至少 64）

### 5. 隐式约束（CalL1TilingDefault line 59-60，通过 stepK 间接）

- `(aL1Size + bL1Size) * DB_SIZE <= totalL1Size`，其中 `aL1Size = baseM * baseK * stepK * aDtypeSize`
- `max(aL1Size, bL1Size) * DB_SIZE * 2 <= l1Size`

这主要约束 `stepK`，但如果 `baseM/baseN` 过大导致 `stepK=0`（无可行解），则 `GetRebalanceBlock` 阶段的 L0/L1 约束已先行拦截。

---

## 三、关键常量参考

| 常量 | 值 | 定义位置 |
|---|---|---|
| `BASIC_BLOCK_SIZE_16` | 16 | `matmul_v3_common_advanced.h:28` |
| `BASIC_BLOCK_SIZE_64` | 64 | `matmul_v3_common_advanced.h:29` |
| `BASIC_BLOCK_SIZE_128` | 128 | `matmul_v3_common_advanced.h:26` |
| `BASIC_BLOCK_SIZE_256` | 256 | `matmul_v3_common_advanced.h:27` |
| `BASIC_BLOCK_K_128_BYTE` | 128 | `matmul_v3_common_advanced.h:32` |
| `BASIC_BLOCK_K_256_BYTE` | 256 | `matmul_v3_common_advanced.h:31` |
| `BASIC_BLOCK_K_512_BYTE` | 512 | `matmul_v3_common_advanced.h:30` |
| `DB_SIZE` | 2 | `matmul_v3_common_advanced.h:24` |
| `DATA_SIZE_FP32` | 4 | `matmul_v3_common_advanced.h:42` |
| `CUBE_BOUND_RATIO` | 0.85 | `matmul_v3_common_advanced.h:56` |
| `FP32_MIN_BASE_BLOCK` | 64 | `matmul_v3_common_advanced.h:62` |
| `L1_SINGLE_SIZE_LIMIT` | 48 * 1024 | `matmul_v3_common_advanced.h:52` |
| `MIN_TATL_BLOCK_SIZE` | 4096 | `matmul_v3_common_advanced.h:55` |

---

## 四、一句话总结

`baseM/baseN` 初值为 256/256，最终由 `GetRebalanceBlock` 通过**双循环穷举**在 L0/L1/bias/shape 约束的可行域内，按 **roofline 计算访存比(`1/M+1/N`)与尾轮负载均衡率**联合打分选取最优解，`CalL1Tiling` 只在此基础上定 `stepK`，不再改 `baseM/baseN`。

**限制要点**：baseM 上限 256、下限 16；baseN 受 baseM 联动（`baseM*baseN*4 <= L0C/UB`）、下限 16；两者均受 L0A/L0B size、bias table、L1 K内轴对齐、实际 M/N 形状、以及 fixpipe/cubeBound 对齐单元约束；FP32 cubeBound 且多核场景下还要求 ≥64。
