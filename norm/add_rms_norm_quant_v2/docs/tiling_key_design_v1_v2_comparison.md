# AddRmsNormQuant V1 vs V2 Tiling Key 设计对比

## 1. 总体架构

V1 和 V2 的 tiling key 编码结构**基本一致**，采用相同的位域编码方案，仅通过 **base offset** 区分算子版本：

| 项目 | V1 (AddRmsNormQuant) | V2 (AddRmsNormQuantV2) |
|------|---------------------|----------------------|
| Base Offset | `TILING_OFFSET_REGBASE = 1000` | `V2_TILING_OFFSET_REGBASE = 2000` |
| Key 范围 | 1000 ~ 1172 | 2000 ~ 2172 |
| 注册前缀 | `AddRmsNormQuant_1XXX` | `AddRmsNormQuantV2_2XXX` |
| Tiling 类 | `AddRmsNormQuantRegbaseTiling` | `AddRmsNormQuantV2RegbaseTiling` |
| Tiling Data | `AddRmsNormQuantRegbaseTilingData` | `AddRmsNormQuantV2RegbaseTilingData` |

---

## 2. Tiling Key 编码格式

### 2.1 编码公式

```
tilingKey = BASE_OFFSET
          + tilingType                          (个位: 0/1/2)
          + TILING_OFFSET_HAS_QUANT * inputKey  (十位: 0~7)
          + TILING_OFFSET_HAS_BETA * hasBeta    (百位: 0/1)
```

其中：
- `BASE_OFFSET`: V1=1000, V2=2000
- `TILING_OFFSET_HAS_QUANT = 10`
- `TILING_OFFSET_HAS_BETA = 100`

### 2.2 各位含义

```
  ┌─────────────────────────────────────────────────────┐
  │  千位    │  百位    │  十位(inputKey) │  个位       │
  │  版本    │  beta   │  量化参数组合    │  tilingType │
  │  1/2     │  0/1    │  0~7            │  0/1/2      │
  └─────────────────────────────────────────────────────┘
```

| 位 | 字段 | 值 | 含义 |
|----|------|----|------|
| **千位** | 版本标识 | 1=V1, 2=V2 | 区分算子版本 |
| **百位** | hasBeta | 0=无beta, 1=有beta | 是否有偏置输入 |
| **十位** | inputKey | 0~7 | 量化参数组合（3位二进制） |
| **个位** | tilingType | 0/1/2 | 模板类型 |

### 2.3 inputKey 编码（十位，3位二进制）

```
inputKey = (hasZeroPoints1 << 2) | (hasScales2 << 1) | hasZeroPoints2
```

| inputKey | hasZeroPoints1 (bit2) | hasScales2 (bit1) | hasZeroPoints2 (bit0) | 含义 |
|----------|----------------------|-------------------|----------------------|------|
| 0 | 0 | 0 | 0 | 仅 scales1 |
| 1 | 0 | 0 | 1 | scales1 + zp2 |
| 2 | 0 | 1 | 0 | scales1 + scales2 |
| 3 | 0 | 1 | 1 | scales1 + scales2 + zp2 |
| 4 | 1 | 0 | 0 | scales1 + zp1 |
| 5 | 1 | 0 | 1 | scales1 + zp1 + zp2 |
| 6 | 1 | 1 | 0 | scales1 + zp1 + scales2 |
| 7 | 1 | 1 | 1 | scales1 + zp1 + scales2 + zp2 |

### 2.4 tilingType 编码（个位）

| tilingType | 模板 | 适用场景 |
|------------|------|----------|
| 0 | Normal | N 能放进 UB，M 并行度一般 |
| 1 | Split Reduce | N 太大，UB 放不下，沿 N 切块 |
| 2 | Perf | N 较小，M 较大，批量处理高吞吐 |

---

## 3. 完整 Key 列表

### 3.1 V1 Keys (1000~1172)

| Key | hasBeta | inputKey | tilingType | 模板类 |
|-----|---------|----------|------------|--------|
| 1000 | 无 | 0 (仅s1) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1001 | 无 | 0 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1002 | 无 | 0 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1010 | 无 | 1 (s1+zp2) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1011 | 无 | 1 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1012 | 无 | 1 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1020 | 无 | 2 (s1+s2) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1021 | 无 | 2 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1022 | 无 | 2 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1030 | 无 | 3 (s1+s2+zp2) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1031 | 无 | 3 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1032 | 无 | 3 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1040 | 无 | 4 (s1+zp1) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1041 | 无 | 4 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1042 | 无 | 4 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1050 | 无 | 5 (s1+zp1+zp2) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1051 | 无 | 5 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1052 | 无 | 5 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1060 | 无 | 6 (s1+zp1+s2) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1061 | 无 | 6 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1062 | 无 | 6 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1070 | 无 | 7 (s1+zp1+s2+zp2) | Normal | `KernelAddRmsNormQuantRegbase` |
| 1071 | 无 | 7 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1072 | 无 | 7 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| 1100 | **有** | 0 | Normal | `KernelAddRmsNormQuantRegbase` |
| 1101 | **有** | 0 | Split | `KernelAddRmsNormQuantRegbaseSpiltReduce` |
| 1102 | **有** | 0 | Perf | `KernelAddRmsNormQuantRegbasePerf` |
| ... | ... | ... | ... | ... |
| 1172 | **有** | 7 | Perf | `KernelAddRmsNormQuantRegbasePerf` |

**V1 共 48 个 key**（2 beta × 8 inputKey × 3 tilingType）

### 3.2 V2 Keys (2000~2172)

V2 的 key 列表与 V1 **完全对称**，仅千位从 1 变为 2：

| Key | hasBeta | inputKey | tilingType | 模板类 |
|-----|---------|----------|------------|--------|
| 2000 | 无 | 0 | Normal | `KernelAddRmsNormQuantV2Regbase` |
| 2001 | 无 | 0 | Split | `KernelAddRmsNormQuantV2RegbaseSpiltReduce` |
| 2002 | 无 | 0 | Perf | `KernelAddRmsNormQuantV2RegbasePerf` |
| ... | ... | ... | ... | ... |
| 2172 | **有** | 7 | Perf | `KernelAddRmsNormQuantV2RegbasePerf` |

**V2 共 48 个 key**（与 V1 相同结构）

---

## 4. V1 vs V2 的关键差异

### 4.1 Tiling Key 编码差异

| 差异点 | V1 | V2 |
|--------|----|----|
| Base Offset | 1000 | 2000 |
| 编码结构 | 完全相同 | 完全相同 |
| Key 总数 | 48 | 48 |
| resOut 标识 | 无 | 通过 `TILING_KEY >= 2000 && !HAS_BETA` 隐式判断 |

**V2 的 resOut 判断逻辑**：
```cpp
#define HAS_RESOUT (TILING_KEY >= 2000 && !HAS_BETA)
```
- V2 所有 key 都 >= 2000，所以 `HAS_RESOUT` 简化为 `!HAS_BETA`
- 即：**无 beta 时输出 resOut，有 beta 时不输出 resOut**
- 这与 V2 的工作模式一致：
  - Mode 0 (有 beta): 输出 x，不输出 resOut
  - Mode 1 (无 beta): 不输出 x，输出 resOut

### 4.2 Tiling Data 差异

| 字段 | V1 (`AddRmsNormQuantRegbaseTilingData`) | V2 (`AddRmsNormQuantV2RegbaseTilingData`) |
|------|----------------------------------------|------------------------------------------|
| numM | ✅ | ✅ |
| numN | ✅ | ✅ |
| baseM | ✅ | ✅ |
| baseN | ✅ | ✅ |
| baseNReduceAlign | ✅ | ✅ |
| baseNDtypeAlign | ✅ | ✅ |
| powerLoop | ✅ | ✅ |
| powerSplit | ✅ | ✅ |
| mPerCore | ✅ | ✅ |
| mLastCore | ✅ | ✅ |
| avgFactor | ✅ | ✅ |
| epsilon | ✅ | ✅ |
| divMode | ✅ | ✅ |

**结论：V1 和 V2 的 Tiling Data 结构完全一致。**

### 4.3 Tiling 类差异

| 差异点 | V1 (`AddRmsNormQuantRegbaseTiling`) | V2 (`AddRmsNormQuantV2RegbaseTiling`) |
|--------|-------------------------------------|---------------------------------------|
| 命名空间 | `optiling` | `optiling` |
| 基类 | `TilingBaseClass` | `TilingBaseClass` |
| nodeName | `"AddRmsNormQuantRegbase"` | `"AddRmsNormQuantV2Regbase"` |
| 输出检查 | x1/x2/y1/y2/x (5个) | x1/x2/y1/y2/x/**resOut** (6个) |
| hasResOut | 无 | ✅ 从 resOut shape 判断 |
| CalUBTotalSize | 不含 resOut | 含 resOut buffer 计算 |
| CalFullLoadBaseM | 不含 resOut | 含 resOut buffer 计算 |
| GetTilingKey | `1000 + ...` | `2000 + ...` |
| CompileInfo | `AddRmsNormQuantCompileInfo` | `AddRmsNormQuantV2CompileInfo` |
| TilingParams | `AddRmsNormQuantRegbaseTilingParams` | `AddRmsNormQuantV2RegbaseTilingParams` |
| TilingParams.hasResOut | 无 | ✅ |

### 4.4 UB 计算差异

V2 的 `CalUBTotalSize` 在 V1 基础上增加了 resOut buffer：

```cpp
// V2 新增
if (tilingParams.hasResOut) {
    totalSize += 1 * baseNReduceAlign * tilingParams.xDtypeSize;  // resOut buffer
}
```

V2 的 `CalFullLoadBaseM` 在 V1 基础上增加了 resOut 对 UB 的占用：

```cpp
// V2 新增
int64_t resOutNum = tilingParams.hasResOut ? CONST_ONE : CONST_ZERO;
int64_t mutilBaseM = ... + resOutNum * baseNDtypeAlign * tilingParams.xDtypeSize + ...;
```

### 4.5 Kernel 模板差异

| 模板 | V1 类名 | V2 类名 | V2 新增 |
|------|---------|---------|---------|
| Normal | `KernelAddRmsNormQuantRegbase` | `KernelAddRmsNormQuantV2Regbase` | resOut GM/Queue/ComputeYV2 |
| Split Reduce | `KernelAddRmsNormQuantRegbaseSpiltReduce` | `KernelAddRmsNormQuantV2RegbaseSpiltReduce` | resOut GM/Queue/ComputeYV2 |
| Perf | `KernelAddRmsNormQuantRegbasePerf` | `KernelAddRmsNormQuantV2RegbasePerf` | resOut GM/Queue/CalculateQuantV2 |

V2 Kernel 新增的核心逻辑：
1. `resOutGm_` — GlobalTensor for resOut output
2. `outQueueResOut_` — VECOUT queue for resOut
3. `ComputeYV2` / `CalculateQuantV2` — 在 `x * rstd * gamma` 后、beta 加法前输出 resOut
4. `CopyOutResOut` / `CopyOutX(resOutGm_, ...)` — resOut 写回 GM

---

## 5. Tiling 决策流程对比

### 5.1 V1 决策流程

```
SetTilingParams():
  1. 尝试 PERF: fullLoadBaseM >= 1 && numN <= 16384
     → tilingType = 2, key = 1XX2
  2. 尝试 NORMAL: CalUBTotalSize(1, numN) <= maxUbSize
     → tilingType = 0, key = 1XX0
  3. 尝试 SPLIT: CalUBTotalSize(1, xReduceAlignNum, SPILT) <= maxUbSize
     → tilingType = 1, key = 1XX1
```

### 5.2 V2 决策流程

```
SetTilingParams():
  1. 尝试 PERF: fullLoadBaseM >= 1 && numN <= 16384
     → tilingType = 2, key = 2XX2
  2. 尝试 NORMAL: CalUBTotalSize(1, numN) <= maxUbSize
     → tilingType = 0, key = 2XX0
  3. 尝试 SPLIT: CalUBTotalSize(1, xReduceAlignNum, SPILT) <= maxUbSize
     → tilingType = 1, key = 2XX1
```

**决策流程完全一致**，仅 UB 计算中 V2 多了 resOut buffer 的考量。

---

## 6. 总结

| 维度 | V1 | V2 | 是否一致 |
|------|----|----|----------|
| Key 编码结构 | 千位+百位+十位+个位 | 千位+百位+十位+个位 | ✅ 一致 |
| Key 编码含义 | 版本+beta+inputKey+type | 版本+beta+inputKey+type | ✅ 一致 |
| Key 总数 | 48 | 48 | ✅ 一致 |
| Base Offset | 1000 | 2000 | ❌ 不同（版本区分） |
| Tiling Data 结构 | 13 个字段 | 13 个字段 | ✅ 一致 |
| Tiling 决策流程 | PERF→NORMAL→SPLIT | PERF→NORMAL→SPLIT | ✅ 一致 |
| UB 计算 | 不含 resOut | 含 resOut | ❌ 不同（V2 新增） |
| resOut 支持 | 无 | 有 | ❌ 不同（V2 新增） |
| Kernel 模板数 | 3 | 3 | ✅ 一致 |
| Kernel 计算流程 | 无 resOut 输出 | 有 resOut 输出 | ❌ 不同（V2 新增） |

**核心结论**：V2 的 tiling key 设计与 V1 **结构完全一致**，仅通过 base offset (2000 vs 1000) 区分版本，并在 UB 计算和 kernel 执行中增加了 resOut 输出的支持。
