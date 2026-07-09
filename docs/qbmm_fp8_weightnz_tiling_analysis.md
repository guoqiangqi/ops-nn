# CMCT框架QBMM输入FP8+WeightNZ场景Tiling大小分析

## 一、场景识别

### 1.1 输入条件

- **输入数据类型**: FP8 (E4M3FN/E5M2)
- **Weight布局**: NZ (Fractal NZ)
- **Trans属性**: NO_TRANS (A非转置, B非转置)
- **计算模式**: QBMM (Quantized Batch MatMul)

### 1.2 场景判断函数

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:130-174`

```cpp
bool IsNetBNZTrans() const {
    return !transA && (!transB && bFormat == FORMAT_FRACTAL_NZ);
}

bool IsNetBNZDecode() const {
    bool isNetDecode = mSize <= 64;  // M<=64认为是增量场景
    return mSizePerNpu == 0 && isNetDecode && IsNetBNZTrans() &&
           (kSize % 128 == 0);
}
```

**关键条件**:
- ✅ M ≤ 64 (增量场景)
- ✅ A非转置, B非转置
- ✅ B矩阵为NZ格式
- ✅ K轴128字节对齐
- ✅ 无M轴切分 (mSizePerNpu == 0)

---

## 二、Tiling计算流程

### 2.1 总体流程

**CalcL0Tiling() → CalcL1Tiling() → DetermineCalcOrder()**

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:882-917`

```cpp
bool CalcL0Tiling() {
    switch (trans_) {
        case NO_TRANS:
            if (IsNetBNZDecode()) {
                ret = ProcessBNZDecode();  // ← NZ增量场景
            } else {
                ret = SetBase(ALL_BASE, INNER_AXIS_ALIGN_NZ_BASE);
            }
            break;
    }
    
    // 计算Double Buffer
    if (CheckDbL0c()) {
        dbL0c = NUM_DB;  // =2
    }
    
    DetermineCalcOrder();  // 确定行优先/列优先
}
```

---

## 三、baseM/baseN/baseK计算详解

### 3.1 NZ增量场景: ProcessBNZDecode()

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:733-781`

#### **步骤1: 初始化baseM**

```cpp
baseM = CeilAlign(mSize, BLOCK_CUBE);  // BLOCK_CUBE=16
```

**说明**: M轴向上对齐到16 (Cube基本块)

**示例**: M=32 → baseM=32

#### **步骤2: 检查白名单**

```cpp
if (CheckSupportConditionQbmm(QbmmType::Basic, ...)) {
    baseK = 128;
    baseN = 256;
    usedCoreNum = min(coreNum, CeilDiv(nSize, 256));
    return true;
}
```

**白名单条件** (手动调参优化场景):
- baseK 固定 **128**
- baseN 固定 **256**
- 核数 = min(可用核数, N/256)

#### **步骤3: 计算maxBaseN**

```cpp
maxBaseN = min(GetMaxBaseN(), 256*128 / baseM);
```

**GetMaxBaseN()逻辑** (`quant_batch_matmul_v3_basic_tiling.cpp:635-643`):
```cpp
if (hasBias && biasDtype == DT_INT32) {
    return 256;  // bias int32限制
}
return 512;     // 默认最大512
```

**约束**: baseM * baseN ≤ 32KB (L0C大小)

#### **步骤4: 计算preBase (单核负载)**

```cpp
preBase = CeilAlign(CeilDiv(nSize, coreNum), ONE_BLK_SIZE);
// ONE_BLK_SIZE=32
```

**说明**: 每核需要计算的N轴长度，向上32字节对齐

**示例**: N=4096, coreNum=32
- preBase = CeilAlign(4096/32, 32) = CeilAlign(128, 32) = 128

#### **步骤5: 一轮场景判断**

```cpp
if (preBase >= 64 && preBase <= maxBaseN) {
    ModifyNZBase(preBase, coreNum);  // ← 调整baseN
    ...
}
```

**条件**: 单核负载在64~maxBaseN范围内，说明可以一轮完成

#### **步骤6: ModifyNZBase()调整**

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:714-730`

```cpp
void ModifyNZBase(uint64_t &baseN, uint64_t coreNum) {
    if (mSize <= 16) return;  // M极小不调整
    
    vector<uint64_t> bestBaseN = {256, 512};
    for (auto candidate : bestBaseN) {
        uint64_t newNCnt = CeilDiv(nSize, candidate);
        // 0.8: 核数能用满带宽的比例
        if (newNCnt <= coreNum && newNCnt >= 0.8 * coreNum) {
            baseN = candidate;
            return;
        }
    }
}
```

**优化目标**: 尽可能用满核数，减少重复加载

**选择策略**:
- 优先尝试 **256**
- 条件: N/256 ≤ coreNum 且 N/256 ≥ 0.8*coreNum
- 否则尝试 **512**

#### **步骤7: 多轮场景处理**

```cpp
uint64_t aFullLoad = mSize * kSize;  // A矩阵全载大小
uint64_t fullLoadSize = 96 * KB_SIZE;  // 96KB重复加载上限

uint64_t nCnt = CeilDiv(nSize, 256);
if (nCnt > coreNum && aFullLoad < fullLoadSize) {
    uint64_t round = CeilDiv(nCnt, coreNum);
    bool isBNZInBasic = (nSize >= 8*kSize) && (round*aFullLoad <= fullLoadSize);
    
    if ((nCnt % coreNum == 0) || 
        (nCnt % coreNum >= coreNum/2) || 
        isBNZInBasic) {
        // 可以进入basic tiling
    }
}
```

**约束**:
- A矩阵全载 ≤ 96KB (控制重复加载)
- N ≥ 8*K (N轴远大于K轴)
- 多轮分布均匀

---

### 3.2 非增量场景: SetBase()

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:782-831`

#### **输入参数**

```cpp
SetBase(ALL_BASE, INNER_AXIS_ALIGN_NZ_BASE);
```

**候选baseM**: `ALL_BASE = {64, 80, 96, 128, 192, 256, 320, 384, 512}`

**候选baseN**: `INNER_AXIS_ALIGN_NZ_BASE = {64, 96, 128, 160, 192, 256, 320, 384, 512}`

#### **遍历策略**

```cpp
// 默认值
baseM = 128;
baseN = 256;
baseK = 128;

for (auto candidateM : mBases) {
    for (auto candidateN : nBases) {
        // 剪枝1: L0C大小限制
        if (256*128 / candidateM < candidateN) break;
        
        // 剪枝2: bias/scale限制
        if (!CheckBiasAndScale(candidateN)) break;
        
        // K轴对齐剪枝
        if (kSize <= 2048 && 
            (candidateN==160 || candidateN==192 || candidateN==320)) {
            continue;
        }
        
        // 比较性能指标
        CompareBase(basicMetrics, candidateM, candidateN);
    }
}

// 最终确定baseK
GetBaseK(baseM, baseN);
```

#### **CompareBase()性能评估**

**评估指标**:
1. **round数**: `CeilDiv(totalCnt, usedCoreNum)` → **越小越好**
2. **coreClash**: 行列冲突数 → **越小越好**
3. **firstL2Load**: 首次L2加载量 → **越小越好**
4. **L1加载量**: `mSize*nCnt + nSize*mCnt` → **越小越好**

---

### 3.3 baseK计算: GetBaseK()

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:653-670`

```cpp
bool GetBaseK(uint64_t baseM, uint64_t baseN) {
    // 根据L0A/L0B大小计算
    uint64_t baseKa = l0aSize / NUM_DB / baseM;  // 转换为元素数
    uint64_t baseKb = l0aSize / NUM_DB / baseN;
    uint64_t baseK = min(baseKa, baseKb);
    
    // 从大到小遍历K_BASE
    vector<uint64_t> K_BASE = {1024, 512, 256, 128, 64, 32};
    for (auto candidateK : K_BASE) {
        if (baseK >= candidateK) {
            baseK = candidateK;
            return true;
        }
    }
}
```

**L0资源约束** (arch35):
- **L0A**: 64KB (FP8: 64K elements)
- **L0B**: 64KB (FP8: 64K elements)
- **NUM_DB**: 2 (Double Buffer)

**计算示例**:
- baseM=128, baseN=256
- baseKa = 64KB/2/128 = 256 (FP8 elements)
- baseKb = 64KB/2/256 = 128 (FP8 elements)
- min(256, 128) = 128 → **baseK=128**

---

## 四、完整Tiling参数

### 4.1 BasicTiling结构

```cpp
struct BasicTiling {
    uint64_t usedCoreNum;    // 使用的核数
    uint64_t singleCoreK;    // 单核K轴大小 (通常=kSize)
    uint64_t baseM;          // M轴基本块
    uint64_t baseN;          // N轴基本块
    uint64_t baseK;          // K轴基本块
    uint64_t stepKa;         // A矩阵K轴步长
    uint64_t stepKb;         // B矩阵K轴步长
    uint64_t depthA1;        // A矩阵L1缓冲深度
    uint64_t depthB1;        // B矩阵L1缓冲深度
    uint64_t stepM;          // M轴步长
    uint64_t stepN;          // N轴步长
    uint64_t iterateOrder;   // 迭代顺序
    uint64_t dbL0c;          // L0C Double Buffer (1或2)
    uint64_t isMclash;       // M轴冲突标记
    uint64_t isNclash;       // N轴冲突标记
    uint64_t calOrder;       // 计算顺序 (ROW_FIRST/COL_FIRST)
};
```

### 4.2 典型场景示例

**场景**: M=32, N=4096, K=512, FP8输入, B NZ

#### **白名单场景**

```cpp
baseM = 32 (CeilAlign(32, 16))
baseN = 256 (白名单固定)
baseK = 128 (白名单固定)
usedCoreNum = min(32, CeilDiv(4096, 256)) = 16
dbL0c = 2
calOrder = ROW_FIRST
```

**核分布**: 16核，每核计算 1个baseM×N/256块

#### **非白名单场景**

```cpp
baseM = 128 (SetBase默认)
baseN = 256 (性能最优)
baseK = 128 (L0A/L0B计算)
usedCoreNum = 32
round = CeilDiv(CeilDiv(32,128)*CeilDiv(4096,256), 32) = 1
coreClash = 0 (一轮无冲突)
```

---

## 五、关键约束总结

### 5.1 L0级约束

| 参数 | 约束 | 来源 |
|------|------|------|
| baseM*baseN | ≤ 32KB | L0C大小 |
| baseM*baseK | ≤ 32KB/2 | L0A DB大小 |
| baseN*baseK | ≤ 32KB/2 | L0B DB大小 |
| baseN | ≤ 256 (有bias int32) | Bias BT大小 |
| baseN | ≤ 512 (无bias) | Scale FB大小 |

### 5.2 L1级约束

| 参数 | 约束 | 来源 |
|------|------|------|
| depthA1*baseM*baseK | ≤ 512KB/2 | L1A大小 |
| depthB1*baseN*baseK | ≤ 512KB/2 | L1B大小 |
| stepKa*stepKb*baseK | ≥ 256B | K轴最小对齐 |

### 5.3 性能优化约束

| 约束 | 阈值 | 说明 |
|------|------|------|
| A全载大小 | ≤ 96KB | 控制重复加载 |
| 核数利用率 | ≥ 80% | 带宽充分利用 |
| 行列冲突 | ≤ 6 (纯Cube) | 避免同地址访问 |
| 行列冲突 | ≤ 8 (Mix) | AIC+AIV场景 |

---

## 六、FP8特殊处理

### 6.1 数据类型转换

**GetShapeWithDataType()函数**: 将字节大小转换为元素数

```cpp
uint64_t GetShapeWithDataType(uint64_t size, DataType dtype) {
    return size / GetSizeByDataType(dtype);
}

// FP8: 1字节/元素
// BF16: 2字节/元素
// FP16: 2字节/元素
```

**FP8优势**: 相同L0/L1空间下可容纳2倍元素

### 6.2 FP8场景base计算示例

**L0A**: 64KB
- FP8: 64K elements → baseM=128时 baseKa=512
- BF16: 32K elements → baseM=128时 baseKa=256

**结论**: FP8场景下 **baseK可更大**，减少K轴切分次数

---

## 七、代码位置索引

| 功能 | 文件 | 行号 |
|------|------|------|
| 场景判断 | quant_batch_matmul_v3_basic_tiling.cpp | 130-174 |
| ProcessBNZDecode | quant_batch_matmul_v3_basic_tiling.cpp | 733-781 |
| SetBase | quant_batch_matmul_v3_basic_tiling.cpp | 782-831 |
| GetBaseK | quant_batch_matmul_v3_basic_tiling.cpp | 653-670 |
| ModifyNZBase | quant_batch_matmul_v3_basic_tiling.cpp | 714-730 |
| CalcL1Tiling | quant_batch_matmul_v3_basic_tiling.cpp | 931-959 |
| DetermineCalcOrder | quant_batch_matmul_v3_basic_tiling.cpp | 850-880 |

---

## 八、关键常量定义

**位置**: `quant_batch_matmul_v3_basic_tiling.cpp:38-90`

```cpp
constexpr uint64_t BLOCK_CUBE = 16;
constexpr uint64_t ONE_BLK_SIZE = 32;
constexpr uint64_t BASIC_BLOCK_SIZE = 256*128;  // 32KB
constexpr uint64_t L0C_SIZE_256_KB = 262144;

const vector<uint64_t> ALL_BASE = {64,80,96,128,192,256,320,384,512};
const vector<uint64_t> INNER_AXIS_ALIGN_NZ_BASE = {64,96,128,160,192,256,320,384,512};
const vector<uint64_t> K_BASE = {1024,512,256,128,64,32};
```

---

## 九、总结

**CMCT框架QBMM输入FP8+WeightNZ场景Tiling计算要点**:

1. ✅ **场景识别**: M≤64, B NZ, K128对齐
2. ✅ **白名单优化**: baseK=128, baseN=256固定
3. ✅ **核数优化**: 尽可能用满核数 (≥80%)
4. ✅ **重复加载控制**: A全载≤96KB
5. ✅ **FP8优势**: baseK可更大，减少切分

**典型Tiling结果**:
- baseM: 32~128 (取决于M大小)
- baseN: 256~512 (NZ优化值)
- baseK: 128 (FP8典型值)
- usedCoreNum: min(核数, N/baseN)