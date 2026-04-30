# DataFormatDimMap 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | DataFormatDimMap |
| 算子类别 | Elementwise |
| 支持数据类型 | int32, int64 |
| **目标芯片** | Ascend950DT / Ascend950PR |
| **目标架构** | arch35 (DAV_3510) |

### 1.2 算子功能

将源数据格式中的维度索引映射到目标数据格式中的对应维度索引。Host 侧根据 src_format/dst_format 字符串构建映射表，Kernel 侧对每个元素执行取模 + 查表。

### 1.3 数学公式

设源格式长度为 $N$（$N \in \{4, 5\}$），构建映射表 $\text{dst\_idx}$：

$$\text{dst\_idx}[i] = j, \quad \text{其中} \quad \text{dst\_format}[j] = \text{src\_format}[i]$$

对每个元素 $x_k$：

$$y_k = \text{dst\_idx}[(x_k + N) \bmod N]$$

### 1.4 编程框架选择

**选择：手写 AscendC**（非 atvoss）

**理由**：虽然本算子是 elementwise 且目标芯片为 DAV_3510（满足 atvoss 适用条件），但核心计算是"取模 + 查表"，不属于 atvoss 内置 Vec 操作（Add/Mul/Abs/Exp 等）。atvoss DAG 中没有整数取模或按索引查表的内置操作，需要自定义 VF（Custom Vector Function），而本算子逻辑极其简单，手写 AscendC 更直接高效。

---

## 2. 架构设计

### 2.1 逻辑视图

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露两段式调用接口 | `aclnn_data_format_dim_map.h/.cpp`, `data_format_dim_map.h/.cpp` |
| **op_host** | Host 侧：算子定义、格式字符串解析、映射表构建、Tiling 切分 | `data_format_dim_map_def.cpp`, `arch35/data_format_dim_map_tiling.cpp` |
| **op_kernel** | Kernel 侧：数据搬运 + 查表映射计算 | `data_format_dim_map_arch35.cpp`, `arch35/data_format_dim_map.h` |
| **op_graph** | 图模式适配 | `data_format_dim_map_proto.h` |

### 2.2 开发视图

```
data_format_dim_map/
├── CMakeLists.txt
├── build.sh
├── op_host/
│   ├── data_format_dim_map_def.cpp
│   ├── data_format_dim_map_infershape.cpp
│   └── arch35/
│       └── data_format_dim_map_tiling.cpp
├── op_kernel/
│   ├── data_format_dim_map_arch35.cpp
│   └── arch35/
│       ├── data_format_dim_map.h
│       ├── data_format_dim_map_tiling_data.h
│       └── data_format_dim_map_tiling_key.h
├── op_api/
│   ├── aclnn_data_format_dim_map.h
│   ├── aclnn_data_format_dim_map.cpp
│   ├── data_format_dim_map.h
│   └── data_format_dim_map.cpp
├── op_graph/
│   └── data_format_dim_map_proto.h
├── examples/
│   ├── test_aclnn_data_format_dim_map.cpp
│   └── test_geir_data_format_dim_map.cpp
└── tests/
    ├── ut/
    └── st/
```

### 2.3 运行视图

```
aclnnDataFormatDimMapGetWorkspaceSize()
  ├── 解析 src_format / dst_format 字符串
  ├── 构建扩展映射表 expanded_table[2N]
  ├── 计算 Tiling 参数（多核切分、UB 切分）
  └── 将映射表 + Tiling 参数写入 TilingData

aclnnDataFormatDimMap()
  └── NPU Device 执行
      ├── 读取 TilingData（含映射表 indValues_）
      ├── 循环处理每个 tile：
      │   ├── DataCopyPad: GM(x) → UB(input)
      │   ├── Cast(int→float) → Adds(+N) → Muls(1/N) → Floor → Muls(N) → Sub → 取模结果
      │   ├── Duplicate + Compares + Select 链式嵌套 → 映射结果
      │   ├── Cast(float→int) → output
      │   └── DataCopyPad: UB(output) → GM(y)
      └── 完成
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 两段式接口 aclnnDataFormatDimMapGetWorkspaceSize + aclnnDataFormatDimMap |
| **图模式调用** | GE IR 构图，REG_OP(DataFormatDimMap) |

---

## 3. 实现方案

### 3.1 核心设计决策：全向量化计算

**关键洞察**：参考 CANN 内置 TBE 实现 `data_format_dim_map.py`，采用纯向量计算路径，消除所有 SetValue/GetValue 标量操作。

**扩展映射表**：在 Host 侧构建大小为 2N 的扩展表：
```
expanded_table[i] = dst_idx[i % N], i ∈ [0, 2N)
```

**向量取模**（将输入从 [-N, N) 映射到 [0, N)）：
```
Cast: int32/int64 → float
Adds: +N
Muls: *(1.0/N)
Floor: 向下取整
Muls: *N
Sub: → data_mod ∈ [0, N)
```

**向量映射**（嵌套 Compares + Select 实现查表）：
```
result = Duplicate(ind[N-1])
for i = N-2 downto 0:
    mask = Compares(data_mod, float(i), EQ)
    tmp = Duplicate(ind[i])
    result = Select(mask, tmp, result)  // mask=1选tmp, mask=0保持result
Cast: result float → int32/int64
```

### 3.2 模板划分总览

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T_X | DATATYPE | {C_DT_INT32, C_DT_INT64} | 输入数据类型 |

| 模板 | 模板参数 | 适用场景 | 计算方式 |
|-----|---------|---------|---------|
| 模板一 | `D_T_X=C_DT_INT32` | int32 输入 | 全向量化(Cast+Adds+Floor+Compares+Select) |
| 模板二 | `D_T_X=C_DT_INT64` | int64 输入 | 全向量化(Cast+Adds+Floor+Compares+Select) |

### 3.3 TilingData 结构体

**文件位置**：`op_kernel/arch35/data_format_dim_map_tiling_data.h`

```cpp
struct DataFormatDimMapTilingData {
    int64_t totalNum = 0;        // 总元素数量
    int64_t blockFactor = 0;     // 每个核处理的元素数量
    int64_t ubFactor = 0;        // 每次 UB 循环处理的元素数量
    int32_t formatLen = 0;       // 格式长度 N (4 or 5)
    int32_t expandedTable[10];   // 扩展映射表，最大 2*5=10 个元素
                                 // expandedTable[i] = dst_idx[i % N], i ∈ [0, 2N)
};
```

### 3.4 TilingKey 定义

**文件位置**：`op_kernel/arch35/data_format_dim_map_tiling_key.h`

```cpp
ASCENDC_TPL_ARGS_DECL(DataFormatDimMap,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_INT32, C_DT_INT64, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_INT32)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_INT64)
    ),
);
```

### 3.5 统一实现方案（int32/int64 共用，全向量化）

#### 3.5.1 触发条件

所有输入场景均使用同一 Kernel 实现，通过模板参数 D_T_X 区分数据类型。统一使用双缓冲 + 全向量计算。

#### 3.5.2 Host 侧 Tiling

**文件**: `op_host/arch35/data_format_dim_map_tiling.cpp`

**核心逻辑**：
```cpp
static ge::graphStatus DataFormatDimMapTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize; int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);

    // 2. 获取输入 shape 和 dtype
    auto inputShape = EnsureNotScalar(context->GetInputShape(0)->GetStorageShape());
    int64_t totalIdx = inputShape.GetShapeSize();
    ge::DataType dataType = context->GetInputDesc(0)->GetDataType();

    // 3. 获取 src_format / dst_format 属性
    const char* srcFormat = context->GetAttrs()->GetStr(0);
    const char* dstFormat = context->GetAttrs()->GetStr(1);
    int32_t formatLen = strlen(srcFormat);

    // 4. 构建扩展映射表（含排列合法性校验）
    int32_t expandedTable[10] = {0};
    for (int i = 0; i < formatLen; i++) {
        bool found = false;
        for (int j = 0; j < formatLen; j++) {
            if (dstFormat[j] == srcFormat[i]) {
                expandedTable[i] = j;
                found = true;
                break;
            }
        }
        // found == false 时返回错误
    }
    for (int i = 0; i < formatLen; i++) {
        expandedTable[formatLen + i] = expandedTable[i];
    }

    // 5. 计算 Tiling 参数（统一向量路径）
    int64_t typeSize = (dataType == ge::DT_INT64) ? 8 : 4;
    int64_t ubBlockSize = GetUbBlockSize(context);

    tiling->totalNum = totalIdx;
    tiling->blockFactor = CeilAlign(CeilDiv(totalIdx, coreNum), ubBlockSize);

    // UB 预算：inputQueue(2) + outputQueue(2) + castBuf + modBuf + tmpBuf + resultBuf + cmpBuf
    // = 4 * typeSize + 4 * sizeof(float) + 1 字节/元素
    int64_t bytesPerElement = 4 * typeSize + 4 * 4 + 1;
    tiling->ubFactor = FloorAlign(ubSize / bytesPerElement, ubBlockSize);

    // 6. 设置 TilingKey（仅 dtype）
    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX);
    return ge::GRAPH_SUCCESS;
}
```

#### 3.5.3 Kernel 侧实现

**Kernel 入口** (`op_kernel/data_format_dim_map_arch35.cpp`):
```cpp
template <typename D_T_X>
__global__ __aicore__ void data_format_dim_map(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(DataFormatDimMapTilingData);
    GET_TILING_DATA_WITH_STRUCT(DataFormatDimMapTilingData, tilingData, tiling);
    NsDataFormatDimMap::DataFormatDimMap<D_T_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
```

**Kernel 类** (`op_kernel/arch35/data_format_dim_map.h`):
```cpp
template <typename T>
class DataFormatDimMap {
    static constexpr int32_t BUFFER_NUM = 2;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                 const DataFormatDimMapTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGM;

    TBuf<QuePosition::VECCALC> castBuf;     // int→float 中间结果
    TBuf<QuePosition::VECCALC> modBuf;      // 取模结果
    TBuf<QuePosition::VECCALC> tmpBuf;      // Floor 中间结果 / Duplicate 临时
    TBuf<QuePosition::VECCALC> cmpBuf;      // Compares 比特掩码
    TBuf<QuePosition::VECCALC> resultBuf;   // Select 累积结果

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int32_t formatLen_ = 0;
    int32_t indValues_[10] = {0};  // 映射表值（从 TilingData 复制）
};
```

**Compute 核心逻辑（全向量化）**：
```cpp
__aicore__ inline void Compute(int64_t currentNum)
{
    auto inputLocal = inputQueue.DeQue<T>();
    auto outputLocal = outputQueue.AllocTensor<T>();
    auto castLocal = castBuf.Get<float>();
    auto modLocal = modBuf.Get<float>();
    auto tmpLocal = tmpBuf.Get<float>();
    auto cmpLocal = cmpBuf.Get<uint8_t>();
    auto resultLocal = resultBuf.Get<float>();
    int32_t count = static_cast<int32_t>(currentNum);

    // Step 1: Cast input to float
    if constexpr (sizeof(T) == 8) {
        auto tmpI32 = castBuf.Get<int32_t>();
        Cast(tmpI32, inputLocal, RoundMode::CAST_NONE, count);   // int64→int32
        Cast(castLocal, tmpI32, RoundMode::CAST_RINT, count);    // int32→float
    } else {
        Cast(castLocal, inputLocal, RoundMode::CAST_RINT, count);
    }

    // Step 2: 向量取模 ((x + N) % N) → modLocal ∈ [0, N)
    float fN = static_cast<float>(formatLen_);
    float invN = 1.0f / fN;
    Adds(modLocal, castLocal, fN, count);
    Muls(tmpLocal, modLocal, invN, count);
    Floor(tmpLocal, tmpLocal, count);
    Muls(tmpLocal, tmpLocal, fN, count);
    Sub(modLocal, modLocal, tmpLocal, count);

    // Step 3: 嵌套 Compares + Select 映射
    Duplicate(resultLocal, static_cast<float>(indValues_[formatLen_ - 1]), count);
    for (int32_t i = formatLen_ - 2; i >= 0; i--) {
        Compares(cmpLocal, modLocal, static_cast<float>(i), CMPMODE::EQ, count);
        Duplicate(tmpLocal, static_cast<float>(indValues_[i]), count);
        Select(resultLocal, cmpLocal, tmpLocal, resultLocal,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    }

    // Step 4: Cast float → T
    if constexpr (sizeof(T) == 8) {
        auto tmpI32 = castBuf.Get<int32_t>();
        Cast(tmpI32, resultLocal, RoundMode::CAST_RINT, count);
        Cast(outputLocal, tmpI32, RoundMode::CAST_NONE, count);
    } else {
        Cast(outputLocal, resultLocal, RoundMode::CAST_RINT, count);
    }

    outputQueue.EnQue(outputLocal);
    inputQueue.FreeTensor(inputLocal);
}
```

#### 3.5.4 API 映射

| 计算步骤 | Ascend C API | 平台验证 | 约束说明 |
|---------|-------------|---------|---------|
| 数据搬入 | `DataCopyPad<T>` | DAV_3510: int32_t/int64_t | 32B 对齐，GM→UB |
| 类型转换 | `Cast` | DAV_3510: int32→float, int64→int32, float→int32 | RoundMode |
| 加偏移 | `Adds<float>` | DAV_3510: float | +N 偏移 |
| 乘倒数 | `Muls<float>` | DAV_3510: float | *(1/N) |
| 向下取整 | `Floor<float>` | DAV_3510: float | 仅 half/float |
| 向量减法 | `Sub<float>` | DAV_3510: float | 取模结果 |
| 标量比较 | `Compares<float>` | DAV_3510: float | tensor vs scalar, EQ |
| 条件选择 | `Select` mode2 | DAV_3510: float | VSEL_TENSOR_TENSOR_MODE |
| 常量填充 | `Duplicate<float>` | DAV_3510: float | 填充映射值 |
| 数据搬出 | `DataCopyPad<T>` | DAV_3510: int32_t/int64_t | 32B 对齐，UB→GM |

#### 3.5.5 API 验证记录

| API 名称 | 官方文档路径 | 验证状态 | 备注 |
|---------|-------------|---------|------|
| DataCopyPad | `DataCopyPad(ISASI).md` | 已验证 | Ascend950 支持 int32_t/int64_t |
| Cast | `Cast.md` | 已验证 | int32→float, int64→int32, float→int32, float→int64 |
| Adds | `Adds.md` | 已验证 | Ascend950 支持 float |
| Muls | `Muls.md` | 已验证 | Ascend950 支持 float |
| Floor | `Floor.md` | 已验证 | 仅 half/float，需先 Cast 到 float |
| Sub | `Sub.md` | 已验证 | Ascend950 支持 float |
| Compares | `Compares.md` | 已验证 | tensor vs scalar，Ascend950 支持 float EQ |
| Select | `Select.md` | 已验证 | mode2 (VSEL_TENSOR_TENSOR_MODE)，Ascend950 支持 |
| Duplicate | `Duplicate.md` | 已验证 | Ascend950 支持 float/int32 |

**验证检查清单**：
- [x] 已确认所有 API 在目标芯片架构（DAV_3510）上可用
- [x] 已确认 API 支持所需的数据类型
- [x] 已确认 CompareScalar 不支持 Ascend950，改用 Compares
- [x] 已确认 Floor 仅支持 half/float，需先 Cast
- [x] 已确认 int64 路径通过两步 Cast (int64→int32→float) 安全转换（值域 [-5,5)）

#### 3.5.6 数据流设计

```
1. Init: 从 TilingData 读取 expandedTable → indValues_[] 成员变量
2. 循环处理每个 tile:
   a. DataCopyPad: GM(x + offset) → UB(inputLocal)
   b. Cast(int→float) → Adds(+N) → Muls(1/N) → Floor → Muls(N) → Sub → modLocal
   c. Duplicate(ind[N-1]) → 循环 Compares(EQ) + Select → resultLocal
   d. Cast(float→int) → outputLocal
   e. DataCopyPad: UB(outputLocal) → GM(y + offset)
```

#### 3.5.7 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB** | `ubFactor * sizeof(T) * 2` | 双缓冲输入 |
| **输出 UB** | `ubFactor * sizeof(T) * 2` | 双缓冲输出 |
| **castBuf** | `ubFactor * sizeof(float)` | int→float 中间结果 |
| **modBuf** | `ubFactor * sizeof(float)` | 取模结果 |
| **tmpBuf** | `ubFactor * sizeof(float)` | Floor 中间 / Duplicate 临时 |
| **resultBuf** | `ubFactor * sizeof(float)` | Select 累积结果 |
| **cmpBuf** | `Align32(ubFactor / 8)` | Compares 比特掩码 |
| **indValues_** | 类成员变量, 10 * sizeof(int32_t) = 40B | 映射表，不占 UB |
| **Workspace** | 0 | 不需要 GM workspace |

#### 3.5.8 UB 容量验证

| 平台 | 总 UB | 可用 |
|------|-------|------|
| DAV_3510 | 248 KB | 248 KB |

**每元素字节数**：
- int32: `4*sizeof(int32) + 4*sizeof(float) + 1 = 4*4 + 4*4 + 1 = 33`
- int64: `4*sizeof(int64) + 4*sizeof(float) + 1 = 4*8 + 4*4 + 1 = 49`

ubFactor = FloorAlign(ubSize / bytesPerElement, ubBlockSize)

Buffer 总和 << 248 KB。

---

## 4. 性能优化

### 4.1 并行策略

- 多核切分：按总元素数均分到所有 AI Core，每核处理 blockFactor 个元素
- 使用 `GetBlockDim()` 动态获取核数，禁止写死
- blockFactor 按 DMA 最小粒度 32B 对齐，防止相邻核数据覆盖

### 4.2 流水线设计

- 双缓冲（BUFFER_NUM=2），CopyIn/Compute/CopyOut 三级流水
- Compute 使用全向量化计算：Cast + Adds + Floor + Compares + Select

### 4.3 向量计算设计

**取模路径**（统一 float 计算）：
1. `Cast(int→float)` — int32 直接 Cast，int64 先截断到 int32 再 Cast（值域 [-5,5) 安全）
2. `Adds(+N)` → `Muls(1/N)` → `Floor` → `Muls(N)` → `Sub` — 得到 `data_mod ∈ [0, N)`

**映射路径**（嵌套 Compares + Select）：
1. `Duplicate(ind[N-1])` — 默认值
2. 循环 `i = N-2 downto 0`：`Compares(EQ, float(i))` + `Duplicate(ind[i])` + `Select(mode2)`
3. `Cast(float→int)` — 输出

---

## 5. 风险评估

### 5.1 API 风险

- **低风险**：所用 API（DataCopyPad, Cast, Adds, Muls, Floor, Sub, Compares, Select, Duplicate）均为基础向量 API，Ascend950 稳定支持
- int64 路径通过两步 Cast (int64→int32→float) 转换，值域 [-5,5) 安全

### 5.2 精度风险

- **无风险**：输入值域极小 ([-5,5))，float 精确表示整数，取模和映射结果精确
- 向量取模使用 Floor 而非截断，对负数也正确

### 5.3 应对措施

- 全向量化路径已验证所有 API 在 Ascend950 可用
- 无需标量 fallback

---

## 6. 交付件清单

| 类型 | 文件 | 说明 |
|------|------|------|
| Host 定义 | `op_host/data_format_dim_map_def.cpp` | 算子原型注册 |
| Host InferShape | `op_host/data_format_dim_map_infershape.cpp` | Shape 推导（输出=输入） |
| Host Tiling | `op_host/arch35/data_format_dim_map_tiling.cpp` | Tiling 计算 + 映射表构建 |
| Kernel 入口 | `op_kernel/data_format_dim_map_arch35.cpp` | 模板分发 |
| Kernel 实现 | `op_kernel/arch35/data_format_dim_map.h` | Kernel 类 |
| TilingData | `op_kernel/arch35/data_format_dim_map_tiling_data.h` | TilingData 结构 |
| TilingKey | `op_kernel/arch35/data_format_dim_map_tiling_key.h` | 模板参数定义 |
| L2 API | `op_api/aclnn_data_format_dim_map.h/.cpp` | ACLNN 接口 |
| L0 API | `op_api/data_format_dim_map.h/.cpp` | 内部实现 |
| 图模式 | `op_graph/data_format_dim_map_proto.h` | IR 原型 |
| 调用示例 | `examples/test_aclnn_data_format_dim_map.cpp` | ACLNN 调用示例 |
| 调用示例 | `examples/test_geir_data_format_dim_map.cpp` | GE IR 调用示例 |
| UT | `tests/ut/` | 单元测试 |
| ST | `tests/st/` | 系统测试 |
| 构建 | `CMakeLists.txt`, `build.sh` | 构建脚本 |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| 迭代一 | 骨架穿刺 | 标量路径(单缓冲) + int32 | Host Tiling UT + Kernel 基础 UT | L0 标准用例（基础 shape + int32） |
| 迭代二 | 策略完善 | 向量路径(双缓冲) + int32 | Tiling 分支覆盖 | 多 shape 用例（int32） |
| 迭代三 | 规格完整 | 全 dtype (int32+int64) + 边界处理 | 全覆盖用例 | 全 dtype + 边界 + 5维格式 |
| 迭代四 | 全向量化 | 消除 SetValue/GetValue，统一向量计算路径 | 更新 UT 移除 BUFFER_MODE | 复用已有 ST |

---

## 8. 需求追溯

| 需求项 | 需求文档章节 | 设计方案对应 |
|--------|------------|------------|
| int32/int64 数据类型 | 4.3 | 3.2 模板参数 D_T_X |
| 格式字符串解析 | 8.4 | 3.5.2 Host Tiling 映射表构建 |
| 二进制一致精度 | 4.4 | 整数运算，天然满足 |
| ACLNN 两段式接口 | 5.1 | 2.1 op_api 模块 |
| GE IR 调用 | 6 | 2.1 op_graph 模块 |
| 32 字节对齐 | 8.2 | 3.5.7 DataCopyPad 对齐 |
| 空 Tensor 支持 | 5.3 | Host 侧 totalNum==0 时直接返回 |

---

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|-----|---------|---------|-------|
| v2.0 | 全向量化改造：消除 BUFFER_MODE 和 SetValue/GetValue，统一 Cast+Adds+Floor+Compares+Select 向量计算路径 | 2026-04-23 | CANNBot |
| v1.1 | 根据用户反馈：数据量<1024用标量查表，>=1024用向量计算(Adds+Muls+Gather) | 2026-04-21 | CANNBot |
| v1.0 | 初始版本 | 2026-04-20 | CANNBot |
