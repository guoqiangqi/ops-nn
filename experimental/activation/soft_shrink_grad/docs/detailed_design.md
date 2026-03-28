# SoftShrinkGrad 算子详细设计

## 1. 总体架构

```
┌─────────────────────────────────────────────────┐
│  aclnnSoftShrinkGradCustom (自动生成)              │
├─────────────────────────────────────────────────┤
│  op_host/                                        │
│  ├─ soft_shrink_grad_def.cpp    (算子注册)        │
│  ├─ soft_shrink_grad_infershape.cpp (形状推导)    │
│  └─ arch32/soft_shrink_grad_tiling.cpp (Tiling)  │
├─────────────────────────────────────────────────┤
│  op_kernel/                                      │
│  ├─ arch32/soft_shrink_grad.h   (Kernel 实现)    │
│  └─ soft_shrink_grad_arch32.cpp (Kernel 入口)    │
└─────────────────────────────────────────────────┘
```

## 2. Kernel 设计

### 2.1 计算流程

```
CopyIn          Compute              CopyOut
┌──────┐    ┌──────────────┐    ┌───────┐
│gradOut├──→│              │    │       │
│  GM   │   │ Abs(self)    │    │result │
├──────┤   │   ↓           │──→│  GM   │
│ self  ├──→│ Compares(>λ) │    │       │
│  GM   │   │   ↓           │    └───────┘
└──────┘   │ Select(grad,0)│
            └──────────────┘
```

### 2.2 Compute 核心逻辑

```cpp
// 对所有 dtype 统一（fp32/fp16），无需类型提升
Abs(tmpLocal, selfLocal, alignedNum);                          // |self|
Compares(maskLocal, tmpLocal, lambd_, CMPMODE::GT, alignedNum); // |self| > λ
PipeBarrier<PIPE_V>();  // ① mask 就绪
Select(resultLocal, maskLocal, gradOutLocal, (T)0.0,
    SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);             // mask ? grad : 0
PipeBarrier<PIPE_V>();  // ② result 就绪
```

**Barrier 分析**：
- Abs → Compares：RAW 链式依赖（同 pipe 顺序），无需 barrier
- Compares → Select：Select 同时读 maskLocal + gradOutLocal，需 barrier ①
- Select → EnQue：需 barrier ②
- **总计：2 个 PipeBarrier**

### 2.3 数据对齐

```
alignedNum = ceil(currentNum / ALIGN_ELEM) × ALIGN_ELEM
ALIGN_ELEM = 256 / sizeof(T)
  fp32: 64 元素
  fp16: 128 元素
```

### 2.4 Buffer 规划

#### 队列 Buffer

| Buffer | 类型 | 大小 | 用途 |
|--------|------|------|------|
| gradOutputQueue | VECIN × BUFFER_NUM | ubFactor × sizeof(T) | 上游梯度 |
| selfQueue | VECIN × BUFFER_NUM | ubFactor × sizeof(T) | 前向输入 |
| gradInputQueue | VECOUT × BUFFER_NUM | ubFactor × sizeof(T) | 输出梯度 |

#### 临时 Buffer

| Buffer | 类型 | 大小 | 用途 |
|--------|------|------|------|
| tmpBuf | VECCALC | ubFactor × sizeof(T) | Abs 结果 |
| maskBuf | VECCALC | ceil(ubFactor/8) aligned 256B | Compares/Select 掩码 |

#### bufferNum 计算

fp32 和 fp16 的 buffer 结构完全相同（无类型提升）：

| 模式 | 公式 | bufferNum |
|------|------|-----------|
| 双缓冲 | 3×2 + 1(tmp) + 1(mask) | 8 |
| 单缓冲 | 3×1 + 1(tmp) + 1(mask) | 5 |

```
ubFactor = FloorAlign(ubSize / typeSize / bufferNum, alignUnit)
```

### 2.5 模板参数

| 参数 | 取值 | 说明 |
|------|------|------|
| T (D_T_X) | float / half | 数据类型 |
| BUFFER_MODE | 0 / 1 | 单缓冲 / 双缓冲 |

### 2.6 TilingKey 编码

```
TilingKey = D_T_X × 256 + BUFFER_MODE
```

| dtype | BUFFER_MODE | TilingKey |
|-------|-------------|-----------|
| fp32 (0) | 0 (single) | 0 |
| fp32 (0) | 1 (double) | 1 |
| fp16 (1) | 0 (single) | 256 |
| fp16 (1) | 1 (double) | 257 |

## 3. Tiling 设计

### 3.1 TilingData 结构

```cpp
struct SoftShrinkGradTilingData {
    int64_t totalNum;      // 元素总数
    int64_t blockFactor;   // 每核处理元素数
    int64_t ubFactor;      // 每次 UB 迭代元素数
    float   lambd;         // 收缩阈值 λ
};
// sizeof = 28 字节（含 4B padding 对齐到 32B）
```

### 3.2 多核切分

```
blockFactor = ceil(totalNum / coreNum)
usedCoreNum = ceil(totalNum / blockFactor)
```

### 3.3 UB 切分

```
typeSize = (dtype == fp32) ? 4 : 2
bufferNum = (totalNum > 1024) ? 8 : 5     // 双缓冲阈值
alignUnit = max(ubBlockSize, 256/sizeof(float))  // 64 元素
ubFactor = FloorAlign(FloorDiv(ubSize / typeSize, bufferNum), alignUnit)
```

### 3.4 Buffer 模式选择

```
totalNum > 1024 → 双缓冲 (BUFFER_MODE=1)
totalNum ≤ 1024 → 单缓冲 (BUFFER_MODE=0)
```

### 3.5 lambd 属性读取

```cpp
// 在 TilingFunc 中读取 Attr
const float* lambdPtr = context->GetAttrs()->GetAttrPointer<float>(0);
tiling->lambd = (lambdPtr != nullptr) ? *lambdPtr : 0.5f;
```

## 4. Host 设计

### 4.1 算子定义 (soft_shrink_grad_def.cpp)

```cpp
class SoftShrinkGradCustom : public OpDef {
    Input("grad_output")  // FLOAT, FLOAT16
    Input("self")         // FLOAT, FLOAT16
    Attr("lambd").AttrType(OPTIONAL).Float(0.5)
    Output("grad_input")  // FLOAT, FLOAT16
    AICore().AddConfig("ascend910b", ...)
};
```

### 4.2 形状推导 (soft_shrink_grad_infershape.cpp)

```
output_shape = input_shape[0]  (grad_output 的 shape)
```

### 4.3 输入校验

| 检查项 | 条件 |
|--------|------|
| shape 一致性 | grad_output.shape == self.shape |
| dtype 支持 | dtype ∈ {FLOAT, FLOAT16} |
| lambd 合法性 | lambd ≥ 0 |

## 5. 文件清单

### 5.1 源文件

```
soft_shrink_grad/
├── CMakeLists.txt
├── build.sh
├── op_graph/
│   └── soft_shrink_grad_proto.h
├── op_host/
│   ├── CMakeLists.txt
│   ├── soft_shrink_grad_def.cpp
│   ├── soft_shrink_grad_infershape.cpp
│   ├── soft_shrink_grad_tiling.h
│   └── arch32/
│       └── soft_shrink_grad_tiling.cpp
└── op_kernel/
    ├── CMakeLists.txt
    ├── soft_shrink_grad_arch32.cpp
    └── arch32/
        ├── soft_shrink_grad.h
        ├── soft_shrink_grad_tiling_data.h
        └── soft_shrink_grad_tiling_key.h
```

### 5.2 测试文件

```
tests/
├── ut/
│   ├── CMakeLists.txt
│   ├── run.sh
│   ├── cmake/BuildGoogleTest.cmake
│   ├── common/  (复用 UT 基础设施)
│   └── op_host/
│       ├── CMakeLists.txt
│       ├── test_op_host_main.cpp
│       ├── test_soft_shrink_grad_tiling.cpp
│       └── test_soft_shrink_grad_infershape.cpp
└── st/
    ├── CMakeLists.txt
    ├── run.sh
    └── test_aclnn_soft_shrink_grad.cpp
```

## 6. UT 测试设计

### 6.1 Tiling UT 用例

| 用例 | dtype | shape | lambd | 期望 TilingKey | 期望 TilingData |
|------|-------|-------|-------|---------------|----------------|
| fp32_double_buffer | fp32 | [32,64] (2048) | 0.5 | 1 | totalNum=2048, blockFactor=32, ubFactor=8192, lambd=0.5 |
| fp16_double_buffer | fp16 | [32,64] (2048) | 0.5 | 257 | totalNum=2048, blockFactor=32, ubFactor=16384, lambd=0.5 |
| fp32_single_buffer | fp32 | [4,8] (32) | 0.5 | 0 | totalNum=32, blockFactor=1, ubFactor=13056, lambd=0.5 |
| fp32_lambd_zero | fp32 | [32,64] (2048) | 0.0 | 1 | ..., lambd=0.0 |
| fp32_lambd_large | fp32 | [32,64] (2048) | 10.0 | 1 | ..., lambd=10.0 |

### 6.2 bufferNum 计算验证

```
fp32 double buffer: ubSize=262144, typeSize=4, bufferNum=8
  ubFactor = FloorAlign(262144/4/8, 64) = FloorAlign(8192, 64) = 8192

fp16 double buffer: ubSize=262144, typeSize=2, bufferNum=8
  ubFactor = FloorAlign(262144/2/8, 64) = FloorAlign(16384, 64) = 16384

fp32 single buffer: ubSize=262144, typeSize=4, bufferNum=5
  ubFactor = FloorAlign(262144/4/5, 64) = FloorAlign(13107, 64) = 13056
```

## 7. ST 测试设计

### 7.1 基础用例

| 用例 | dtype | shape | lambd | 说明 |
|------|-------|-------|-------|------|
| fp32_1d_1024 | fp32 | [1024] | 0.5 | 基础 1D |
| fp32_2d | fp32 | [32,64] | 0.5 | 基础 2D |
| fp16_1d_1024 | fp16 | [1024] | 0.5 | fp16 基础 |
| fp16_2d | fp16 | [32,64] | 0.5 | fp16 2D |

### 7.2 边界值用例

| 用例 | 关注点 |
|------|--------|
| self = ±λ 精确边界 | 边界条件（|self|=λ 时应为 0） |
| self 全在阈值内 | 全零输出 |
| self 全在阈值外 | 全 passthrough |
| lambd = 0 | 所有非零 self 都 passthrough |
| lambd 很大 | 大部分输出为 0 |

### 7.3 非对齐用例

| 用例 | size | 说明 |
|------|------|------|
| size=7 | 7 | 远小于对齐单位 |
| size=33 | 33 | 非 2 的幂 |
| size=1023 | 1023 | 单缓冲边界 -1 |
| size=1025 | 1025 | 双缓冲边界 +1 |

### 7.4 特殊值用例

| 用例 | 输入 | 预期 |
|------|------|------|
| self=±inf | |inf| > λ → True | grad_output |
| self=NaN | |NaN| > λ → False | 0 |
| gradOut=±inf, self 正常 | passthrough | ±inf |
| gradOut=NaN, self 正常 | passthrough | NaN |

### 7.5 Golden 函数

```cpp
float SoftShrinkGradGolden(float self, float lambd) {
    if (std::isnan(self)) return 0.0f;      // NaN: 比较全部为 False
    if (std::fabs(self) > lambd) return 1.0f; // |self| > λ
    return 0.0f;
}
// grad_input[i] = grad_output[i] * SoftShrinkGradGolden(self[i], lambd)
```
