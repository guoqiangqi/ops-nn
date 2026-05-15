# AdaptiveAvgPool2dGrad Small Kernel 完整实现指南

## 目录
- [实现目标](#实现目标)
- [前置准备](#前置准备)
- [完整实现流程](#完整实现流程)
- [关键技术详解](#关键技术详解)
- [代码实现细节](#代码实现细节)
- [常见错误与避坑指南](#常见错误与避坑指南)
- [测试验证](#测试验证)
- [参考文档](#参考文档)

---

## 实现目标

实现 **AdaptiveAvgPool2dGrad** 算子的 Small Kernel 版本，参照库上 `adaptive_avg_pool3d_grad_ncdhw_small_kernel` 实现。

### Small Kernel 特征
- **kernelSize < 256**：pooling窗口较小
- **NC较大（NC > 128）**：批次和通道数较大
- **复杂切分策略**：需要多策略搜索最优切分方案
- **3个Queue Buffer**：inputQue + transQue + transOutQue

---

## 前置准备

### 1. 环境准备
```bash
# 切换到ops_nn仓库
cd /mnt/workspace/gitCode/cann/ops-nn

# 查看分支
git branch

# 切换到master分支并拉取最新代码
git checkout master
git pull --rebase https://gitcode.com/cann/ops-nn.git master

# 创建新分支
git checkout -b adaptive_avg_pool2d_grad
```

### 2. 参照算子定位
```bash
# 查看参照算子目录结构
find pooling/adaptive_avg_pool3d_grad -type f | sort

# 关键文件：
# - op_kernel/arch35/adaptive_avg_pool3d_grad_struct.h  # Tiling数据结构
# - op_host/adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h  # Tiling头文件
# - op_host/adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp  # Tiling实现
# - op_kernel/arch35/adaptive_avg_pool3d_grad_ncdhw_small_kernel.h  # Kernel实现
```

---

## 完整实现流程

### Step 1: 创建算子目录结构

```bash
# 创建算子目录
mkdir -p pooling/adaptive_avg_pool2d_grad/{op_host,op_kernel/arch35,op_api,docs}

# 创建子目录
mkdir -p pooling/adaptive_avg_pool2d_grad/op_host/config/ascend910b
mkdir -p pooling/adaptive_avg_pool2d_grad/op_host/config/ascend910_93
mkdir -p pooling/adaptive_avg_pool2d_grad/op_host/config/ascend950
```

**目录结构**：
```
pooling/adaptive_avg_pool2d_grad/
├── CMakeLists.txt                      # 编译配置
├── op_host/
│   ├── adaptive_avg_pool2d_grad_def.cpp           # 算子定义
│   ├── adaptive_avg_pool2d_grad_infershape.cpp    # Shape推导
│   ├── adaptive_avg_pool2d_grad_tiling.h          # Tiling基类
│   ├── adaptive_avg_pool2d_grad_tiling_arch35.h   # Arch35 Tiling基类
│   ├── adaptive_avg_pool2d_grad_tiling_base_arch35.cpp  # Tiling基类实现
│   ├── adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.h   # Small Kernel Tiling头文件
│   ├── adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.cpp # Small Kernel Tiling实现
│   └── config/
│       ├── ascend910b/adaptive_avg_pool2d_grad_binary.json
│       ├── ascend910_93/adaptive_avg_pool2d_grad_binary.json
│       └── ascend950/adaptive_avg_pool2d_grad_binary.json
└── op_kernel/arch35/
    ├── adaptive_avg_pool2d_grad_struct.h          # Tiling数据结构
    ├── adaptive_avg_pool2d_grad_nchw_small_kernel.h  # Small Kernel实现
    └── adaptive_avg_pool2d_grad.cpp               # Kernel主文件
```

### Step 2: 【重要】注册全局Binary配置

**必须在全局配置文件中注册算子，否则无法编译生成binary！**

```bash
# 编辑全局配置文件
vim scripts/kernel/binary_config/ascendc_config.json
```

**添加配置**（在AdaptiveAvgPool2d之后）：
```json
{"name":"AdaptiveAvgPool2d", "compute_units": ["ascend950"], "auto_sync" : false},
{"name":"AdaptiveAvgPool2dGrad", "compute_units": ["ascend910b", "ascend910_93", "ascend950"], "auto_sync" : true},
{"name":"AddLora", "compute_units": ["ascend310p", "ascend910b"], "auto_sync":true},
```

**配置说明**：
- `name`：算子名称（必须与def.cpp中定义一致）
- `compute_units`：支持的平台列表
  - `ascend910b`：Atlas A2训练服务器
  - `ascend910_93`：Atlas A3训练服务器  
  - `ascend950`：Atlas 推理服务器
- `auto_sync`：是否自动同步binary（通常设置为true）

**参照**：
```json
{"name":"AdaptiveAvgPool3dGrad", "compute_units": ["ascend910b", "ascend910_93", "ascend950"], "auto_sync" : true},
```

---

## 关键技术详解

### 1. Small Kernel vs Big Kernel 关键差异

| 特性 | Small Kernel | Big Kernel |
|------|--------------|------------|
| **适用场景** | kernelSize < 256, NC > 128 | kernelSize >= 256 |
| **Buffer数量** | **3个Queue** | **2个Buffer** |
| **Buffer命名** | inputQue/transQue/transOutQue | gradInputBuffer/outputBuffer |
| **Input W维度** | **需要CeilAlign** | **不需要Align** |
| **CeilAlign规则** | **所有buffer都对齐到ubBlockSize** | 只gradInput对齐到32字节 |
| **切分策略** | **复杂多策略**（TrySplitNC + SplitAlignHW + SplitUnalignHW） | **简单切W** |
| **IsCapable条件** | kernelSize < 256 + NC阈值 + W阈值 | kernelSize >= 256 |

### 2. Buffer计算公式（Small Kernel正确方式）

```cpp
// ========== 输入Buffer ==========
// 计算输入Inner维度
hInputInner = CeilDiv(hOutputInner * gradInputH, gradOutputH) + 1;
wInputInner = CeilDiv(wOutputInner * gradInputW, gradOutputW) + 1;

// 【关键】对W维度align
wInputInnerAligned = CeilAlign(wInputInner, maxDataNumInOneBlock);

// 计算buffer大小
inputColNum = hInputInner * wInputInnerAligned;  // 使用align后的W
inputBytes = highAxisInner * inputColNum * inputBytes;  // 原dtype大小

// 【关键】CeilAlign到ubBlockSize
inputQueBufferSize = CeilAlign(inputBytes, ubBlockSize);

// ========== 中间转换Buffer（FP32优化）==========
// 计算输出Inner维度
wOutputInnerAligned = CeilAlign(wOutputInner, maxDataNumInOneBlock);
outputRowNum = hOutputInner * wOutputInnerAligned;
outputRowNumAligned = CeilAlign(outputRowNum, TRANS_ADDR_LEN);  // 16字节对齐

// 【优化】直接按FP32预留
outputBytes = outputRowNumAligned * highAxisInner * FLOAT32_SIZE;

// 取max(inputBytes, outputBytes)
transQueBufferSize = CeilAlign(max(inputBytes, outputBytes), ubBlockSize);

// ========== 输出Buffer（FP32优化）==========
// 【优化】直接按FP32预留，不需要单独compute buffer
transOutQueBufferSize = CeilAlign(outputBytes, ubBlockSize);

// ========== 总Buffer大小 ==========
totalBufferSize = BUFFER_NUM * (inputQue + transQue + transOutQue);
```

**优化点**：
- transQue和transOutQue **直接按FP32预留大小**
- 不需要额外的computeSrc/computeAccum buffer
- Kernel侧使用ReinterpretCast在Queue上进行FP32计算

### 3. 切分策略详解

#### 3.1 IsCapable判断条件

```cpp
bool AdaptiveAvgPool2dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();
    
    // 1. Format必须是NCHW
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
        return false;
    }

    // 2. 计算kernel size
    kernelH = CeilDiv(gradOutputH, gradInputH);
    kernelW = CeilDiv(gradOutputW, gradInputW);

    // 3. 【关键】Small Kernel判断条件
    // kernelSize < 256（Big Kernel是 >= 256）
    if (kernelH * kernelW >= KERNEL_SIZE_MAX) {
        return false;
    }
    
    // NC >= 128（Big Kernel无此限制）
    if (baseData.inputNCSize < HIGH_THRESHOLD) {
        return false;
    }
    
    // H*W >= 16（面积阈值）
    if (gradInputW * gradInputH < WINSIZE_THRESHOLD) {
        return false;
    }

    // 4. W维度阈值（根据dtype）
    if (inputData.inputDtype == ge::DT_FLOAT) {
        if (gradInputW < INPUTW_FLOAT_THRESHOLD) {  // >= 8
            return false;
        }
    } else {
        if (gradInputW < INPUTW_BFLOAT_THRESHOLD) {  // >= 16
            return false;
        }
    }

    // 5. 初始切分：NC切64或128，H/W切最小（1）
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;  // 64或128
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;

    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}
```

#### 3.2 多策略搜索算法

```cpp
void SearchBestTiling()
{
    // 【策略1】优先：固定H/W面，只切NC
    if (TrySplitNC()) {
        return;
    }

    // 【策略2】尝试：按kernel size对齐调整
    SplitAlignHW();
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return;
    }

    // 【策略3】最后：逐步减小H/W维度
    SplitUnalignHW();
}
```

**策略1 - TrySplitNC**：
```cpp
bool TrySplitNC()
{
    // 固定H/W面
    splitData.wOutputInner = gradOutputW;  // W切满
    splitData.hOutputInner = gradOutputH;  // H切满
    
    // 只切NC维度
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;  // 固定64或128
    
    return IsMeetUBSize() && IsMeetTargetCoreNum();
}
```

**策略2 - SplitAlignHW**：
```cpp
void SplitAlignHW()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    // 按kernel size调整切分
    while (splitData.hOutputInner > kernelH || splitData.wOutputInner > kernelW) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentAlignHW();  // 按kernel size减小
        } else {
            return;  // 找到满足条件的切分
        }
    }
}

void DynamicAdjustmentAlignHW()
{
    // 优先减小超过kernel size的维度
    if (splitData.hOutputInner > kernelH) {
        splitData.hOutputInner -= kernelH;
        return;
    }
    if (splitData.wOutputInner > kernelW) {
        splitData.wOutputInner -= kernelW;
        return;
    }
}
```

**策略3 - SplitUnalignHW**：
```cpp
void SplitUnalignHW()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    // 逐步减小维度
    while (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
        const int64_t oldH = splitData.hOutputInner;
        const int64_t oldW = splitData.wOutputInner;

        DynamicAdjustmentHW();  // 严格减小

        // 无法继续减小，退出
        if (oldH == splitData.hOutputInner && oldW == splitData.wOutputInner) {
            break;
        }
    }
}

void DynamicAdjustmentHW()
{
    // 使用ShrinkInnerStrict保证严格减小
    if (splitData.hOutputInner > LIMIT) {
        splitData.hOutputInner = ShrinkInnerStrict(gradOutputH, splitData.hOutputInner);
        return;
    }
    if (splitData.wOutputInner > LIMIT) {
        splitData.wOutputInner = ShrinkInnerStrict(gradOutputW, splitData.wOutputInner);
        return;
    }
}

// 【关键】保证inner严格变小，避免死循环
static inline int64_t ShrinkInnerStrict(int64_t total, int64_t curInner)
{
    if (curInner <= LIMIT) {
        return LIMIT;
    }

    const int64_t curOuter = CeilDiv(total, curInner);
    int64_t nextInner = CeilDiv(total, curOuter + 1);

    // 反推结果如果没有变小，就强制减1
    if (nextInner >= curInner) {
        nextInner = curInner - 1;
    }

    return std::max<int64_t>(static_cast<int64_t>(LIMIT), nextInner);
}
```

---

## 代码实现细节

### 1. Tiling数据结构定义

```cpp
// op_kernel/arch35/adaptive_avg_pool2d_grad_struct.h

namespace AdaptiveAvgPool2dGradOp {

#define TPL_SMALL_KERNEL 1

#define TPL_INT32 1
#define TPL_INT64 2

// 模板参数声明
ASCENDC_TPL_ARGS_DECL(AdaptiveAvgPool2dGrad,
    ASCENDC_TPL_UINT_DECL(TEMPLATE_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL),
    ASCENDC_TPL_DTYPE_DECL(INDEX_DTYPE, TPL_INT32, TPL_INT64),
    ASCENDC_TPL_BOOL_DECL(IS_CHANNEL_LAST, 0)
);

// 模板选择
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL),
        ASCENDC_TPL_DTYPE_SEL(INDEX_DTYPE, TPL_INT32, TPL_INT64),
        ASCENDC_TPL_BOOL_SEL(IS_CHANNEL_LAST, 0),
        ASCENDC_TPL_TILING_STRUCT_SEL(AdaptiveAvgPool2dNCHWGradSmallKernelTilingDataV35)
    )
);

// 【关键】Small Kernel Tiling数据结构
struct AdaptiveAvgPool2dNCHWGradSmallKernelTilingDataV35 {
    // 输入输出shape
    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    
    // NC维度切分
    int64_t highAxisInner = 0;
    int64_t highAxisTail = 0;
    int64_t highAxisOuter = 0;
    
    // H维度切分
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    
    // W维度切分
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    
    // Block切分
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t usedCoreNum = 0;
    
    // Buffer大小
    int64_t inputQueBufferSize = 0;    // 输入梯度buffer
    int64_t transQueBufferSize = 0;     // 中间转换buffer（FP32）
    int64_t transOutQueBufferSize = 0;  // 输出buffer（FP32）
};

} // namespace AdaptiveAvgPool2dGradOp
```

### 2. Binary配置文件

```json
{
    "op_type": "AdaptiveAvgPool2dGrad",
    "op_list": [
        {
            "bin_filename": "AdaptiveAvgPool2dGrad_bfloat16",
            "inputs": [
                {
                    "name": "y_grad",
                    "index": 0,
                    "dtype": "bfloat16",
                    "format": "ND",
                    "paramType": "required"
                },
                {
                    "name": "x",
                    "index": 1,
                    "dtype": "bfloat16",
                    "format": "ND",
                    "paramType": "required"
                }
            ],
            "outputs": [
                {
                    "name": "x_grad",
                    "index": 0,
                    "dtype": "bfloat16",
                    "format": "ND",
                    "paramType": "required"
                }
            ],
            "attrs": [
                {
                    "name": "data_format",
                    "dtype": "string",
                    "value": "NHWC"  // 【注意】2d用NHWC，3d用NDHWC
                }
            ]
        },
        // float16和float32配置类似...
    ]
}
```

### 3. Kernel实现要点

```cpp
// op_kernel/arch35/adaptive_avg_pool2d_grad_nchw_small_kernel.h

template <typename T, typename INDEX>
class AdaptiveAvgPool2dGradNCHWSmallKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR gradInput, GM_ADDR y, TPipe& pipe,
        const AdaptiveAvgPool2dNCHWGradSmallKernelTilingDataV35& tilingData);

private:
    // 【关键】3个Queue Buffer
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;     // 输入梯度
    TQue<QuePosition::VECOUT, BUFFER_NUM> transQue_;    // 中间转换（FP32）
    TQue<QuePosition::VECOUT, BUFFER_NUM> transOutQue_; // 输出（FP32）
    
    // 无需额外的compute buffer
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool2dGradNCHWSmallKernel<T, INDEX>::Init(...)
{
    // 解析tiling数据
    ParseTilingData(tilingData);
    
    // 初始化buffer
    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData.inputQueBufferSize);
    pipe_.InitBuffer(transQue_, BUFFER_NUM, tilingData.transQueBufferSize);
    pipe_.InitBuffer(transOutQue_, BUFFER_NUM, tilingData.transOutQueBufferSize);
    
    // 【优化】无需初始化computeSrc/computeAccum buffer
}

// FP32计算优化
template <typename T, typename INDEX>
__aicore__ inline void Compute()
{
    // 从transQue取出FP32数据
    LocalTensor<float> transLocal = transQue_.AllocTensor<float>();
    
    // FP32累积计算
    Duplicate(transLocal, 0.0f, count);  // FP32初始化
    // ... FP32 accumulate操作
    
    // Cast回原dtype
    LocalTensor<T> outputLocal = transLocal.ReinterpretCast<T>();
    Cast(outputLocal, transLocal, RoundMode::CAST_RINT, count);
    
    transOutQue_.EnQue(outputLocal);
}
```

---

## 常见错误与避坑指南

### ❌ 错误1：混淆Small Kernel和Big Kernel

**错误表现**：
```cpp
// 错误：使用Big Kernel的buffer命名和计算方式
splitData.gradInputBufferSize = CeilAlign(highAxis * inputPlaneSize * inputBytes, ALIGN_NUM);
splitData.outputBufferSize = highAxis * outputPlaneSize * FLOAT32_SIZE;

totalBufferSize = (gradInputBufferSize + outputBufferSize) * DOUBLE_BUFFER;
```

**正确做法**：
```cpp
// 正确：Small Kernel使用3个Queue，都要CeilAlign到ubBlockSize
splitData.inputQueBufferSize = CeilAlign(inputBytes, ubBlockSize);
splitData.transQueBufferSize = CeilAlign(max(inputBytes, outputBytes), ubBlockSize);
splitData.transOutQueBufferSize = CeilAlign(outputBytes, ubBlockSize);

totalBufferSize = BUFFER_NUM * (inputQue + transQue + transOutQue);
```

### ❌ 错误2：Input W维度不对齐

**错误表现**：
```cpp
// 错误：不对W align
const int64_t wInputInnerAligned = wInputInner;  // 没有CeilAlign
const int64_t inputColNum = hInputInner * wInputInnerAligned;
```

**正确做法**：
```cpp
// 正确：Small Kernel必须对W align
const int64_t wInputInnerAligned = CeilAlign(wInputInner, maxDataNumInOneBlock);
const int64_t inputColNum = hInputInner * wInputInnerAligned;
```

### ❌ 错误3：切分逻辑缺少Outer/Tail计算

**错误表现**：
```cpp
void DoUBTiling() {
    if (TrySplitNC()) {
        return;  // 错误：直接return，没有计算Outer/Tail
    }
    ...
}
```

**正确做法**：
```cpp
void DoUBTiling() {
    if (TrySplitNC()) {
        DoBufferCalculate();  // 计算buffer
        
        // 【必须】计算Outer/Tail
        splitData.wOutputOuter = CeilDiv(gradOutputW, splitData.wOutputInner);
        splitData.wOutputTail = ...;
        splitData.hOutputOuter = CeilDiv(gradOutputH, splitData.hOutputInner);
        splitData.hOutputTail = ...;
        splitData.highAxisOuter = CeilDiv(inputNCSize, splitData.highAxisInner);
        splitData.highAxisTail = ...;
        return;
    }
    ...
}
```

### ❌ 错误4：ShrinkInner函数不保证严格减小

**错误表现**：
```cpp
// 错误：可能导致死循环
int64_t nextInner = CeilDiv(total, curOuter + 1);
if (nextInner == curInner) {  // 相等时不处理
    return nextInner;
}
```

**正确做法**：
```cpp
// 正确：保证严格减小
int64_t nextInner = CeilDiv(total, curOuter + 1);
if (nextInner >= curInner) {  // 大于等于时强制减1
    nextInner = curInner - 1;
}
return std::max(LIMIT, nextInner);
```

### ❌ 错误5：IsCapable判断条件错误

**错误表现**：
```cpp
// 错误：使用Big Kernel的判断条件
if (kernelH * kernelW >= KERNEL_SIZE_MAX) {  // >= 256
    return true;  // Big Kernel
}
```

**正确做法**：
```cpp
// 正确：Small Kernel判断条件
if (kernelH * kernelW >= KERNEL_SIZE_MAX) {  // >= 256
    return false;  // Small Kernel要求 < 256
}
if (baseData.inputNCSize < HIGH_THRESHOLD) {  // NC < 128
    return false;  // Small Kernel要求NC >= 128
}
```

---

## 测试验证

### 1. 功能测试

```cpp
// 测试shape组合
// Case 1: 小kernel，大NC
input_shape: [128, 64, 224, 224]  // NC = 128*64 = 8192 > 128
output_shape: [128, 64, 56, 56]   // kernel = 4*4 = 16 < 256
✓ Small Kernel生效

// Case 2: 边界kernel size
input_shape: [64, 32, 128, 128]
output_shape: [64, 32, 16, 16]    // kernel = 8*8 = 64 < 256
✓ Small Kernel生效

// Case 3: 大kernel（触发Big Kernel或Simt）
input_shape: [32, 16, 32, 32]
output_shape: [32, 16, 1, 1]      // kernel = 32*32 = 1024 >= 256
✗ Small Kernel不生效（应回退到其他实现）
```

### 2. Buffer大小验证

```cpp
// 验证buffer计算是否正确
// Input: [128, 64, 224, 224], Output: [128, 64, 56, 56]
// kernelH = 4, kernelW = 4, NC = 8192

// 初始切分
highAxisInner = 128 (proDataNumInOneBeatT2)
hOutputInner = 1
wOutputInner = 1

// Buffer计算
hInputInner = CeilDiv(1*224, 56) + 1 = 5
wInputInner = CeilDiv(1*224, 56) + 1 = 5
wInputInnerAligned = CeilAlign(5, 16) = 16

inputColNum = 5 * 16 = 80
inputBytes = 128 * 80 * 2 = 20480 (FP16)
inputQueBufferSize = CeilAlign(20480, 512) = 20480

✓ 符合预期
```

### 3. 切分逻辑验证

```cpp
// 验证Outer/Tail计算
// gradOutputW = 56, wOutputInner = 14

wOutputOuter = CeilDiv(56, 14) = 4
wOutputTail = 56 % 14 = 0 ? 14 : 56 % 14 = 14

// 验证Core切分
// totalBaseBlockNum = highAxisOuter * hOutputOuter * wOutputOuter
totalBaseBlockNum = 64 * 56 * 4 = 14336
normalCoreProcessNum = CeilDiv(14336, 48) = 299
usedCoreNum = CeilDiv(14336, 299) = 48

✓ 切分合理
```

---

## 参考文档

### 1. 库上参照算子
- **3d Small Kernel**：`pooling/adaptive_avg_pool3d_grad/op_host/adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp`
- **3d Kernel实现**：`pooling/adaptive_avg_pool3d_grad/op_kernel/arch35/adaptive_avg_pool3d_grad_ncdhw_small_kernel.h`

### 2. 关键代码位置
```
pooling/adaptive_avg_pool3d_grad/
├── op_host/
│   ├── adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h    (Line 94-153)
│   └── adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp  (Line 76-127, 129-262)
└── op_kernel/arch35/
    ├── adaptive_avg_pool3d_grad_struct.h                       (Line 74-102)
    └── adaptive_avg_pool3d_grad_ncdhw_small_kernel.h           (Line 228-616)
```

### 3. 关键差异对照
| 项目 | 3d Small Kernel | 2d Small Kernel |
|------|-----------------|-----------------|
| 维度 | NCDHW (5D) | NCHW (4D) |
| D维度 | 有dInputInner/dOutputInner | **无D维度** |
| H/W维度 | 有hInputInner/wInputInner | 有hInputInner/wInputInner |
| Buffer结构 | 相同（3个Queue） | 相同（3个Queue） |
| 切分策略 | 相同（多策略） | 相同（多策略） |

---

## 总结

实现AdaptiveAvgPool2dGrad Small Kernel的关键要点：

1. **实现类型**：明确是Small Kernel（kernelSize < 256, NC > 128），不是Big Kernel
2. **Buffer结构**：3个Queue（inputQue + transQue + transOutQue），所有都要CeilAlign到ubBlockSize
3. **Buffer优化**：transQue和transOutQue直接按FP32预留，无需额外compute buffer
4. **Input W维度**：必须CeilAlign（Small Kernel关键特征）
5. **切分策略**：多策略搜索（TrySplitNC → SplitAlignHW → SplitUnalignHW）
6. **Outer/Tail**：所有切分路径都要计算Outer/Tail值
7. **严格减小**：ShrinkInnerStrict保证死循环安全
8. **参照实现**：完全参照3d small kernel，去掉D维度即可

---

**文档版本**: v1.0
**最后更新**: 2026-05-14
**维护者**: ops_nn团队