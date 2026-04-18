# AdamApplyOneWithDecay算子AscendC实现设计文档

## 一、 需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 AdamApplyOneWithDecay算子实现优化

基于AdamApplyOneWithDecay算子历史TBE版本使用AscendC编程语言在910B芯片上进行优化替换
AdamApplyOneWithDecay算子（TBE）实现路径和相关API路径

- TBE实现路径（910B芯片原版）:
   静态实现： `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/adam_apply_one_with_decay.py`
   动态实现： `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/adam_apply_one_with_decay.py`
   adam_apply_one_with_decay没有DSL api入口，因为它不是 TBE 框架提供的基础 DSL API，而是一个自定义组合算子。
- 950芯片AscendC实现路径（atvoss DAG框架）: `ops-nn/optim/adam_apply_one_with_decay/op_kernel/arch35/adam_apply_one_with_decay_dag.h`
- 950芯片AscendC编译入口: `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/dynamic/adam_apply_one_with_decay_apt.py`

#### 1.2.2 AdamApplyOneWithDecay算子现状分析

通过对AdamApplyOneWithDecay算子910B芯片TBE版本的功能分析，当前支持的能力如下：

- 使用Python DSL定义计算，通过`tvm.placeholder`创建输入占位符
- `adam_apply_one_with_decay_compute`函数中组合基础算子：`vmul`(平方)、`vmul`(乘)、`vadd`(加)、`vsqrt`(开方)、`vdiv`(除)、`vsub`(减)
- fp16输入时，sqrt_compute中通过`cast_to`提升精度到float32再计算`vsqrt`，之后cast回float16
- 使用`classify`自动分类输入shape模式（`ELEWISE_WITH_BROADCAST`）
- 使用`auto_schedule`自动调优，框架自动处理分核、UB切分、双缓冲
- 通过`broadcast_shapes` + `tbe.broadcast`处理输入间的广播

TBE算子的整体流程图如下图所示:
![nn_adam_apply_one_with_decay_docs_tbe.png](https://raw.gitcode.com/user-images/assets/7665709/7b05dcda-5bd2-479e-a639-00832ab39068/nn_adam_apply_one_with_decay_docs_tbe.png 'nn_adam_apply_one_with_decay_docs_tbe.png')

## 二、 需求分析

### 2.1 外部组件依赖

不涉及外部组件适配

### 2.2 内部适配模块

该算子支持 aclnn 接口（自动生成 aclnn 接口），需要适配 op_host、tiling、kernel 模块。

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
|--|--|--|--|--|--|
| input0 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入0（gradient，梯度） |
| input1 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入1（v，二阶矩） |
| input2 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入2（m，一阶矩） |
| input3 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入3（param，参数） |
| input4 | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：学习率lr |
| mul0_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：beta1 |
| mul1_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：1-beta1 |
| mul2_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：beta2（二阶矩衰减率） |
| mul3_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：1-beta2（v的更新系数） |
| mul4_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：weight_decay |
| add2_y | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：epsilon |
| output0 | 输出 | bf16/fp16/fp32 | ND | 广播后shape | 输出0（v_new，更新后的二阶矩） |
| output1 | 输出 | bf16/fp16/fp32 | ND | 广播后shape | 输出1（m_new，更新后的一阶矩） |
| output2 | 输出 | bf16/fp16/fp32 | ND | 广播后shape | 输出2（param_new，更新后的参数） |

- 相关约束:
    - 所有输入输出数据类型必须一致
    - input0与input1广播得到output0的shape
    - input0与input2广播得到output1的shape
    - input2与input3广播得到output2的shape
    - input4/mul0_x-mul4_x/add2_y为标量输入（shape为[1]或标量）
    - 支持 Atlas 800I/T A2（ascend910b）

## 三、 需求详细设计

### 3.1 使能方式

| 上层框架 | 涉及的框架 |
|---------|---------|
| **TF训练/推理** | - |
| **PyTorch训练/推理** | - |
| **ATC推理** | - |
| **Aclnn直调** | √ |
| **OPAT调优** | - |
| **SGAT子图切分** | - |

### 3.2 需求总体设计

#### 3.2.1 host侧设计

##### 3.2.1.1 分核策略

参考库上类似算子softsign，将总元素数均分到各AI Core

```
totalNum: 总元素个数
coreNum: AI Core总数
usedCoreNum: 实际使用的核数

分核逻辑：
blockFactor = CeilDiv(totalNum, coreNum)
usedCoreNum = CeilDiv(totalNum, blockFactor)
```

##### 3.2.1.2 数据分块和内存优化策略

UB总空间减去各buffer占用，根据数据类型和是否开启Double Buffer计算单次可处理的元素数。

**float32（直接计算路径）**：

| Buffer | 数量 | 单位大小 | 说明 |
|--------|:----:|--------|------|
| input0Queue | BUFFER_NUM | 4B | 广播张量输入0 |
| input1Queue | BUFFER_NUM | 4B | 广播张量输入1 |
| input2Queue | BUFFER_NUM | 4B | 广播张量输入2 |
| input3Queue | BUFFER_NUM | 4B | 广播张量输入3 |
| output0Queue | BUFFER_NUM | 4B | 输出0 |
| output1Queue | BUFFER_NUM | 4B | 输出1 |
| output2Queue | BUFFER_NUM | 4B | 输出2 |
| tmpBuf0-3 | 各1 | 4B | 中间计算缓冲 |
| **合计** | 7*BUFFER_NUM+4 | 4B | |

- Double Buffer开启时(BUFFER_NUM=2): 18个buffer = 72 bytes/element
- Double Buffer关闭时(BUFFER_NUM=1): 11个buffer = 44 bytes/element

**float16（Cast计算路径 - 仅Sqrt时Cast）**：

| Buffer | 数量 | 单位大小 | 说明 |
|--------|:----:|--------|------|
| input0-3Queue | 4*BUFFER_NUM | 2B | half类型输入队列 |
| output0-2Queue | 3*BUFFER_NUM | 2B | half类型输出队列 |
| tmpBuf0-3 | 各1 | 2B | 中间计算half缓冲（单buffer） |
| sqrtBuf | 1 | 4B | Sqrt计算float缓冲（单buffer） |
| **合计** | 7\*BUFFER_NUM\*2B + 4\*2B + 1\*4B | — | |

- Double Buffer开启时: 7\*2\*2B + 4\*2B + 1\*4B = 28B + 8B + 4B = 40 bytes/element
- Double Buffer关闭时: 7\*1\*2B + 4\*2B + 1\*4B = 14B + 8B + 4B = 26 bytes/element

**bfloat16（Cast计算路径 - 仅Sqrt时Cast，tmpBuf使用float）**：

| Buffer | 数量 | 单位大小 | 说明 |
|--------|:----:|--------|------|
| input0-3Queue | 4*BUFFER_NUM | 2B | bf16类型输入队列 |
| output0-2Queue | 3*BUFFER_NUM | 2B | bf16类型输出队列 |
| tmpBuf0-3 | 各1 | 4B | 中间计算float缓冲（单buffer，API限制） |
| sqrtBuf | 1 | 4B | Sqrt计算float缓冲（单buffer） |
| **合计** | 7\*BUFFER_NUM\*2B + 4\*4B + 1\*4B | — | |

- Double Buffer开启时: 7\*2\*2B + 4\*4B + 1\*4B = 28B + 16B + 4B = 48 bytes/element
- Double Buffer关闭时: 7\*1\*2B + 4\*4B + 1\*4B = 14B + 16B + 4B = 34 bytes/element

> 注：bfloat16的tmpBuf使用4字节float是因为AscendC API限制（Muls/Adds等操作不完全支持bf16），需要cast到float进行计算。

具体实现公式：
```cpp
// 根据数据类型和是否双缓冲计算每元素占用字节数
int64_t bytesPerElement = CalcBytesPerElement(dataType, useDoubleBuffer);
// 计算单次循环可处理的元素数（按UB块大小对齐）
int64_t ubFactor = FloorAlign(FloorDiv(ubSize, bytesPerElement), ubBlockSize);
```

**是否启用Double Buffer**
| 场景 | 是否启用 |
|------|---------|
| 单缓冲（totalNum <= 1024） | 不启用 |
| 双缓冲（totalNum > 1024） | 启用 |

```cpp
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
uint64_t useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
```
##### 3.2.1.3 tilingKey规划策略
使用tilingKey来区分不同数据类型的kernel分支：
- `tilingKey = 0` (FLOAT32_MODE)：使用 `AdamApplyOneWithDecayKernel` 直接在float精度下计算
- `tilingKey = 1` (FLOAT16_MODE)：使用 `AdamApplyOneWithDecayHalfKernel` 仅在Sqrt时cast到float
- `tilingKey = 2` (BF16_MODE)：使用 `AdamApplyOneWithDecayBf16Kernel` 仅在Sqrt时cast到float
- host侧根据输入数据类型设置对应的tilingKey值
- kernel侧通过 `TILING_KEY_IS()` 宏进行编译期分支选择

#### 3.2.2 kernel侧设计

##### 3.2.2.1 kernel侧实现描述

AdamApplyOneWithDecay算子针对不同数据类型采用不同的处理策略：

1. **float32（直接计算路径 AdamApplyOneWithDecayKernel）**：
   - 标量输入通过GM地址直接读取（使用GlobalTensor.GetValue()）
   - 广播张量输入通过 `DataCopyPad` 拷贝到UB
   - 所有计算直接在float精度下进行：`Mul`、`Muls`、`Add`、`Sub`、`Sqrt`、`Div`

2. **float16（Cast计算路径 AdamApplyOneWithDecayHalfKernel）**：
   - 标量输入从GM地址读取half类型值
   - 广播张量输入通过 `DataCopyPad` 拷贝half类型到UB
   - **大部分计算保持half精度**：output0、output1、除法、加法等计算直接在half类型下进行
   - **仅在Sqrt计算时临时cast到float**：计算output2时，将output0 cast到float32计算sqrt，**sqrt后立即cast回half**，然后adds在half下进行
   - **与TBE流程完全一致**：TBE的sqrt_compute中cast→sqrt→立即cast back，add_compute在原精度下进行

3. **bfloat16（Cast计算路径 AdamApplyOneWithDecayBf16Kernel）**：
   - 标量输入从GM地址读取bf16类型值
   - 广播张量输入通过 `DataCopyPad` 拷贝bf16类型到UB
   - **输入输出为bf16**，但**中间计算在float精度下进行**（API限制：Muls/Adds不完全支持bf16）
   - Cast流程：bf16输入 → cast到float → 全部float计算 → cast回bf16输出

##### 3.2.2.2 AscendC实现流程图

**Float32数据类型调用流程（AdamApplyOneWithDecayKernel）**：

```mermaid
flowchart TD
    Start([Process开始]) --> CheckLen{blockLength > 0?}
    CheckLen -->|否| End1([结束])
    CheckLen -->|是| CalcLoop[计算循环次数 loopCount]
    CalcLoop --> LoopStart{循环 i < loopCount?}
    
    LoopStart -->|是| CalcNum[计算当前迭代元素数 currentNum]
    CalcNum --> CopyIn[CopyIn: GM到UB数据搬运]
    
    CopyIn --> AllocIn0[AllocTensor: input0Queue]
    AllocIn0 --> AllocIn1[AllocTensor: input1Queue]
    AllocIn1 --> AllocIn2[AllocTensor: input2Queue]
    AllocIn2 --> AllocIn3[AllocTensor: input3Queue]
    
    AllocIn3 --> CopyIn0[DataCopyPad: input0GM到in0Local]
    CopyIn0 --> EnQueIn0[EnQue input0Queue]
    CopyIn0 --> CopyIn1[DataCopyPad: input1GM到in1Local]
    EnQueIn0 --> EnQueIn1[EnQue input1Queue]
    CopyIn1 --> CopyIn2[DataCopyPad: input2GM到in2Local]
    EnQueIn1 --> EnQueIn2[EnQue input2Queue]
    CopyIn2 --> CopyIn3[DataCopyPad: input3GM到in3Local]
    EnQueIn2 --> EnQueIn3[EnQue input3Queue]
    
    EnQueIn3 --> Compute[Compute: 计算逻辑]
    
    Compute --> DeQueIn[DeQue输入张量]
    DequeIn --> AllocOut[AllocTensor输出张量]
    AllocOut --> GetTmp[Get tmpBuf0-3]
    
    GetTmp --> CalcOut0[计算output0]
    CalcOut0 --> Mul0[in0 × in0 = input0²]
    Mul0 --> Muls0[tmp0 × mul3_x]
    Muls0 --> Muls1[in1 × mul2_x]
    Muls1 --> Add0[tmp0 + tmp1 = out0]
    
    Add0 --> CalcOut1[计算output1]
    CalcOut1 --> Muls2[in2 × mul0_x]
    Muls2 --> Muls3[in0 × mul1_x]
    Muls3 --> Add1[tmp0 + tmp1 = out1]
    
    Add1 --> CalcOut2[计算output2]
    CalcOut2 --> Sqrt[√out0]
    Sqrt --> Adds[sqrt + add2_y]
    Adds --> Div[out1 ÷ tmp0]
    Div --> Muls4[in3 × mul4_x]
    Muls4 --> Add2[tmp1 + tmp2]
    Add2 --> Muls5[tmp1 × input4]
    Muls5 --> Sub[in3 - tmp1 = out2]
    
    Sub --> EnQueOut[EnQue输出张量]
    EnQueOut --> FreeIn[FreeTensor输入张量]
    
    FreeIn --> CopyOut[CopyOut: UB到GM数据搬运]
    
    CopyOut --> DeQueOut0[DeQue output0Queue]
    DeQueOut0 --> CopyOut0[DataCopyPad: out0到output0GM]
    CopyOut0 --> FreeOut0[FreeTensor output0]
    DeQueOut0 --> DeQueOut1[DeQue output1Queue]
    FreeOut0 --> CopyOut1[DataCopyPad: out1到output1GM]
    CopyOut1 --> FreeOut1[FreeTensor output1]
    DeQueOut1 --> DeQueOut2[DeQue output2Queue]
    FreeOut1 --> CopyOut2[DataCopyPad: out2到output2GM]
    CopyOut2 --> FreeOut2[FreeTensor output2]
    
    FreeOut2 --> LoopInc[i++]
    LoopInc --> LoopStart
    
    LoopStart -->|否| End2([Process结束])
```

**Float16数据类型调用流程（AdamApplyOneWithDecayHalfKernel）**：

```mermaid
flowchart TD
    Start([Process开始]) --> CopyIn[CopyIn: GM到UB数据搬运]
    CopyIn --> AllocIn[AllocTensor: half输入队列]
    AllocIn --> CopyGM[DataCopyPad: GM到Local]
    CopyGM --> EnQueIn[EnQue输入队列]
    
    EnQueIn --> Compute[Compute: 计算逻辑-half精度]
    
    Compute --> DeQueIn[DeQue half输入]
    DequeIn --> AllocOut[AllocTensor half输出]
    AllocOut --> GetTmp[Get tmpBuf0-3-half]
    
    GetTmp --> CalcOut0[计算output0-half]
    CalcOut0 --> Mul0[in0 × in0 = input0²-half]
    Mul0 --> Muls0[tmp0 × mul3_x-half]
    Muls0 --> Muls1[in1 × mul2_x-half]
    Muls1 --> Add0[tmp0 + tmp1 = out0-half]
    
    Add0 --> CalcOut1[计算output1-half]
    CalcOut1 --> Muls2[in2 × mul0_x-half]
    Muls2 --> Muls3[in0 × mul1_x-half]
    Muls3 --> Add1[tmp0 + tmp1 = out1-half]
    
    Add1 --> CalcOut2[计算output2-需要Sqrt]
    CalcOut2 --> CastOut0[out0-half到float]
    CastOut0 --> Sqrt[√float-float精度]
    Sqrt --> CastSqrt[float到half]
    CastSqrt --> Adds[sqrt + add2_y-half]
    Adds --> Div[out1 ÷ tmp0-half]
    Div --> Muls4[in3 × mul4_x-half]
    Muls4 --> Add2[tmp1 + tmp2-half]
    Add2 --> Muls5[tmp1 × input4-half]
    Muls5 --> Sub[in3 - tmp1 = out2-half]
    
    Sub --> EnQueOut[EnQue half输出]
    EnQueOut --> FreeIn[FreeTensor half输入]
    
    FreeIn --> CopyOut[CopyOut: UB到GM数据搬运]
    CopyOut --> DeQueOut[DeQue half输出]
    DeQueOut --> CopyGMOut[DataCopyPad: Local到GM]
    CopyGMOut --> FreeOut[FreeTensor half输出]
    FreeOut --> End([结束])
```

**BFloat16数据类型调用流程（AdamApplyOneWithDecayBf16Kernel）**：

```mermaid
flowchart TD
    Start([Process开始]) --> CopyIn[CopyIn: GM到UB数据搬运]
    CopyIn --> AllocIn[AllocTensor: bf16输入队列]
    AllocIn --> CopyGM[DataCopyPad: GM到Local-bf16]
    CopyGM --> EnQueIn[EnQue输入队列-bf16]
    
    EnQueIn --> Compute[Compute: 计算逻辑-需要Cast]
    
    Compute --> DeQueIn[DeQue bf16输入]
    DeQueIn --> CastIn[Cast: bf16到float-全部输入]
    
    CastIn --> AllocOut[AllocTensor float输出]
    AllocOut --> GetTmp[Get tmpBuf0-3-float]
    
    GetTmp --> CalcOut0[计算output0-float精度]
    CalcOut0 --> Mul0[in0 × in0 = input0²-float]
    Mul0 --> Muls0[tmp0 × mul3_x-float]
    Muls0 --> Muls1[in1 × mul2_x-float]
    Muls1 --> Add0[tmp0 + tmp1 = out0-float]
    
    Add0 --> CalcOut1[计算output1-float精度]
    CalcOut1 --> Muls2[in2 × mul0_x-float]
    Muls2 --> Muls3[in0 × mul1_x-float]
    Muls3 --> Add1[tmp0 + tmp1 = out1-float]
    
    Add1 --> CalcOut2[计算output2-float精度]
    CalcOut2 --> Sqrt[√out0-float]
    Sqrt --> Adds[sqrt + add2_y-float]
    Adds --> Div[out1 ÷ tmp0-float]
    Div --> Muls4[in3 × mul4_x-float]
    Muls4 --> Add2[tmp1 + tmp2-float]
    Add2 --> Muls5[tmp1 × input4-float]
    Muls5 --> Sub[in3 - tmp1 = out2-float]
    
    Sub --> CastOut[Cast: float到bf16-全部输出]
    CastOut --> EnQueOut[EnQue bf16输出]
    EnqueOut --> FreeIn[FreeTensor bf16输入]
    
    FreeIn --> CopyOut[CopyOut: UB到GM数据搬运]
    CopyOut --> DeQueOut[DeQue bf16输出]
    DeQueOut --> CopyGMOut[DataCopyPad: Local到GM-bf16]
    CopyGMOut --> FreeOut[FreeTensor bf16输出]
    FreeOut --> End([结束])
```

**三个模板的关键差异**：

| 特性 | Float32模板 | Float16模板 | BFloat16模板 |
|------|------------|-------------|--------------|
| 输入Queue类型 | float | half | bfloat16_t |
| 输出Queue类型 | float | half | bfloat16_t |
| tmpBuf类型 | float | half | float |
| sqrtBuf类型 | N/A | float | N/A |
| 计算精度 | 全float | 大部分half，sqrt用float | 全float |
| Cast操作 | 无 | out0: half→float→half | 全部输入: bf16→float<br>全部输出: float→bf16 |
| API限制 | 无 | Sqrt需要float精度 | Muls/Adds不支持bf16 |

![nn_adam_apply_one_with_decay_docs_ascendc.png](https://raw.gitcode.com/user-images/assets/7665709/67dce3c4-4e71-4e28-a710-09aedb120825/nn_adam_apply_one_with_decay_docs_ascendc.png 'nn_adam_apply_one_with_decay_docs_ascendc.png')

##### 3.2.2.3 910B芯片TBE与AscendC实现流程图存在的差异点和原因

本节对比910B芯片上同一算子的两种实现：原有的TBE（Python DSL）实现与新的AscendC（C++）实现。

**详细对比表：**

| 对比维度 | TBE实现 | AscendC实现 | 说明 |
|---------|---------|------------|------|
| **编程语言** | Python DSL | C++ Template | TBE更简洁，AscendC更底层 |
| **调用入口** | `adam_apply_one_with_decay.py` | `adam_apply_one_with_decay.cpp` | 算子注册入口 |
| **计算定义** | `adam_apply_one_with_decay_compute()` | `AdamApplyOneWithDecayKernel::Compute()` | 计算逻辑定义 |
| **乘法API** | `tbe.vmul(x1, x2)` | `AscendC::Mul(dst, src1, src2, count)` | TBE更高层 |
| **标量乘法** | `tbe.vmul(data, broadcast(scalar))` | `AscendC::Muls(dst, src, scalar, count)` | AscendC有专用标量API |
| **加法API** | `tbe.vadd(x1, x2)` | `AscendC::Add(dst, src1, src2, count)` | 对应 |
| **开方API** | `tbe.vsqrt(x)` | `AscendC::Sqrt(dst, src, count)` | 对应 |
| **除法API** | `tbe.vdiv(x1, x2)` | `AscendC::Div(dst, src1, src2, count)` | 对应 |
| **减法API** | `tbe.vsub(x1, x2)` | `AscendC::Sub(dst, src1, src2, count)` | 对应 |
| **精度提升** | `tbe.cast_to(x, "float32")` | `AscendC::Cast(dst, src, CAST_NONE, n)` | 对应 |
| **中间表示** | TVM IR | 无中间层 | TBE通过TVM IR |
| **类型分发** | 运行时 dtype判断 + `cast_to` | 编译期 `constexpr if` | AscendC编译期优化 |
| **广播处理** | `tbe.broadcast(x, shape_max)` | `Muls`直接乘标量 | TBE需要显式广播 |
| **形状分类** | `classify()` 自动 | 无需分类 | TBE支持多shape自动处理 |
| **多核切分** | `auto_schedule()` 自动 | 手动计算 `blockFactor` | TBE自动，AscendC手动 |
| **UB切分** | `auto_schedule()` 自动 | 手动计算 `ubFactor` | TBE自动，AscendC手动 |
| **双缓冲** | 框架自动管理 | tiling结构体 `useDoubleBuffer` 字段 | TBE自动，AscendC通过tiling控制 |
| **编译产物** | `.o` / `.json` / `.bin` | `.o` / `.bin` | 构建产物略有差异 |

**数据流对比：**

```
TBE数据流:                         AscendC数据流:
────────────                       ────────────
GM → UB → vmul → UB → GM          GM → UB → Mul → UB → GM
  ↑      ↑       ↑      ↑          ↑      ↑      ↑      ↑
  │      │       │      │          │      │      │      │
 auto   auto    auto   auto       手动   手动   手动   手动
```

**关键差异原因：**

1. **设计理念不同**：
   - TBE：声明式编程，描述"做什么"，框架自动优化"怎么做"
   - AscendC：命令式编程，明确指定"怎么做"

2. **自动化程度不同**：
   - TBE：高度自动化（`classify`分类、`broadcast`广播、`auto_schedule`分核/UB切分/双缓冲）
   - AscendC：手动控制所有细节

3. **灵活性不同**：
   - TBE：快速开发，但优化空间受限
   - AscendC：开发复杂，但优化空间更大

4. **标量处理差异**：
   - TBE: 通过`tbe.broadcast`将标量广播为与张量相同shape后再`vmul`
   - AscendC: 使用`Muls`直接乘标量，避免了广播带来的额外内存和计算开销

5. **底层实现相同**：
   - 两者最终都调用相同的CCE向量指令（vmul/vadd/vsqrt/vdiv/vsub）

差异的原因，TBE实现分核逻辑是框架`auto_schedule`自动调优的，910B芯片上原有的算子即为TBE实现。AscendC实现参考的库上softsign算子，目的是在910B芯片上用AscendC替代TBE实现。

##### 3.2.2.4 950芯片AscendC（DAG框架）与910B AscendC（原生API）实现差异补充

950芯片上已有该算子的AscendC实现（基于atvoss DAG框架），910B芯片因不支持atvoss框架需使用原生AscendC API。两者的对比如下：

| 对比维度 | 950 DAG实现 | 910B 原生AscendC实现 | 说明 |
|---------|------------|---------------------|------|
| **框架依赖** | atvoss DAG框架 | 无外部框架 | 910B不支持atvoss（`SqrtConfig`等类型不存在） |
| **计算定义** | DAG模板类型别名 | Kernel类方法 | 原生C++更直观 |
| **标量处理** | `Vec::Duplicate` 自动广播 | `Muls` 直接乘标量 | 原生API更高效 |
| **广播处理** | `Vec::CopyInBrc` 自动广播 | `DataCopyPad` 手动拷贝 | input0-input3同shape场景无需广播 |
| **类型转换** | DAG `Vec::Cast` 自动 | 手动 `Cast` + `PipeBarrier` | 需要显式同步 |
| **标量读取** | DAG自动处理 | GM地址直接读取 | 通过GlobalTensor.GetValue()从GM地址读取标量值 |
| **Tiling** | `BroadcastBaseTiling` 自动 | 手动计算 `blockFactor`/`ubFactor` | 更简单的分核策略 |
| **双缓冲** | DAG框架管理 | tiling结构体 `useDoubleBuffer` 字段 | 运行时从tiling读取 |

### 3.3 支持硬件

| 支持的芯片版本 | 是否支持 |
|---------|---------|
| Atlas 800I/T A2（ascend910b） | 支持 |

### 3.4 算子约束限制

- 所有输入输出数据类型必须一致
- input0-input3必须满足广播规则
- 标量输入（input4/mul0_x-mul4_x/add2_y）
- 不支持动态广播（input0-input3需要shape一致或可广播）
- 支持 aclnn 接口自动生成，可直调使用

## 四、 特性交叉分析

不涉及特性交叉

## 五、 可维可测分析

### 5.1 精度标准/性能标准

精度方面，和TBE对齐

性能参考AdamApplyOneWithDecay算子任务书，有如下要求：
- 算子整体性能需与910B芯片原TBE实现持平
- 暂仅要求所有核参与计算场景下，性能不低于原TBE算子的 95%

### 5.2 兼容性分析

- 算子原型与910B芯片TBE版本完全一致（11输入3输出，相同名称和数据类型）
- InferShape逻辑与TBE版本一致（基于BroadcastShape推导，对应TBE的`_check_broadcast_shape`）
- 数学公式完全一致（TBE的`adam_apply_one_with_decay_compute`组合的算子序列与AscendC的Compute步骤一一对应）
- 该910B AscendC版本位于experimental目录，不影响910B TBE版本和950 DAG版本的已有功能
