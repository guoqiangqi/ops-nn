# AdamApplyOneWithDecay算子AscendC实现设计文档

## 一、 需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 AdamApplyOneWithDecay算子实现优化

基于AdamApplyOneWithDecay算子950芯片版本（atvoss DAG框架）使用AscendC编程语言为910B芯片进行优化适配
AdamApplyOneWithDecay算子950版本实现路径和相关文件：

- 算子定义路径: `ops-nn/optim/adam_apply_one_with_decay/op_host/adam_apply_one_with_decay_def.cpp`
- DAG实现路径: `ops-nn/optim/adam_apply_one_with_decay/op_kernel/arch35/adam_apply_one_with_decay_dag.h`
- Tiling路径: `ops-nn/optim/adam_apply_one_with_decay/op_host/arch35/adam_apply_one_with_decay_tiling_arch35.cpp`

910B芯片不支持atvoss DAG框架（`atvoss/util/vec.h`中的`SqrtConfig`、`DivConfig`等类型在910B AscendC命名空间中不存在），因此需要使用原生AscendC API重写kernel实现。

#### 1.2.2 AdamApplyOneWithDecay算子现状分析

通过对AdamApplyOneWithDecay算子950版本的功能分析，当前支持的能力如下：

- 支持3种数据类型：float16、bfloat16、float32
- 11个输入（input0-input3为广播张量，input4/mul0_x-mul4_x/add2_y为标量）
- 3个输出（output0-output2），与广播张量shape一致
- 使用BroadcastBaseTiling进行tiling，KERNEL_TYPE_NDDMA模式
- 使用DAG计算图定义计算流程
- 数学公式：
  ```
  output0 = input0^2 * mul3_x + input1 * mul2_x
  output1 = input2 * mul0_x + input0 * mul1_x
  output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
  ```

950版本（DAG框架）整体流程：通过BroadcastBaseTiling自动处理分核和数据分块，DAG定义计算节点（CopyInBrc/Duplicate/Cast/Mul/Add/Sub/Sqrt/Div/CopyOut），框架自动调度执行。

## 二、 需求分析

### 2.1 外部组件依赖

不涉及外部组件适配

### 2.2 内部适配模块

该算子为aclnn_exclude模式，不暴露aclnn接口，仅支持图模式调用。需要适配tiling、kernel模块。

### 2.3 需求模块设计

#### 2.3.1 AscendC算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
|--|--|--|--|--|--|
| input0 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入0（如var） |
| input1 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入1（如m） |
| input2 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入2（如v） |
| input3 | 输入 | bf16/fp16/fp32 | ND | all | 广播张量输入3（如param） |
| input4 | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：学习率lr |
| mul0_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：beta1 |
| mul1_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：1-beta1 |
| mul2_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：1-beta2 |
| mul3_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：beta2 |
| mul4_x | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：weight_decay |
| add2_y | 输入 | bf16/fp16/fp32 | ND | (1,) | 标量：epsilon |
| output0 | 输出 | bf16/fp16/fp32 | ND | 广播后shape | 输出0（如v_new） |
| output1 | 输出 | bf16/fp16/fp32 | ND | 广播后shape | 输出1（如m_new） |
| output2 | 输出 | bf16/fp16/fp32 | ND | 广播后shape | 输出2（如param_new） |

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
| **TF训练/推理** | 不涉及 |
| **PyTorch训练/推理** | 涉及（图模式） |
| **ATC推理** | 不涉及 |
| **Aclnn直调** | 不涉及（aclnn_exclude） |
| **OPAT调优** | 不涉及 |
| **SGAT子图切分** | 不涉及 |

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

**float16/bfloat16（Cast计算路径）**：

| Buffer | 数量 | 单位大小 | 说明 |
|--------|:----:|--------|------|
| input0-3Queue | 4*BUFFER_NUM | 2B | TIn类型输入队列 |
| output0-2Queue | 3*BUFFER_NUM | 2B | TIn类型输出队列 |
| castIn0-3Buf | 各1 | 4B | Cast输入float缓冲 |
| tmpBuf0-3 | 各1 | 4B | 中间计算float缓冲 |
| calcOut0-2Buf | 各1 | 4B | 计算输出float缓冲 |
| scalarInBuf | 1 | 2B | 标量读取TIn缓冲 |
| scalarFloatBuf | 1 | 4B | 标量Cast float缓冲 |
| **合计** | 7*BUFFER_NUM*2B + 11*4B + 6B | — | |

- Double Buffer开启时: 28B + 44B + 6B = 78 bytes/element
- Double Buffer关闭时: 14B + 44B + 6B = 64 bytes/element

具体实现公式：
```cpp
// 根据数据类型和是否双缓冲计算每元素占用字节数
int64_t bytesPerElement = CalcBytesPerElement(dataType, useDoubleBuffer);
// 计算单次循环可处理的元素数（按UB块大小对齐）
int64_t ubFactor = FloorAlign(FloorDiv(ubSize, bytesPerElement), ubBlockSize);
```

##### 3.2.1.3 tilingKey规划策略

根据是否启用Double Buffer确定tilingKey

| 场景 | schMode | tilingKey |
|------|---------|-----------|
| 单缓冲（totalNum <= 1024） | 0 | 0 |
| 双缓冲（totalNum > 1024） | 1 | 1 |

```cpp
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
uint64_t useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
```

#### 3.2.2 kernel侧设计

##### 3.2.2.1 kernel侧实现描述

AdamApplyOneWithDecay算子针对不同数据类型采用不同的处理策略：

1. **float32（直接计算路径 AdamApplyOneWithDecayKernel）**：
   - 标量输入通过 `GetValue` 直接从GlobalTensor读取到float变量
   - 广播张量输入通过 `DataCopyPad` 拷贝到UB
   - 所有计算直接在float精度下进行：`Mul`、`Muls`、`Add`、`Sub`、`Sqrt`、`Div`

2. **float16/bfloat16（Cast计算路径 AdamApplyOneWithDecayCastKernel）**：
   - 标量输入通过 `DataCopyPad` → `Cast` → `GetValue` 转为float（910B不支持直接Cast bf16到float的static_cast）
   - 广播张量输入先通过 `DataCopyPad` 拷贝TIn类型到UB，再 `Cast` 到float
   - 所有中间计算在float精度下进行
   - 最终通过 `Cast` 将float结果转回TIn类型

##### 3.2.2.2 AscendC实现流程图

```
                         ┌─────────────────────────┐
                         │        Init()           │
                         │  读取tiling数据          │
                         │  设置GM buffer offset   │
                         │  读取7个标量到float变量  │
                         │  初始化UB buffer        │
                         └────────────┬────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │      Process()          │
                         │  循环: i = 0..loopCount  │
                         └────────────┬────────────┘
                                      │
              ┌───────────────────────▼───────────────────────┐
              │                  CopyIn()                      │
              │  DataCopyPad: input0/input1/input2/input3     │
              │  从GM拷贝到inputQueue                         │
              └───────────────────────┬───────────────────────┘
                                      │
              ┌───────────────────────▼───────────────────────┐
              │                 Compute()                      │
              │                                               │
              │  [fp16/bf16路径: Cast TIn→float]              │
              │                                               │
              │  // output0 = input0² × mul3_x + input1×mul2_x│
              │  Mul(tmp0, in0, in0)        // tmp0 = in0²    │
              │  Muls(tmp0, tmp0, mul3_x)   // ×mul3_x        │
              │  Muls(tmp1, in1, mul2_x)    // in1×mul2_x     │
              │  Add(out0, tmp0, tmp1)      // output0         │
              │                                               │
              │  // output1 = input2×mul0_x + input0×mul1_x   │
              │  Muls(tmp0, in2, mul0_x)                      │
              │  Muls(tmp1, in0, mul1_x)                      │
              │  Add(out1, tmp0, tmp1)      // output1         │
              │                                               │
              │  // output2 = input3 - (...)                   │
              │  Sqrt(tmp0, out0)           // √output0        │
              │  Adds(tmp0, tmp0, add2_y)   // +epsilon        │
              │  Div(tmp1, out1, tmp0)      // output1/√...    │
              │  Muls(tmp2, in3, mul4_x)    // in3×decay       │
              │  Add(tmp1, tmp1, tmp2)                        │
              │  Muls(tmp1, tmp1, lr)       // ×learning_rate  │
              │  Sub(out2, in3, tmp1)       // output2         │
              │                                               │
              │  [fp16/bf16路径: Cast float→TIn]              │
              └───────────────────────┬───────────────────────┘
                                      │
              ┌───────────────────────▼───────────────────────┐
              │                 CopyOut()                      │
              │  DataCopyPad: output0/output1/output2         │
              │  从outputQueue拷贝到GM                        │
              └───────────────────────┬───────────────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │     下一次循环或结束      │
                         └─────────────────────────┘
```

##### 3.2.2.3 950 DAG与910B原生AscendC实现流程图存在的差异点和原因

**整体架构对比：**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          实现架构对比                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  950 DAG架构:                     910B 原生AscendC架构:                     │
│  ┌──────────┐                    ┌──────────┐                               │
│  │ Tiling   │                    │ Tiling   │                               │
│  │Broadcast │                    │ 手动计算  │                               │
│  │BaseTiling│                    │ blockFactor│                              │
│  └────┬─────┘                    │ ubFactor  │                               │
│       │                          └────┬─────┘                               │
│       ▼                               │                                     │
│  ┌──────────┐                         ▼                                     │
│  │ DAG定义  │                    ┌──────────┐                               │
│  │ 计算图   │                    │Kernel类  │                               │
│  │ CopyInBrc│                    │CopyIn    │                               │
│  │ Duplicate│                    │Compute   │                               │
│  │ Cast/Mul │                    │CopyOut   │                               │
│  │ Add/Sqrt │                    │ 手动管理  │                               │
│  │ Div/Sub  │                    │ TPipe    │                               │
│  │ CopyOut  │                    │ TQue/TBuf│                               │
│  └────┬─────┘                    └────┬─────┘                               │
│       │                               │                                     │
│       ▼                               ▼                                     │
│  ┌──────────┐                    ┌──────────┐                               │
│  │ DAG框架  │                    │ 直接调用  │                               │
│  │ 自动调度 │                    │ AscendC  │                               │
│  │ 执行     │                    │ API      │                               │
│  └──────────┘                    └──────────┘                               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**详细对比表：**

| 对比维度 | 950 DAG实现 | 910B 原生AscendC实现 | 说明 |
|---------|------------|---------------------|------|
| **框架依赖** | atvoss DAG框架 | 无外部框架 | 910B不支持atvoss |
| **计算定义** | DAG模板类型别名 | Kernel类方法 | 原生C++更直观 |
| **标量处理** | `Vec::Duplicate` 自动广播 | `Muls` 直接乘标量 | 原生API更高效 |
| **广播处理** | `Vec::CopyInBrc` 自动广播 | `DataCopyPad` 手动拷贝 | 910B算子中input0-input3同shape |
| **类型转换** | DAG `Vec::Cast` 自动 | 手动 `Cast` + `PipeBarrier` | 需要显式同步 |
| **标量读取** | DAG自动处理 | `DataCopyPad`→`Cast`→`GetValue` | bf16需要通过Cast到float |
| **中间buffer** | DAG自动分配 | 手动分配 `TBuf` | 4个tmpBuf |
| **Tiling** | `BroadcastBaseTiling` | 手动计算 `blockFactor`/`ubFactor` | 更简单的分核策略 |
| **双缓冲** | DAG框架管理 | 模板参数 `BUFFER_MODE` | 手动控制 |
| **指令映射** | DAG节点→硬件指令 | 直接API调用→硬件指令 | 最终相同 |

**数据流对比：**

```
950 DAG数据流:                    910B AscendC数据流:
────────────────                 ────────────────
DAG自动调度:                      手动调度:
  CopyInBrc(input0-3)              DataCopyPad(input0-3)
  Duplicate(scalar 4-10)           DataCopyPad+Cast(标量)
  Cast(TIn→float)                  Cast(TIn→float)
  Mul/Add/Sqrt/Div/Sub            Mul/Muls/Add/Sub/Sqrt/Div
  Cast(float→TIn)                  Cast(float→TIn)
  CopyOut(output0-2)               DataCopyPad(output0-2)
```

**关键差异原因：**

1. **框架兼容性**：
   - 950: atvoss DAG框架的`vec.h`使用了910B不支持的类型（`SqrtConfig`、`DivConfig`等）
   - 910B: 必须使用原生AscendC API，无中间抽象层

2. **标量读取差异**：
   - 950 DAG: `Vec::Duplicate` + `Placeholder::ScalarAttr<true>` 自动处理
   - 910B: bf16标量不能直接`static_cast<float>`，需通过`DataCopyPad`→`Cast`→`GetValue`

3. **复杂度差异**：
   - 950 DAG: 声明式，只需定义计算图节点关系
   - 910B: 命令式，需手动管理所有buffer、拷贝和同步

4. **底层实现相同**：
   - 两者最终都调用相同的CCE向量指令
   - 计算精度完全一致：fp16/bf16路径都先Cast到float32再计算

### 3.3 支持硬件

| 支持的芯片版本 | 是否支持 |
|---------|---------|
| Atlas 800I/T A2（ascend910b） | 支持 |
| Atlas 200I/500 A2推理产品 | 不支持 |
| Atlas 800I/D A2（ascend950） | 不支持（使用950专用DAG版本） |

### 3.4 算子约束限制

- 所有输入输出数据类型必须一致
- input0-input3必须满足广播规则
- 标量输入（input4/mul0_x-mul4_x/add2_y）shape为[1]或标量
- 不支持动态广播（input0-input3需要shape一致或可广播）
- aclnn_exclude模式，不支持aclnn直调

## 四、 特性交叉分析

不涉及特性交叉

## 五、 可维可测分析

### 5.1 精度标准/性能标准

精度与950版本DAG实现保持完全一致。所有fp16/bf16路径均先Cast到float32进行计算，再Cast回原始类型。

### 5.2 兼容性分析

- 算子原型与950版本完全一致（11输入3输出，相同名称和数据类型）
- InferShape逻辑与950版本一致（基于BroadcastShape推导）
- 数学公式完全一致
- 该910B版本位于experimental目录，不影响950版本的已有功能
