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

```
┌───────────────────┐
│  adam_apply_one_  │
│  with_decay()     │
│  入口函数         │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐     ┌───────────────────┐
│ _check_broadcast_ │     │   classify()      │
│ shape()           │     │ ELEWISE_WITH_     │
│ 检查广播合法性     │     │ BROADCAST         │
└────────┬──────────┘     └────────┬──────────┘
         │                         │
         └──────────┬──────────────┘
                    ▼
         ┌───────────────────┐
         │ tbe.compute()     │
         │ tvm.placeholder   │
         │ 创建输入tensor    │
         └────────┬──────────┘
                  ▼
         ┌───────────────────┐
         │ adam_apply_one_   │
         │ with_decay_       │
         │ compute()         │
         │ vmul/vadd/vsqrt/  │
         │ vdiv/vsub         │
         └────────┬──────────┘
                  ▼
         ┌───────────────────┐
         │ tbe.auto_schedule │
         │ 自动调优          │
         └────────┬──────────┘
                  ▼
         ┌───────────────────┐
         │ tbe.build()       │
         │ 编译生成二进制    │
         └───────────────────┘
```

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
| **合计** | 7*BUFFER_NUM*2B + 11*4B | — | |

- Double Buffer开启时: 28B + 44B = 72 bytes/element
- Double Buffer关闭时: 14B + 44B = 58 bytes/element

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
   - 标量输入通过 tiling data 传递（host侧读取并转为float32，kernel直接从tiling获取）
   - 广播张量输入通过 `DataCopyPad` 拷贝到UB
   - 所有计算直接在float精度下进行：`Mul`、`Muls`、`Add`、`Sub`、`Sqrt`、`Div`

2. **float16/bfloat16（Cast计算路径 AdamApplyOneWithDecayCastKernel）**：
   - 标量输入通过 tiling data 传递（host侧读取并转为float32，kernel直接从tiling获取）
   - 广播张量输入先通过 `DataCopyPad` 拷贝TIn类型到UB，再 `Cast` 到float
   - 所有中间计算在float精度下进行
   - 最终通过 `Cast` 将float结果转回TIn类型

##### 3.2.2.2 AscendC实现流程图

```
                         ┌─────────────────────────┐
                         │        Init()           │
                         │  读取tiling数据          │
                         │  设置GM buffer offset   │
                         │  从tiling获取7个float标量│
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

##### 3.2.2.3 910B芯片TBE与AscendC实现流程图存在的差异点和原因

本节对比910B芯片上同一算子的两种实现：原有的TBE（Python DSL）实现与新的AscendC（C++）实现。

**整体架构对比：**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          实现架构对比                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  TBE架构:                         910B AscendC架构:                         │
│  ┌──────────┐                    ┌──────────┐                               │
│  │ 用户代码  │                    │ 用户代码  │                               │
│  │(Python)  │                    │  (C++)   │                               │
│  └────┬─────┘                    └────┬─────┘                               │
│       │                               │                                     │
│       ▼                               ▼                                     │
│  ┌──────────┐                    ┌──────────┐                               │
│  │TBE DSL   │                    │AscendC   │                               │
│  │ vmul/    │                    │API调用   │                               │
│  │ vadd/    │                    │Mul/Muls/ │                               │
│  │ vsqrt/   │                    │Add/Sub/  │                               │
│  │ vdiv/    │                    │Sqrt/Div  │                               │
│  │ vsub     │                    │          │                               │
│  └────┬─────┘                    └────┬─────┘                               │
│       │                               │                                     │
│       ▼                               ▼                                     │
│  ┌──────────┐                    ┌──────────┐                               │
│  │  TVM     │                    │ 编译器   │                               │
│  │IR生成    │                    │直接编译  │                               │
│  └────┬─────┘                    └────┬─────┘                               │
│       │                               │                                     │
│       ▼                               ▼                                     │
│  ┌──────────┐                    ┌──────────┐                               │
│  │自动调度  │                    │手动调度  │                               │
│  │auto_     │                    │TilingData│                               │
│  │schedule  │                    │驱动      │                               │
│  └────┬─────┘                    └────┬─────┘                               │
│       │                               │                                     │
│       └──────────┬────────────────────┘                                     │
│                  ▼                                                          │
│          ┌──────────────┐                                                   │
│          │ CCE向量指令  │                                                   │
│          │ vmul/vadd/   │                                                   │
│          │ vsqrt/vdiv/  │                                                   │
│          │ vsub         │                                                   │
│          └──────────────┘                                                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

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
| **双缓冲** | 框架自动管理 | 模板参数 `BUFFER_MODE` | TBE自动，AscendC手动 |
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

5. **精度提升方式**：
   - TBE: `sqrt_compute`中对fp16输入，通过`cast_to`提升到fp32计算`vsqrt`，再cast回fp16
   - AscendC: fp16/bf16路径统一通过Cast路径，在float32精度下执行全部计算
   - 底层精度行为一致：都先提升到float32再计算

6. **底层实现相同**：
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
| **标量读取** | DAG自动处理 | tiling data传递 | host侧转float存入tiling，kernel直接获取 |
| **Tiling** | `BroadcastBaseTiling` 自动 | 手动计算 `blockFactor`/`ubFactor` | 更简单的分核策略 |
| **双缓冲** | DAG框架管理 | 模板参数 `BUFFER_MODE` | 手动控制 |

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

精度方面，TBE实现仅对`sqrt`操作通过`cast_to`提升到float32计算后cast回原始类型，其余`vmul`/`vadd`/`vdiv`/`vsub`均在原始精度下执行。当前AscendC实现将所有输入统一Cast到float32后执行全部计算，再Cast回原始类型。因此AscendC实现的中间计算精度高于TBE实现（TBE在非sqrt操作上存在fp16/bf16中间结果的精度截断），最终数值结果可能与TBE存在微小差异。

性能参考AdamApplyOneWithDecay算子任务书，有如下要求：
- 算子整体性能需与910B芯片原TBE实现持平
- 暂仅要求所有核参与计算场景下，性能不低于原TBE算子的 95%

### 5.2 兼容性分析

- 算子原型与910B芯片TBE版本完全一致（11输入3输出，相同名称和数据类型）
- InferShape逻辑与TBE版本一致（基于BroadcastShape推导，对应TBE的`_check_broadcast_shape`）
- 数学公式完全一致（TBE的`adam_apply_one_with_decay_compute`组合的算子序列与AscendC的Compute步骤一一对应）
- 该910B AscendC版本位于experimental目录，不影响910B TBE版本和950 DAG版本的已有功能
