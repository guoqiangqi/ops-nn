# 1需求背景（required）
## 1.1需求来源
通过社区任务完成SigmoidCrossEntropyWithLogitsV2算子迁移到AscendC的需求。
## 1.2背景介绍
### 1.2.1 SigmoidCrossEntropyWithLogitsV2算子实现优化
基于SigmoidCrossEntropyWithLogitsV2算子历史TBE版本使用Ascend C编程语言进行优化。

SigmoidCrossEntropyWithLogitsV2算子（TBE）实现路径和相关API路径  
算子原型：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/impl/dynamic/
sigmoid_cross_entropy_with_logits_v2.py    
算子信息库：
/usr/local/Ascend/8.5.0.alpha001/opp_legacy/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json

### 1.2.2 SigmoidCrossEntropyWithLogitsV2算子现状分析
基于TBE版本的功能分析，当前支持能力如下：  
- 输入`predict`、`target`支持float16/float32；部分平台在vcopy可用时支持bfloat16，计算阶段按平台能力自动提升到float32以提高数值稳定性。  
- 输入格式支持ND、NC1HWC0、NDC1HWC0；输出`loss`与`predict`同shape。  
- 可选输入`weight`、`pos_weight`支持同样的dtype并按元素广播；`pos_weight`仅影响正样本（target=1）分量。  
- `reduction`属性接受`mean`/`sum`/`none`，但TBE核仅输出逐元素loss，最终规约在框架侧完成。  
- 数值稳定策略：使用`max_val = max（-predict, 0）`，计算`log_term = log（exp（-max_val） + exp（-predict - max_val）） + max_val`等价于`log（1 + exp（-predict））`；基础loss为`（1 - target） * predict + log_term`，若有`pos_weight`则`log_term`乘以`（pos_weight - 1） * target + 1`，最后再乘以可选`weight`。  
- 支持动态shape/动态格式，依赖shape_util提供的variable_shape及分类调度。

SigmoidCrossEntropyWithLogitsV2算子TBE版本的整体流程图如下图所示：
<<<<<<< HEAD
![exported_image.png](https://raw.gitcode.com/qianxun0121/image/blobs/f2c7d4451287d7b2819580f42ee2bbd6cabb6de3/tbe1.png 'exported_image.png')
=======
![exported_image.png](https://raw.gitcode.com/qianxun0121/image/raw/main/tbe.png 'exported_image.png')
>>>>>>> e3e7a1c8b4d3d0ab7d0ca9c49ebc5dbfd3a2695c

# 2需求分析
## 2.1 外部组件依赖
不涉及外部组件依赖。
## 2.2 内部适配模块
适配Aclnn接口和图模式调用。
### 2.3.1 算子原型
#### 1） 原型设计
| 名称 | 类别 | dtype | format | shape | 介绍 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| predict | 必选输入 | float16/float32/bfloat16 | ND/NC1HWC0/NDC1HWC0 | 任意形状（支持动态形状/动态秩） | 预测logits张量 |
| target | 必选输入 | float16/float32/bfloat16 | 同predict | 同predict | 目标张量，与predict对齐 |
<<<<<<< HEAD
| weight | 可选输入 | float16/float32/bfloat16 | 标量或可广播形状 | 同predict | 样本权重，可按元素广播 |
| pos_weight | 可选输入 | float16/float32/bfloat16 | 标量或可广播形状 | 同predict | 正样本权重，仅作用于target=1分量 |
| loss | 必选输出 | float32 | 同predict | 与predict同shape | 逐元素交叉熵loss |
| reduction | 可选属性 | str | --- | --- | none/sum/mean，当前仅支持none，none表示不做任何操作 |
#### 2）相关约束
- predict/target/weight/pos_weight形状必须一致；weight/pos_weight暂不做广播处理。  
=======
| weight | 可选输入 | float16/float32/bfloat16 | 标量或可广播形状 | 与predict可广播 | 样本权重，可按元素广播 |
| pos_weight | 可选输入 | float16/float32/bfloat16 | 标量或可广播形状 | 与predict可广播 | 正样本权重，仅作用于target=1分量 |
| loss | 必选输出 | float32 | 同predict | 与predict同shape | 逐元素交叉熵loss |
| reduction | 可选属性 | str | --- | --- | none/sum/mean，当前仅支持none，none表示不做任何操作 |
#### 2）相关约束
- predict/target形状必须一致；weight/pos_weight需可广播到predict形状。  
>>>>>>> e3e7a1c8b4d3d0ab7d0ca9c49ebc5dbfd3a2695c
- reduction仅影响框架侧后处理，AscendC核不在内核内做规约。

# 3 需求详细设计
## 3.1 使能方式
Aclnn直调。
## 3.2 需求总体设计
### 3.2.1  host侧设计：
#### tiling策略：
在逐元素计算的情况下，在host侧获取输入predict/target的shape和dtype，支持weight/pos_weight按元素广播到predict形状，得到各维度大小shapeNum[i]，维度数量dimNum，元素总数elem_num = ∏（shapeNum[i]）。reduction属性仅透传，不在kernel内规约。
#### 1）分核策略
遵循满核优先并结合32B内存对齐：  
totalBlockNum = （elem_num * inputBytes + BLOCK_SIZE - 1） / BLOCK_SIZE // 32B对齐的总块数  
everyCoreBlockNum = totalBlockNum / coreNum // 基础块数  
tailBlockNum = totalBlockNum % coreNum // 需要多处理1块的核心数  
smallCoreDataNum = （everyCoreBlockNum * BLOCK_SIZE） / inputBytes // 小核元素数  
bigCoreDataNum = （（everyCoreBlockNum + 1） * BLOCK_SIZE） / inputBytes // 大核元素数  
前tailBlockNum个核心处理bigCoreDataNum个元素，其余核心处理smallCoreDataNum个元素；若单块覆盖全部数据或总块数小于核心数，则强制coreNum=1防止空转。
#### 2）数据分块和内存优化策略
充分利用UB并兼顾Double Buffer（BUFFER_NUM=2）和dtype占用：  
1. 获取UB大小：ascendcPlatform.GetCoreMemSize（platform_ascendc::CoreMemType::UB, ubSize）。  
2. 依据dtype确定每块数据量：float32使用UB_DATA_NUM_FLOAT=4U，float16/bfloat16使用UB_DATA_NUM_FLOAT16=8U。  
3. 计算分块参数：tileBlockNum = （ubSize / BLOCK_SIZE） / ubDataNumber / BUFFER_NUM，tileDataNum = （tileBlockNum * BLOCK_SIZE） / inputBytes。  
4. 计算对齐长度：inputLengthAlign32 = （（（elem_num * inputBytes） + BLOCK_SIZE - 1） / BLOCK_SIZE） * BLOCK_SIZE。  
5. 每核分块数：smallTileNum = smallCoreDataNum / tileDataNum，finalSmallTileNum = （smallCoreDataNum % tileDataNum == 0） ? smallTileNum : smallTileNum + 1；big核同理。各核按tileDataNum循环搬运predict/target，weight/pos_weight按需广播后参与计算。
#### 3）tilingkey规划策略
采用标准化模板：tilingKey = GET_TPL_TILING_KEY（0），BlockDim设置为最终核心数，保证核间分配一致。
<<<<<<< HEAD
数据检测：仅支持float32/float16/bfloat16；predict/target/weight/pos_weight形状必须一致,weight/pos_weight暂不做广播处理，否则返回不支持。
=======
数据检测：仅支持float32/float16/bfloat16；predict与target形状必须一致；weight/pos_weight需可广播到predict形状，否则返回不支持。
>>>>>>> e3e7a1c8b4d3d0ab7d0ca9c49ebc5dbfd3a2695c

### 3.2.2 kernel侧设计：
#### 3.2.2.1 Kernel侧实现描述
Kernel分为Init与Process阶段，Process包含数据搬入（CopyIn）、核心计算（Compute）、数据搬出（CopyOut）。

1. Init初始化阶段  
- 校验predict/target GM指针和tilingData非空；dtype仅允许fp16/fp32（可选bf16，视平台）。  
- 从tilingData读取elem_num、tileDataNum、core范围、reduction mode（仅透传）。  
- 绑定predict/target/weight/pos_weight（可选）和输出loss的GM地址。

2. Process计算阶段  
<<<<<<< HEAD
- CopyIn：按tileDataNum从GM搬运predict/target到UB；若存在weight/pos_weight，按tile范围搬入UB；双Buffer交替。  
=======
- CopyIn：按tileDataNum从GM搬运predict/target到UB；若存在weight/pos_weight，按tile范围广播后搬入UB；双Buffer交替。  
>>>>>>> e3e7a1c8b4d3d0ab7d0ca9c49ebc5dbfd3a2695c
- Compute：
  - 若平台支持，fp16/bf16输入先Cast到fp32，保持中间计算稳定；
  - 计算max_val = max（-x, 0），log_term = log（exp（-max_val） + exp（-x - max_val）） + max_val；
  - base = （1 - target） * x + log_term；若有pos_weight，log_term乘以（（pos_weight - 1） * target + 1）；若有weight，将结果再乘weight；
  - 若输出要求fp16且中间为fp32，计算完后Cast回fp16，否则直接保留fp32。  
- CopyOut：将当前tile的loss写回GM，对应predict同shape位置。

#### 3.2.2.2 AscendC实现流程图
<<<<<<< HEAD
![exported_image（1）.png](https://raw.gitcode.com/qianxun0121/image/blobs/ef18cb034491e0a0acf82a90e7f7df7fc490dc8b/ascend1.png 'exported_image（1）.png')

#### 3.2.2.3 AscendC实现与TBE差异
- AscendC按tile循环执行逐元素计算；TBE由向量算子自动调度。  
=======
![exported_image（1）.png](https://raw.gitcode.com/qianxun0121/image/raw/main/AscendC.png 'exported_image（1）.png')

#### 3.2.2.3 AscendC实现与TBE差异
- AscendC按tile循环执行逐元素计算并手动广播可选权重；TBE由向量算子自动调度。  
>>>>>>> e3e7a1c8b4d3d0ab7d0ca9c49ebc5dbfd3a2695c
- 平台支持时全流程fp32中间计算，较TBE等价或更稳定；不支持时退化为fp16/bf16计算。  
- reduction依旧在框架侧完成，内核只产出逐元素loss，与TBE保持一致。

## 3.3支持硬件
| 支持的芯片版本 | 涉及勾选 |
|:----:|:----:|
| 香橙派OrangePi AIpro |  |
| Atlas 200I/500 A2推理产品 |  |
| Atlas 800I/T A2 | √ |

## 3.4算子约束限制
<<<<<<< HEAD
- predict/target/weight/pos_weight形状必须一致；weight/pos_weight暂不做广播处理。 
=======
- 不支持对predict/target做额外广播；weight/pos_weight需能广播到predict。  
>>>>>>> e3e7a1c8b4d3d0ab7d0ca9c49ebc5dbfd3a2695c
- reduction在内核外完成；若上层未触发规约，输出即为逐元素loss。  
- dtype超出float16/float32/bfloat16直接报错。

# 4特性交叉分析
无。

# 5可维可测分析
## 5.1精度标准/性能标准
| 验收标准 | 描述 | 标准来源 |
|:----:|:----:|:----:|
| 精度标准 | 不低于TBE版本
| 性能标准 | 不低于TBE版本
## 5.2兼容性分析
新算子，不涉及兼容性分析。