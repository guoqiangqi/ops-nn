# 一、需求背景

## 1.1 需求来源

参考昇腾版本内置Selu算子的 TBE 实现，在昇腾 NPU 上基于 Ascend C 编程语言实现功能一致的算子，完成算子设计、开发、测试全流程工作，验收通过后将算子提交至昇腾算子开源仓。

## 1.2 背景介绍

### 1.2.1 Selu算子实现优化

与原 TBE 算子核心功能完全对齐，支持原算子对应的所有数据类型、数据格式,利用Ascendc特性优化性能与资源分配。

kernel实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/ops_legacy

算子原型：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/

算子信息库路径：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b

### 1.2.2 Selu算子现状分析

#### 1.2.2.1 TBE算子支持的数据类型和数据格式

算子信息库中输入变量x与输入变量y支持float,float16,bfloat16,int8,int32格式（原型代码中只出现了float16，float32，int8，int32），无需支持int64、double数据类型。

数据格式：ND，无需支持广播功能。

#### 1.2.2.2 TBE算子实现描述

在TBE算子实现SELU激活函数为

if x>0:

y=scale*x

else:

y=scale * alpha * ((exp(x)-1)

scale = 1.05070098736,alpha = 1.67326324235

更精准的scale = 1.0507009873554804934193349852946， alpha = 1.6732632423543772848170429916717

分析TBE源代码selu.py实现流程分为六步

(1) 统一数据类型：获取输入张量后，若数据类型为float16或float32，则统一转化为float32；若为int8或int32，则转换为float16。

(2)零张量生成：使用vmuls(input,0)生成与输入张量shape相同的全0张量tensor_zero,后续使用。

(3)处理x<=0部分： 通过vmin(input,tensor_zero)提取非正数部分negativ_res,再进行vexp->vadd->vmuls等一系列操作，若原始输入为int8，则执行ceil向上取整操作。

(4)处理x>0部分：通过vmax(input,tensor_zero)提取正数部分positive_res 执行vmuls操作后得到结果。

(5)结果合并：将非正数结果和非负数结果结合，由于采用0向量所以，结合后刚好是正确答案。

(6)输出转换：若原始输出类型为float16，int8，int32，则将结果Cast回原来数据类型并输出。

#### 1.2.2.3 TBE算子实现流程图

![image-20260306201510056](C:\Users\HZ\AppData\Roaming\Typora\typora-user-images\image-20260306201510056.png)

# 二、需求分析

## 2.1外部组件依赖

不涉及外部组件依赖

## 2.2内部适配模块

AscendC编程框架和ACLNN调用框架

## 2.3需求模块设计

### 2.3.1 AscendC算子原型

输入参数：x 必选输入，tensor类型，支持float16，float32，int8，int32，数据格式支持ND

输出参数：y 必选输出，tensor类型，数据类型与数据格式与x一致

### 2.3.1 AscendC算子相关约束

支持float16，float32，int8，int32，暂无支持广播操作，输入输出shape必须一致

# 三、需求详细设计

## 3.1使能方式

设计ATC推理和Aclnn直调

## 3.2需求总体设计

### 3.2.1host侧设计

由于Selu算子不涉及广播操作且个元素间无数据依赖，直接将输入张量作为一维向量处理

#### 3.2.1.1分核策略

获取输入数据总个数：TotalNum。

获取数据类型字节数：DtypeSize。

设定底层硬件内存搬运的对齐块大小：BLOCK\_SIZE(32 Bytes对齐)

计算单次 BLOCK\_SIZE$搬运能包含的元素个数：AlignNum = BLOCK_SIZE/DtypeSIze。

BLOCKNUM=ceil(TotalNUM/AlignNum).

动态核心分配，以32比特对齐要求计算总数据块数量，取数据块数量和硬件可用最大核心数中的较小值作为实际参与计算的核心数。

大小核分配，如果能均分则均分，否则指定前面的核心为大核需要多处理无法均分的数据。

#### 3.2.1.2数据分块和内存优化策略

在单核内部开启Double Buffer以掩盖MTE搬运延时。

LocalMemory使用情况：通过GetCoreMemSize()获取UB内存大小。为输入和输出各自分配BUFFER_NUM块，同时为正数和非正数处理的暂存块设置CalcBufNUM。总逻辑内存块数为AllocNum=BUFFER_NUM*2+CalcBufNUM。

Tile大小计算：单个逻辑块最大可用字节数MaxBlockBytes=floor(UbSize/AllocNUM)。

单块最大可用元素数：MaxBlockNum=floor(MaxBlockByte/DytpeSize)。

对齐后的Tile实际元素数 TileNum=floor（MaxBlockNum/AlignNum)*AlignNum.

#### 3.2.1.3tilingKey规划策略

统一Key值:float16，float32，int8，int32内存排布与切分逻辑一致，Host侧统一使用tilingKey=0。

### 3.2.2kernel侧设计

Kernel侧基于多级流水线并行机制，包含Init、P rocess两个阶段，其中process包含CopyIn Compute CopyOut三个阶段。

#### 3.2.2.1kernel侧实现描述

Init阶段：

接受并解析Host侧下发的Tiling结构体参数(LoopCount、TileNum等)。

获取Global Memory中输入x和输出y的地址，并初始化为Global Tensor

初始化Tpipe流水线，申请队列和缓冲区。

Process阶段：

基于LoopCount进行for循环，在循环中依此调用CopyIn、Compute、CopyOut，形成指令级流水，循环结束后检查TailNum若存在尾块则单独执行一次。

#### 3.2.2.2AscendC实现流程图

![image-20260307170857859](C:\Users\HZ\AppData\Roaming\Typora\typora-user-images\image-20260307170857859.png)



## 3.3算子约束限制

不支持广播

# 四、特性交叉分析

无

# 五、可维可测分析

## 5.1 精度标准

算子计算精度满足AscendOpTest工具默认阈值。

## 5.2 性能标准

所有核计算场景下性能不低于原 TBE 算子 95%，算子整体性能与原 TBE 算子持平。



