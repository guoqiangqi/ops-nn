# 一、需求背景
## 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求
## 1.2  背景介绍
### 1.2.1 ForeachNeg算子实现优化
基于aclnnForeachNeg算子使用Ascend C编程语言进行优化，使其支持DT_INT16/DT_INT8/DT_UINT8数据类型。
### 1.2.2 ForeachNeg算子现状分析
通过对ForeachNeg功能分析，当前支持的能力如下：

|  参数| 输入/输出/属性 | 数据类型 | 数据格式|
|--|--|--|--|
| x |输入  | float32、float16、int32、bfloat16 | ND|
|y| 输出|float32、float16、int32、bfloat16 | ND|

计算公式：

$$x = [x_0, x_1, \dots x_{n-1}]$$

$$y = [y_0, y_1, \dots y_{n-1}]$$

$$y_i = -x_i \ (i = 0, 1, \dots n-1)$$

### 1.2.3 ForeachNeg算子功能分析
ForeachNeg算子功能：计算输入张量列表中每个张量的相反数。

$$y_i = -x_i \ (i = 0, 1, \dots n-1)$$
输入：x

输出：y

支持数据类型：float32、float16、int32、bfloat16
# 二、需求分析
## 2.1 需求描述
使用Ascend C 编程语言实现ForeachNeg算子，使其支持DT_INT16/DT_INT8/DT_UINT8数据类型。
## 2.2 需求拆解
1.修改 https://gitcode.com/cann/ops-nn/tree/master/foreach/foreach_neg 目录下的文件，使其支持DT_INT16/DT_INT8/DT_UINT8数据

2.修改相应文档
# 三、需求详细设计
## 3.1 算子分析
### 3.1.1 数学公式
$$y_i = -x_i \ (i = 0, 1, \dots n-1)$$
### 3.2.2 支持数据类型
支持数据类型：float32、float16、int32、bfloat16

### 3.2.3 支持形状
列表中所有张量的shape必须完全一样，支持任意维度，不支持广播。
## 3.2 算子实现

## 3.3 支持硬件

| 支持的芯片版本 |涉及勾选  | 
|--|--|
| Atlas A2 训练系列产品/Atlas A3 系列产品 | √ | 
## 3.4 算子约束限制
不支持广播。

# 四、可维可测分析
## 4.1 精度标准/性能标准
无

## 4.2 兼容性分析
新算子不涉及兼容性。



