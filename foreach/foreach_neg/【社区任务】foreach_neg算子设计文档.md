# 一、需求背景
## 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求
## 1.2  背景介绍
### 1.2.1 foreach算子实现优化
基于aclnnForeachNeg算子使用Ascend C编程语言进行优化，使其支持DT_INT16/DT_INT8/DT_UINT8数据类型。
### 1.2.2 foreach_neg算子现状分析
通过对foreach_neg功能分析，当前支持的能力如下：

|  参数| 输入/输出/属性 | 数据类型 | 数据格式|
|--|--|--|--|
| x |输入  | float32、float16、int32、bfloat16 | ND|
|y| 输出|float32、float16、int32、bfloat16 | ND|

计算公式：

$$x = [x_0, x_1, \dots x_{n-1}]$$

$$y = [y_0, y_1, \dots y_{n-1}]$$

$$y_i = -x_i \ (i = 0, 1, \dots n-1)$$

# 二、需求分析

# 三、需求详细设计

# 四、特性交叉分析

# 五、可维可测分析



