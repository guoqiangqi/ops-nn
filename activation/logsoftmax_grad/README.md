# LogSoftmaxGrad

## 1. 需求背景

### 1.1 需求来源
通过社区任务完成开源仓算子贡献的需求

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxGrad 算子实现优化
基于LogSoftmaxGrad算子历史TBE版本使用Ascend C编程语言进行优化。
LogSoftmaxGrad算子（TBE）实现路径和相关API路径
LogSoftmaxGrad算子实现路径为：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic
LogSoftmaxGrad算子实现中的API路径：/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/tbe/dsl

#### 1.2.2 LogSoftmaxGrad 算子现状分析
通过对LogSoftmaxGrad算子TBE版本的功能分析，当前支持的能力如下：
1) input_dy, input_x, output_z 支持 float16, float, bfloat16 三种格式的输入。
2) 属性 axis 支持 int 输入或者 list int 输入，默认值是-1
3) LogSoftmaxGrad算子不需要对输入进行广播
4) 算子实现调用的tbe接口如下：
    - tbe.cast_to