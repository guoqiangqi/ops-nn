# ApplyCamePart3

## 产品支持情况

|产品|是否支持|
|:--|:--:|
|<term>Ascend 950PR/Ascend 950DT</term>|√|
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>|√|
|<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>|√|
|<term>Atlas 200I/500 A2 推理产品</term>|×|
|<term>Atlas 推理系列产品</term>|×|
|<term>Atlas 训练系列产品</term>|×|

## 功能说明

- 算子功能：实现CAME（Commutative Adam with Momentum Estimator）优化器的第三阶段计算。算子对更新量进行全局裁剪，计算一阶矩估计，并输出按行、按列和全局的二阶统计量。
- 计算公式：

  设`u`和`m`的shape为$[N,M]$。未传入`globalShapeOptional`时，$N_g=N$、$M_g=M$；否则$[N_g,M_g]$由`globalShapeOptional`指定。

  $$
  scale=\frac{sumSquareU}{N_g\times M_g\times clipThreshold}
  $$

  $$
  \hat{u}=\frac{u}{\max(1,scale)}
  $$

  $$
  m_{new}=beta1\times m+(1-beta1)\times \hat{u}
  $$

  $$
  stat=(\hat{u}-m_{new})^2+eps
  $$

  当`useFirstMoment`为`true`时，输出`mOut`为$m_{new}$；否则输出`mOut`为输入`m`。其余输出为：

  $$
  sumUR=\operatorname{reduce\_sum}(stat,axis=1)
  $$

  $$
  sumUC=\operatorname{reduce\_sum}(stat,axis=0)
  $$

  $$
  sumURc=\operatorname{reduce\_sum}(stat)
  $$

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|:--|:--:|:--|:--|:--:|
|u|输入|表示待裁剪的更新量，为非空二维张量，shape为$[N,M]$。|FLOAT|ND|
|m|输入|表示一阶矩估计，为非空二维张量，shape与`u`相同。|FLOAT16、BFLOAT16、FLOAT|ND|
|eps|输入|表示加到二阶统计量中的平滑系数，shape为$[1]$。|FLOAT|ND|
|beta1|输入|表示一阶矩估计的衰减系数，shape为$[1]$。|FLOAT|ND|
|clipThreshold|输入|表示全局裁剪阈值，shape为$[1]$。|FLOAT|ND|
|sumSquareU|输入|表示更新量平方和，shape为$[1]$。|FLOAT|ND|
|globalShapeOptional|可选输入|表示计算全局裁剪系数时使用的原始矩阵shape，内容为$[N_g,M_g]$，shape为$[2]$。|INT64|ND|
|useFirstMoment|属性|表示是否将更新后的一阶矩估计输出到`mOut`，默认值为`false`。|BOOL|-|
|mOut|输出|表示一阶矩估计输出，shape和数据类型与输入`m`相同。|FLOAT16、BFLOAT16、FLOAT|ND|
|sumUR|输出|表示`stat`的逐行求和，shape为$[N]$。|FLOAT|ND|
|sumUC|输出|表示`stat`的逐列求和，shape为$[M]$。|FLOAT|ND|
|sumURc|输出|表示`stat`的全局求和，shape为$[1]$。|FLOAT|ND|

## 约束说明

- `u`和`m`必须为shape相同的非空二维张量。
- 当`globalShapeOptional`未传入时，全局矩阵shape使用`u`的shape。
- 当`useFirstMoment`为`false`时，算子仍使用$m_{new}$计算二阶统计量，但`mOut`保持为输入`m`。
- 确定性计算：
  - 本算子默认非确定性实现，支持配置开启确定性计算。

## 调用说明

|调用方式|调用样例|说明|
|:--|:--|:--|
|ACLNN内部ABI验证|-|当前CANN的`libopapi.so`含`aclnnApplyCamePart3`内部ABI，但SDK未提供公开头文件；该ABI已在Ascend 950真机验证，不作为正式公开API承诺。|
|GE图模式|-|通过GE图模式调用ApplyCamePart3算子。|

## 参考资源

- [算子设计说明](docs/DESIGN.md)
