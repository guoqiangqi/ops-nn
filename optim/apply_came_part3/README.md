# ApplyCamePart3

## 产品支持情况

下表是 CANN 整体算子的产品支持范围；本仓交付源码的构建目标仅为 Ascend 950，A2/A3 由已有 canndev 实现提供。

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

  设`u`和`m_in`的shape为$[N,M]$。未传入`global_shape`时，$N_g=N$、$M_g=M$；否则$[N_g,M_g]$由`global_shape`指定。

  $$
  scale=(sum\_square\_u/(N_g\times M_g))/clip\_threshold
  $$

  $$
  inverse\_clip=\begin{cases}
  1,&clip\_threshold=0\ \land\ sum\_square\_u=0\\
  0,&clip\_threshold=0\ \land\ sum\_square\_u\ne0\\
  1/scale,&clip\_threshold\ne0\ \land\ scale>1\\
  1,&\text{otherwise}
  \end{cases},\qquad \hat{u}=u\times inverse\_clip
  $$

  $$
  m_{\mathrm{new}}=beta1\times m\_in+(1-beta1)\times \hat{u}
  $$

  $$
  stat=(\hat{u}-m_{\mathrm{new}})^2+eps
  $$

  当`use_first_moment`为`true`时，输出`m_out`为$m_{\mathrm{new}}$；否则输出`m_out`为输入`m_in`。其余输出为：

  $$
  \mathrm{sum\_u\_r}=\operatorname{reduce\_sum}(stat,axis=1)
  $$

  $$
  \mathrm{sum\_u\_c}=\operatorname{reduce\_sum}(stat,axis=0)
  $$

  $$
  \mathrm{sum\_u\_rc}=\operatorname{reduce\_sum}(stat)
  $$

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|:--|:--:|:--|:--|:--:|
|u|输入|表示待裁剪的更新量，为非空二维张量，shape为$[N,M]$。|FLOAT|ND|
|m_in|输入|表示一阶矩估计，为非空二维张量，shape与`u`相同。|FLOAT16、BFLOAT16、FLOAT|ND|
|eps|输入|表示加到二阶统计量中的平滑系数，shape为$[1]$。|FLOAT|ND|
|beta1|输入|表示一阶矩估计的衰减系数，shape为$[1]$。|FLOAT|ND|
|clip_threshold|输入|表示全局裁剪阈值，shape为$[1]$。|FLOAT|ND|
|sum_square_u|输入|表示更新量平方和，shape为$[1]$。|FLOAT|ND|
|global_shape|可选输入|表示计算全局裁剪系数时使用的原始矩阵shape，内容为$[N_g,M_g]$，shape为$[2]$。|INT64|ND|
|use_first_moment|属性|表示是否将更新后的一阶矩估计输出到`m_out`，默认值为`false`。|BOOL|-|
|m_out|输出|表示一阶矩估计输出，shape和数据类型与输入`m_in`相同。|FLOAT16、BFLOAT16、FLOAT|ND|
|sum_u_r|输出|表示`stat`的逐行求和，shape为$[N]$。|FLOAT|ND|
|sum_u_c|输出|表示`stat`的逐列求和，shape为$[M]$。|FLOAT|ND|
|sum_u_rc|输出|表示`stat`的全局求和，shape为$[1]$。|FLOAT|ND|

## 约束说明

- `u`和`m_in`必须为shape相同的非空二维张量。
- `N`、`M`必须大于0，不支持空Tensor；四个标量输入shape必须为$[1]$，`global_shape`提供时shape必须为$[2]$。
- 当`global_shape`未传入时，全局矩阵shape使用`u`的shape。
- 当`use_first_moment`为`false`时，算子仍使用$m_{\mathrm{new}}$计算二阶统计量，但`m_out`保持为输入`m_in`。
- 确定性计算：
  - kernel入口调用`ENABLE_DETERMINISTIC()`并使用schedule mode 1；每个局部累加地址只由一个producer写入，跨核partial按固定producer顺序合并，默认为确定性实现。

## 调用说明

|调用方式|调用样例|说明|
|:--|:--|:--|
|ACLNN|[test_aclnn_apply_came_part3](./examples/arch35/test_aclnn_apply_came_part3.cpp)|通过[aclnnApplyCamePart3](./docs/aclnnApplyCamePart3.md)两段式接口调用。本仓example仅用于验证Ascend 950实现，A2/A3接口由CANN内置实现提供。构建采用`ACLNNTYPE aclnn`，由OpDef自动生成头文件和接口实现并打入`custom_nn/op_api/lib/libcust_opapi.so`。Ascend 950调用须先加载本仓`custom_nn`环境，避免回落到CANN官方同名接口的旧SoC支持列表。|
|GE图模式|[test_geir_apply_came_part3](./examples/arch35/test_geir_apply_came_part3.cpp)|通过[算子IR](./op_graph/apply_came_part3_proto.h)构图并调用ApplyCamePart3算子。示例传入包含可选`global_shape`在内的7个输入，设置`use_first_moment=true`，并校验4个输出的shape、数据类型和数值。|

GE图模式示例使用FLOAT类型的`[2,3]`输入，覆盖全局裁剪、一阶矩更新以及行、列和全局统计量输出。请先安装Ascend 950自定义算子包并加载对应CANN环境，然后在仓库根目录执行：

```bash
bash build.sh --run_example apply_came_part3 graph --soc=ascend950
```

示例运行成功时，`m_out`、`sum_u_r`、`sum_u_c`和`sum_u_rc`均会输出`[PASS]`校验信息，命令最终输出`Run test_geir_apply_came_part3 success.`。

## 参考资源

- [算子设计说明](docs/DESIGN.md)

正式验收主表统一归档在 myOpen 交付件
`changwei_deliverables/august/ApplyCamePart3/05_test_result/`。ops-nn 仅保留可复现的测试源码、脚本与固定输入用例。
