# INTrainingUpdateGradGammaBeta

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

除 Ascend 950 外的产品沿用 CANN 已有实现；本目录新增的 Ascend C 实现仅面向 Ascend 950。

## 功能说明

本算子用于 InstanceNorm 训练反向传播的参数梯度归约。它分别将 `res_gamma` 和 `res_beta`
沿第 0 维求和并保留规约维，得到 `pd_gamma` 和 `pd_beta`：

$$
pd\_gamma = \sum_{n=0}^{N-1} res\_gamma[n, \ldots], \qquad
pd\_beta = \sum_{n=0}^{N-1} res\_beta[n, \ldots].
$$

输出 shape 与输入 shape 相同，但第 0 维固定为 1。

## 参数说明

<table>
<col style="width: 170px"><col style="width: 170px"><col style="width: 200px"><col style="width: 200px"><col style="width: 170px">
<tr><td>参数名</td><td>输入/输出/属性</td><td>描述</td><td>数据类型</td><td>数据格式</td></tr>
<tr><td>res_gamma</td><td>输入</td><td>`gamma` 梯度的部分和，规约轴为第 0 维。</td><td>float32</td><td>NCHW、NHWC、NCDHW、NDHWC、ND</td></tr>
<tr><td>res_beta</td><td>输入</td><td>`beta` 梯度的部分和，shape、数据类型和数据格式须与 `res_gamma` 完全相同。</td><td>float32</td><td>与 `res_gamma` 相同</td></tr>
<tr><td>pd_gamma</td><td>输出</td><td>`res_gamma` 沿第 0 维求和并保留规约维的结果。</td><td>float32</td><td>与输入相同</td></tr>
<tr><td>pd_beta</td><td>输出</td><td>`res_beta` 沿第 0 维求和并保留规约维的结果，shape 与 `pd_gamma` 相同。</td><td>float32</td><td>与输入相同</td></tr>
</table>

## 约束说明

- 本算子无属性，规约轴固定为第 0 维并保留规约维。
- 两个输入必须具有相同的 shape、数据类型和数据格式，不支持广播。
- 输入 rank 恒为 4 或 5，对全部数据格式生效（ND 亦不豁免）：NCHW、NHWC 对应 4 维输入，NCDHW、NDHWC 对应 5 维输入；ND 用作稠密张量内部执行视图（与四种公有格式的稠密布局逐元素一致），rank 同样须为 4 或 5。rank 为 0、1、2、3 或大于等于 6 的输入一律拒绝。
- 各维取值无额外上限限制：各维为非负 int64（实际上限由设备内存与全 shape 元素总数约束），不设逐维数值上限；第 0 维与其他维的边界行为一致（0 维触发空集/空张量语义，见下）。
- 数值语义：累加器恒为 fp32（编译期禁止降精度）。实现存在两条内部累加链，具体路由由 tiling 依据 shape 与平台参数（核数、UB 容量）内部决定，不构成公开承诺。
  - 行序顺序累加链：与 numpy 沿第 0 维逐行 fp32 朴素累加同语义（中间部分和的溢出与 ±Inf/NaN 传播行为也与朴素 fp32 累加一致）。
  - 预缩放树形折叠链：按 K = ceil(log2(N)) 做 2 的幂统一预缩放，保证任意中间部分和不超过 fp32 最大可表示值；输入含 NaN 的列输出 NaN，同列 +Inf 与 -Inf 并存时产生 NaN。输出由边界合并式 out = fl(j·M) + fl(S·2^K) 给出（S 为剔除精确边界值后的主链树根，j 为该列精确 ±FLT_MAX 边界值的带符号计数，无边界值时 j=0、S 即全量树根）：真总和超过 fp32 最大可表示值的列输出 ±Inf；精确 ±FLT_MAX 边界值不进主链（避免远小于它的普通值被舍入吞没）；含边界值的列在真总和有限但 S·2^K 或 j·M 单项溢出的混排形态下可能输出 ±Inf（各项分别按 fp32 溢出语义求值，非整体 fp64 等价）。
  - 已知精度限制：精确 ±FLT_MAX 边界值的抽取与计数合并目前仅在部分路由生效（行序链无此需要；树形链的 base tail-A 路由已实现）。在树形链的其余路由（非规约维全为 1 的退化布局与多核分组路由）上，精确 ±FLT_MAX 边界值与远小于它的普通值同列混排且近对消时，普通值贡献可能被舍入吞没（列级相对误差可至 1）。
  - 同一输入在相同 tiling 配置下累加顺序固定、结果可复现。
- 支持动态 shape 与动态 rank：shape/dtype 推导阶段对 unknown-rank 输入原样透传、对含 -1 未知维的 shape 原样拷贝；执行阶段具体化后的 shape 仍须满足上述 rank 约束且各维非负（任何负维拒绝）。
- 第 0 维为 0 时执行空集求和，输出元素为 0；非规约维为 0 时输出为空张量。
- 输入与输出均须为连续稠密张量（调用方内存义务）：不支持转置、切片、步长变化等非连续视图，调用方持有此类视图时须先转换为连续内存再构图传入；带存储偏移的连续视图等价于以数据起始地址为基址的稠密张量。输出必须为连续稠密张量，不支持非连续输出。
- 输入仅读、输出独立写（调用方内存义务）：不支持输入与输出内存重叠（alias）与原地修改，调用后输入内容保持不变。
- 以下约束由算子在 GE 图编译阶段（shape/dtype 推导或 tiling 校验）拒绝并返回失败，图执行不启动：数据类型与数据格式（含两输入一致性）、rank 与 shape 一致性、origin 数据格式与 rank 的配对（unknown-rank 输入在推导阶段暂缓、具体化后在 tiling 复核）、动态维负值。各拒绝分支均产出算子侧诊断日志，失败原因可通过 GE 运行日志（plog）或 `GEGetErrorMsgV2` 获取；本算子不承诺公开数值错误码，错误语义以日志信息为准。
- 输出 shape 与 dtype 由推导决定：GE 图模式下输出 tensor 由框架按推导结果分配（shape 为输入 shape 第 0 维置 1、dtype 与输入相同）。调用方构图时声明的输出 shape 不会被本算子校验拒绝——GEIR 通路在推导回调前会清空声明 shape，属该通路的已知限制；输出内容始终按推导 shape 写出。
- 连续性与内存不重叠不在图编译阶段校验之列：shape/dtype 推导与 tiling 校验没有内存地址与步长输入通道，违反连续性或内存重叠义务的调用不会被编译期拒绝，行为未定义。
- 本目录不提供 aclnn 单算子接口，也不提供 PyTorch/TensorFlow 扩展通路，唯一调用方式为 GE图模式。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:---|:---|:---|
| GE图模式 | [构图样例](examples/test_geir_in_training_update_grad_gamma_beta.cpp) | 通过[算子IR](op_graph/in_training_update_grad_gamma_beta_proto.h)创建 `INTrainingUpdateGradGammaBeta` 节点。 |
