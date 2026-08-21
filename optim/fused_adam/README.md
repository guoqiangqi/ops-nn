# FusedAdam

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：

融合Adam优化器，支持将多组参数列表（params、grads、expAvgs、expAvgSqs、maxExpAvgSqs、stateSteps）的参数更新、一阶/二阶动量更新、梯度缩放等操作融合为单个kernel，提升训练场景下的优化器执行效率。

- **计算公式**：

$$
\begin{aligned} 
&\tilde{g}_t = \begin{cases} 
g_t / s & s \neq \text{None} \\ 
g_t & \text{otherwise} 
\end{cases} \\ 

&g_{t+1} = \tilde{g}_t \\

&\hat{g}_t = \begin{cases} 
-\tilde{g}_t & \text{maximize} \\ 
\tilde{g}_t & \text{otherwise} 
\end{cases} \\

&\bar{g}_t = \hat{g}_t + \text{weightDecay} \cdot \theta_t \\  

&m_t=\beta_1 m_{t-1} + (1-\beta_1) \bar{g}_t\\

&v_t=\beta_2 v_{t-1} + (1-\beta_2) \bar{g}_t^2\\

&max\_v_t= \begin{cases} \max(v_t,max\_v_{t-1}) & \text{amsgrad} \\ 
max\_v_{t-1} & \text{otherwise}
\end{cases} \\

&\hat{m}_t=\frac{m_t}{1-\beta_1^t}\\

&\hat{v}_t= \begin{cases} \frac{max\_v_t}{1-\beta_2^t} & \text{amsgrad} \\ 
\frac{v_t}{1-\beta_2^t} & \text{otherwise}
\end{cases} \\

&\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t}+\epsilon} \hat{m}_t \\

&t=t+1

\end{aligned}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1080px"><colgroup>
<col style="width: 155px">
<col style="width: 162px">
<col style="width: 380px">
<col style="width: 276px">
<col style="width: 107px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr></thead>
<tbody>
  <tr>
    <td>paramsRef</td>
    <td>输入/输出</td>
    <td>待更新的模型参数，对应公式中的 θ。函数内会原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grads</td>
    <td>输入/输出</td>
    <td>参数对应的梯度，对应公式中的 g。通常只读，但允许原地修改（如梯度裁剪）。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>expAvgsRef</td>
    <td>输入/输出</td>
    <td>一阶矩估计（动量），对应公式中的 m。函数内原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>expAvgSqsRef</td>
    <td>输入/输出</td>
    <td>二阶矩估计（方差），对应公式中的 v。函数内原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>maxExpAvgSqsRef</td>
    <td>输入/输出</td>
    <td>当 amsgrad=True 时使用的最大二阶矩估计，对应公式中的 max_v。函数内原地更新。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>stateSteps</td>
    <td>输入/输出</td>
    <td>优化步数计数器，对应公式中的 t。</td>
    <td>INT64、FLOAT</td>
    <td>ND</td>
  </tr>
    <tr>
    <td>gradScaleOptional</td>
    <td>可选输入</td>
    <td>可选输入，梯度缩放因子 s，用于混合精度训练（如 Loss Scaling）。若提供，则梯度会先除以该张量再更新。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>foundInfOptional</td>
    <td>可选输入</td>
    <td>可选输入，指示梯度中是否出现无穷大或 NaN 的标记张量。若提供且等于1时，跳过本次更新。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>lr</td>
    <td>属性</td>
    <td>学习率，对应公式中的η，取值范围是(0,1)，默认为0.001。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta1</td>
    <td>属性</td>
    <td>一阶矩估计的衰减率，标量，对应公式中的β1，取值范围是(0,1)，默认为0.9。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>beta2</td>
    <td>属性</td>
    <td>二阶矩估计的衰减率，标量，对应公式中的β2，取值范围是(0,1)，默认为0.999。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>weight_decay</td>
    <td>属性</td>
    <td>权重衰减值，对应公式中的weightDecay，取值范围是(0,1)，默认为0.0。</td>
    <td>FLOAT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>eps</td>
    <td>属性</td>
    <td>用于数值稳定性的小常数，标量，对应公式中的ε，默认为1e-8。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>amsgrad</td>
    <td>属性</td>
    <td>是否启用amsgrad更新模式，对应公式中的amsgrad，默认为False。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>maximize</td>
    <td>属性</td>
    <td>是否为最大化目标函数，对应公式中的maximize，默认为False。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
</tbody></table>

## 约束说明

- paramsRef、expAvgsRef、expAvgSqsRef、maxExpAvgSqsRef、grads的数据类型必须一致，且支持FLOAT16、BFLOAT16、FLOAT32。

- 同一个TensorList中每个Tensor的shape必须一致；paramsRef、expAvgsRef、expAvgSqsRef、maxExpAvgSqsRef、grads对应位置的Tensor的shape也必须一致。

- stateSteps支持INT64、FLOAT32，tensorList长度必须与params一致，TensorList中每个Tensor不能为空且shape最好为\[1\]，否则会取第零个元素作为对应tensor的stateStep值。

- amsgrad为false时，maxExpAvgSqsRef可为空；amsgrad为true时，maxExpAvgSqsRef必选且shape需与paramsRef一致。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn接口 | [test_aclnn_fused_adam](./examples/test_aclnn_fused_adam.cpp) | 通过[aclnnFusedAdam](docs/aclnnFusedAdam.md)接口方式调用FusedAdam算子。 |
