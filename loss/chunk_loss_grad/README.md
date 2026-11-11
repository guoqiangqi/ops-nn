# ChunkLossGrad

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：计算ChunkLoss的权重梯度。根据隐藏状态、投影权重和正向保存的softmax统计量，重算词表得分，输出经归一化及上游梯度缩放后的`grad_weight`。本算子不接收或输出`grad_hidden`。
- 计算公式：

  $$
  \ell_{ij}=\sum_{k=0}^{H-1}h_{ik}W_{jk}
  $$

  $$
  p_{ij}=\frac{\exp(\ell_{ij}-m_i)}{s_i},\qquad
  g_{ij}=\begin{cases}
  0,&y_i=\mathrm{ignoreIndex}\\
  \alpha\left(p_{ij}-\mathbf{1}[j=y_i]\right),&y_i\ne\mathrm{ignoreIndex}
  \end{cases}
  $$

  $$
  D_{jk}=q\sum_{i=0}^{N-1}g_{ij}h_{ik}
  $$

  其中，$N$为当前调用的token数量，$H$为隐藏维度，$V$为词表大小；$h$、$W$、$y$分别对应`hidden`、`weight`和`labels`；$\alpha$对应`alpha`；$m$、$s$分别对应`softmax_max`和`softmax_sum`；$q$对应`grad_output`；$D$对应输出`grad_weight`。$\mathbf{1}[j=y_i]$在$j=y_i$时为1，否则为0。

  `softmax_max`和`softmax_sum`分别为对应正向计算中每个token的词表得分最大值及减去该最大值后的指数和：

  $$
  m_i=\max_{0\le j<V}\ell_{ij},\qquad
  s_i=\sum_{j=0}^{V-1}\exp(\ell_{ij}-m_i)
  $$

## 参数说明

<table style="table-layout: fixed; width: 1200px">
<colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 600px">
  <col style="width: 200px">
  <col style="width: 100px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>hidden</td>
    <td>输入</td>
    <td>隐藏状态，对应公式中的h，shape为[N,H]。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>weight</td>
    <td>输入</td>
    <td>投影权重，对应公式中的W，shape为[V,H]。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>labels</td>
    <td>输入</td>
    <td>每个token的正确类别索引，对应公式中的y，shape为[N]。</td>
    <td>INT64</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>alpha</td>
    <td>属性</td>
    <td>全局归一化系数，对应公式中的α，等于正向损失归一化分母的倒数；ACLNN接收double，Host转换为FLOAT32参与计算。</td>
    <td>FLOAT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>softmax_max</td>
    <td>输入</td>
    <td>正向保存的逐token词表得分最大值，对应公式中的m，shape为[N]。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>softmax_sum</td>
    <td>输入</td>
    <td>正向保存的逐token稳定化指数和，对应公式中的s，shape为[N]。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad_output</td>
    <td>输入</td>
    <td>损失的上游梯度，对应公式中的q，shape为[1]；可为正、负或零，单独求当前损失的梯度时传入1。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>ignore_index</td>
    <td>属性</td>
    <td>需忽略的标签值，与正向一致，默认-100；匹配token的整行得分梯度为零。</td>
    <td>INT64</td>
    <td>-</td>
  </tr>
  <tr>
    <td>grad_weight</td>
    <td>输出</td>
    <td>权重梯度，对应公式中的D，shape为[V,H]，数据类型与weight一致。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## 约束说明

- 所有Tensor均为必选参数，须位于同一Device，采用ND格式，支持非连续Tensor，不支持空Tensor。`hidden`、`weight`和`grad_weight`的数据类型须相同。
- Atlas A2、Atlas A3及Ascend 950系列产品均默认支持确定性计算。
- N、H、V均为正整数且不超过2147483647；N×H和V×H均不超过⌊(2^63−1)/4⌋。实际可执行规模还受Device内存和矩阵乘资源限制。
- 非忽略标签须满足0≤labels[i]<V；`ignore_index`对应ACLNN的ignoreIndex参数，须与正向一致。匹配标签的token不贡献权重梯度；不提供标签平滑参数。
- `alpha`为必选主机标量，传入对应正向归一化常数的倒数；按全局有效token数平均时传入其倒数，跨chunk调用保持不变。ACLNN接收double，要求其为有限正数、不超过FLOAT32最大有限值，且转换为FLOAT32后仍大于0；Kernel按转换后的FLOAT32值计算。PyTorch传入Python float。`grad_output`仍为shape为[1]的FLOAT32 Tensor，不支持0维Tensor或按token广播。
- `softmax_max`和`softmax_sum`须来自当前`hidden`和`weight`对应的同一次正向计算；`softmax_sum`须为有限正值，不是logsumexp。调用方须保证缓存与输入内容一致。
- 输入及重算词表得分应为有限值。矩阵乘部分和、概率计算和梯度累加使用FLOAT32，梯度矩阵乘及输出涉及低精度转换，可能产生舍入、下溢或溢出。
- 输出已包含一次乘以`alpha`和一次乘以`grad_output`。跨chunk调用时共用同一全局`alpha`，各chunk使用对应的缓存，并由调用方累加各次输出。
- 支持转置、正步长切片及带storage offset的非连续ND视图，输入也支持零stride展开。ACLNN将输入转换为连续Tensor后执行计算，并将结果写回输出视图；非连续布局可能增加搬运及workspace。输出元素之间不得共享存储位置。
- 输出存储不得与输入重叠。异步执行完成前，输入、缓存、输出及workspace须保持有效；跨Stream使用时须建立执行依赖。Tensor值域和缓存内容由调用方保证，Host不通过同步读取Device数据校验。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| aclnn接口 | [test_aclnn_chunk_loss_backward](examples/test_aclnn_chunk_loss_backward.cpp) | 通过[aclnnChunkLossBackward](docs/aclnnChunkLossBackward.md)两段式接口调用，先调用`aclnnChunkLossBackwardGetWorkspaceSize`获取workspace大小及执行器，再调用`aclnnChunkLossBackward`执行计算。 |
| PyTorch接口 | [接口实现](pytorch/chunk_loss_grad.cpp) | 编译并加载[PyTorch扩展](pytorch/CMakeLists.txt)后，通过[接口实现](pytorch/chunk_loss_grad.cpp)注册的`torch.ops.npu.chunk_loss_grad`调用，依次传入hidden、weight、labels、alpha、softmax_max、softmax_sum、grad_output，可选ignore_index默认-100，返回grad_weight；其中alpha为Python float，其余六项为NPU Tensor。 |

## 测试

ST采用ATK双标杆比较：融合ACLNN、NPU小算子拼接与CPU高精度真值。用例和插件位于[aclnnChunkLossBackward](tests/st/aclnnChunkLossBackward/)目录；运行前加载CANN、ATK及目标芯片对应的自定义算子包，并设置`ATK_CUSTOM_OPP_PATH`为`libcust_opapi.so`的完整路径。

```bash
cd loss/chunk_loss_grad/tests/st/aclnnChunkLossBackward

# 根据YAML生成候选用例，再筛选200条双标杆用例；JSON采用单行格式。
atk case -f aclnnChunkLossBackward.yaml -p generate_aclnnChunkLossBackward.py -s 42
python generate_aclnnChunkLossBackward.py \
    --merge result/aclnnChunkLossBackward/json/all_aclnnChunkLossBackward.json

# 0、1是当前可见设备编号，需有两张可见NPU。
atk node --backend pyaclnn --devices 0 \
    node --backend npu --devices 1 \
    task -c atk_aclnnChunkLossBackward.json \
    -p executor_aclnnChunkLossBackward.py \
    --task accuracy -mt 4 -to 60 --save_report_json
```

默认保留200条双标杆用例和17条异常用例，覆盖两种dtype、shape边界、属性取值、数值及视图回归。需要完整集合时，在生成脚本中追加`--count 0 --output-dir <外部目录>`，避免将大文件写进入库用例。

非连续输入测试在ATK任务中追加`-si non_contiguous -si_ratio 1.0`；确定性测试使用`accuracy_dc`任务。异常参数使用`atk_aclnnChunkLossBackward_abn.json`并沿用上述节点配置，精度模式为`single_bm`，预期错误码161002；检查`pyaclnn`节点的错误码匹配结果。以原始报告中的比较结论为准，进程退出码不代表精度通过。
