# SingleLayerLstmGrad

## 产品支持情况

| 产品                                                                            | 是否支持 |
| :------------------------------------------------------------------------------ | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                                                |    √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>                          |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                                          |    ×     |
| <term>Atlas 推理系列产品</term>                                                 |    ×     |
| <term>Atlas 训练系列产品</term>                                                  |    ×     |

## 功能说明

### 架构与类型配置

- `ascend910b` / `ascend910_93`：保留原 FP32/FP16 OpDef 组合，使用 `op_kernel/single_layer_lstm_grad.cpp`。
- `ascend950`：通过独立 `OpAICoreConfig` 注册 FP32/FP16/BF16，使用 `op_kernel/arch35/single_layer_lstm_grad.cpp`。所有浮点输入、保存状态和梯度输出使用同一声明类型。kernel 内部将输入拓宽到 FP32，并以 FP32 累加后收窄输出；不保留跨算子 FP32 缓存。
- 950 的 regbase 路径使用 `DTYPE_W`。窄类型的大形状路径先在私有 workspace 中拓宽输入并重算，再调用 FP32 matmul/反向路径，最后收窄输出；不将低精度内存直接解释为 FP32。

950 的 FP16/BF16 反向在 kernel 内用 `x/w/init_h/init_c/b` 重算 FP32 门值与状态，再执行反向递推，避免对已舍入缓存求导造成的精度损失。外部七类缓存及梯度仍为声明 dtype；FP32 重算结果仅在本次 kernel 内使用。小形状路径按 AIV 独立处理批次块；大形状路径使用私有 workspace，并在时间步之间同步跨核生成的隐藏状态。

窄类型 `b` 支持原来的融合 bias `[4H]`，也支持按 `bias_ih`、`bias_hh` 顺序拼接的 `[8H]`。公共 ACLNN 适配使用后者，在 kernel 内拓宽后相加；`db` 始终是 `[4H]`，适配层将同一个导数分别映射回两份 bias。FP32 及 910b/910_93 的原有 bias 路径不变。

TTK 用例和独立参考实现位于 `tests/st`：`golden.py`、500 条正向加反向用例、39 条接口拒绝用例。主表从冻结的正向500条逐行派生（434条训练母用例、66条推理母用例转训练黑盒补充），包括母表中的stress，不另加压力用例。拒绝用例单独统计。

CSV 使用 `npu_vf_testkits.lstm_train` 入口，运行前需安装该 Python 包。NPU 反向调用 `aclnnLstmBackward → l0op::SingleLayerLstmGrad → packaged kernel`。参考使用 CPU FP64 和同声明 dtype 的 CUDA，输出为 `(y, h_n, c_n, dx, dh0, dc0, *dparams)`。

输入顺序为 `(input, hx, params, dy, dh_n, dc_n, has_biases, num_layers, dropout, train, bidirectional, batch_first)`。三个上游梯度的shape分别匹配`y/h_n/c_n`，dtype与input一致；每行的范围和测试目的显式写在CSV中。所有反向行使用`train=True`。测试框架生成一次输入、转换到声明dtype，再向三方分发；CPU FP64 golden仅提升同一份输入，不重新采样。NaN/±Inf及dtype边界行必须实际生成指定值，不能替换成有限普通随机数。无内部cosine或环境变量选种子路径；旧九参数适配器不兼容，应显式报错。

新反向表与旧反向500+6不是同一批数学输入，旧通过率不能迁移。CSV的remark记录母用例名、生成版本、母表SHA256、上游梯度测试义务和输出shape。正向CSV、golden和历史结果保持不变。主表生成、加载、执行必须分别核对500条；生成成功不是设备精度通过。

- 算子功能：单层单向LSTM的反向传播，计算正向输入x、权重w、偏置b、初始隐藏状态initH与初始细胞状态initC的梯度。

- 计算公式：

单层LSTM反向传播计算

**前向传播公式**

| 组件 | 公式 |
|------|------|
| 输入拼接 | $\mathbf{z}_t = \begin{bmatrix} \mathbf{x}_t \\ \mathbf{h}_{t-1} \end{bmatrix}$ |
| 遗忘门 | $\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{z}_t + \mathbf{b}_f)$ |
| 输入门 | $\mathbf{i}_t = \sigma(\mathbf{W}_i \mathbf{z}_t + \mathbf{b}_i)$ |
| 候选状态 | $\mathbf{g}_t = \tanh(\mathbf{W}_g \mathbf{z}_t + \mathbf{b}_g)$ |
| 输出门 | $\mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{z}_t + \mathbf{b}_o)$ |
| 细胞状态 | $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \mathbf{g}_t$ |
| 隐藏状态 | $\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$ |

其中：

- $\sigma$ 是sigmoid函数
- $\odot$ 表示逐元素乘法(Hadamard product)
- $W_*$ 是可学习的权重矩阵
- $b_*$ 是可学习的偏置项

**反向传播变量定义**

- 总损失：标量 $L$；调用方分别提供输出序列、末端隐藏状态和末端细胞状态的上游梯度 `dy`、`dh`、`dc`。
- 隐藏状态梯度：$\delta\mathbf{h}_t = \frac{\partial L}{\partial \mathbf{h}_t}$
- 细胞状态梯度：$\delta\mathbf{c}_t = \frac{\partial L}{\partial \mathbf{c}_t}$

**反向传播算法（时间步 $t \rightarrow t-1$）**

**初始化**

$$
\delta\mathbf{h}_{\text{next}} = \mathrm{dh}, \quad \delta\mathbf{c}_{\text{next}} = \mathrm{dc}
$$

### 循环 $t = T - 1$ 到 $0$

以下以 `direction=UNIDIRECTIONAL` 为例，时间步从0编号；`init_h/init_c`提供第0步之前的状态。`dh/dc`在公式中省略shape为1的首维。

1. **当前隐藏状态梯度**

   $$
   \delta\mathbf{h}_t = \mathrm{dy}_t + \delta\mathbf{h}_{\text{next}}
   $$
2. **当前细胞状态梯度**

   $$
   \delta\mathbf{c}_t = \delta\mathbf{h}_t \odot \mathbf{o}_t \odot (1 - \tanh^2(\mathbf{c}_t)) + \delta\mathbf{c}_{\text{next}}
   $$
3. **门控梯度计算**

   $$
   \delta\mathbf{o}_t = \delta\mathbf{h}_t \odot \tanh(\mathbf{c}_t) \odot \mathbf{o}_t \odot (1 - \mathbf{o}_t)
   $$

   $$
   \delta\mathbf{g}_t = \delta\mathbf{c}_t \odot \mathbf{i}_t \odot (1 - \mathbf{g}_t^2)
   $$

   $$
   \delta\mathbf{i}_t = \delta\mathbf{c}_t \odot \mathbf{g}_t \odot \mathbf{i}_t \odot (1 - \mathbf{i}_t)
   $$

   $$
   \delta\mathbf{f}_t = \delta\mathbf{c}_t \odot \mathbf{c}_{t-1} \odot \mathbf{f}_t \odot (1 - \mathbf{f}_t)
   $$
4. **参数梯度累加**

   $$
   \frac{\partial L}{\partial \mathbf{W}_f} \mathrel{+}= \delta\mathbf{f}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_f} \mathrel{+}= \delta\mathbf{f}_t
   $$

   $$
   \frac{\partial L}{\partial \mathbf{W}_i} \mathrel{+}= \delta\mathbf{i}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_i} \mathrel{+}= \delta\mathbf{i}_t
   $$

   $$
   \frac{\partial L}{\partial \mathbf{W}_g} \mathrel{+}= \delta\mathbf{g}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_g} \mathrel{+}= \delta\mathbf{g}_t
   $$

   $$
   \frac{\partial L}{\partial \mathbf{W}_o} \mathrel{+}= \delta\mathbf{o}_t \mathbf{z}_t^\top
   $$

   $$
   \frac{\partial L}{\partial \mathbf{b}_o} \mathrel{+}= \delta\mathbf{o}_t
   $$
5. **传播到前一时刻**

   $$

   \delta\mathbf{z}_t = \mathbf{W}_f^\top \delta\mathbf{f}_t + \mathbf{W}_i^\top \delta\mathbf{i}_t + \mathbf{W}_g^\top \delta\mathbf{g}_t + \mathbf{W}_o^\top \delta\mathbf{o}_t
   $$

   $$
   \delta\mathbf{x}_t = \delta\mathbf{z}_t[0:I], \quad
   \delta\mathbf{h}_{\text{prev}} = \delta\mathbf{z}_t[I:I+H]
   $$

   $$
   \delta\mathbf{c}_{\text{prev}} = \delta\mathbf{c}_t \odot \mathbf{f}_t
   $$
6. **更新传播变量**

   $$
   \delta\mathbf{h}_{\text{next}} \leftarrow \delta\mathbf{h}_{\text{prev}}
   $$

   $$
   \delta\mathbf{c}_{\text{next}} \leftarrow \delta\mathbf{c}_{\text{prev}}
   $$

**梯度计算原理**

**细胞状态梯度推导**

$$
\delta\mathbf{c}_t = \frac{\partial L}{\partial \mathbf{h}_t} \frac{\partial \mathbf{h}_t}{\partial \mathbf{c}_t} + \frac{\partial L}{\partial \mathbf{c}_{t+1}} \frac{\partial \mathbf{c}_{t+1}}{\partial \mathbf{c}_t}
$$

其中：

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{c}_t} = \mathbf{o}_t \odot (1 - \tanh^2(\mathbf{c}_t))
$$

$$
\frac{\partial \mathbf{c}_{t+1}}{\partial \mathbf{c}_t} = \mathbf{f}_{t+1}
$$

**遗忘门梯度推导**

$$
\delta\mathbf{f}_t = \frac{\partial L}{\partial \mathbf{a}_f^t} = \delta\mathbf{c}_t \odot \mathbf{c}_{t-1} \odot \mathbf{f}_t \odot (1 - \mathbf{f}_t)
$$

**参数梯度推导**

$$
\frac{\partial L}{\partial \mathbf{W}_f} = \sum_{t=1}^{T} \delta\mathbf{f}_t \mathbf{z}_t^\top
$$

**LSTM梯度流动特性**
**细胞状态直接连接的梯度（固定门值，不含经隐藏状态反馈的其他路径）**

$$
\frac{\partial \mathbf{c}_T}{\partial \mathbf{c}_1} = \prod_{k=2}^{T} \mathbf{f}_k \quad \text{(对角矩阵)}
$$

- **参数说明：**

以下为内部算子 `SingleLayerLstmGrad` 的参数，不是公共 `aclnnLstmBackward` 的参数列表。`T`为序列长度，`B`为batch大小，`I`为输入特征数，`H`为隐藏状态特征数。

所有浮点输入、保存状态及梯度输出使用同一dtype：950支持FLOAT（FP32）、FLOAT16（FP16）、BFLOAT16（BF16）；910B/910_93仅支持FLOAT、FLOAT16。内部FP32累加或重算不改变该接口约束。

<table>
  <thead>
    <tr><th>参数名</th><th>输入/输出/属性</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
  </thead>
  <tbody>
  <tr>
    <td>x</td>
    <td>输入</td>
    <td>输入序列，shape为<code>[T, B, I]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>w</td>
    <td>输入</td>
    <td>融合权重，shape为<code>[4H, I+H]</code>；列方向先输入权重<code>W_ih</code>，后循环权重<code>W_hh</code>，行方向门序由<code>gate_order</code>指定。与正向SingleLayerLstm的权重布局互为转置。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>b</td>
    <td>可选输入</td>
    <td>融合偏置，通常为<code>[4H]</code>。950的FLOAT16/BFLOAT16还支持<code>[8H]</code>：依次存放两份原始<code>bias_ih</code>、<code>bias_hh</code>，在kernel内部拓宽后相加。省略表示无偏置。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>可选输入</td>
    <td>正向主输出，shape为<code>[T, B, H]</code>。当前公共<code>aclnnLstmBackward</code>适配传空，隐藏状态由<code>h</code>提供。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>init_h</td>
    <td>输入</td>
    <td>正向初始隐藏状态，shape为<code>[1, B, H]</code>；不同于SingleLayerLstm正向内部输入的<code>[B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>init_c</td>
    <td>输入</td>
    <td>正向初始细胞状态，shape为<code>[1, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>h</td>
    <td>输入</td>
    <td>正向保存的每个时间步隐藏状态，shape为<code>[T, B, H]</code>，不是仅最后一步的<code>h_n</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>c</td>
    <td>输入</td>
    <td>正向保存的每个时间步细胞状态，shape为<code>[T, B, H]</code>，不是仅最后一步的<code>c_n</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dy</td>
    <td>输入</td>
    <td>对整段正向输出序列的上游梯度，shape为<code>[T, B, H]</code>。与<code>dh</code>是独立输入，两者在对应时间步累加。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dh</td>
    <td>输入</td>
    <td>对该方向末端隐藏状态的上游梯度，shape为<code>[1, B, H]</code>。不需要此梯度时传同shape的零张量，不可省略。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dc</td>
    <td>输入</td>
    <td>对该方向末端细胞状态的上游梯度，shape为<code>[1, B, H]</code>。不需要此梯度时传同shape的零张量，不可省略。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>i</td>
    <td>输入</td>
    <td>正向保存的输入门sigmoid激活值，shape为<code>[T, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>j</td>
    <td>输入</td>
    <td>正向保存的候选细胞状态tanh激活值（公式中的g），shape为<code>[T, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>f</td>
    <td>输入</td>
    <td>正向保存的遗忘门sigmoid激活值，shape为<code>[T, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>o</td>
    <td>输入</td>
    <td>正向保存的输出门sigmoid激活值，shape为<code>[T, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>tanhct</td>
    <td>输入</td>
    <td>正向保存的<code>tanh(c)</code>，shape为<code>[T, B, H]</code>；对应SingleLayerLstm的输出<code>tanhc</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seq_length</td>
    <td>可选输入</td>
    <td>逐时间步的有效位置掩码，shape为<code>[T, B, H]</code>，有效位置为1、无效位置为0；不是正向内部接口的INT64长度标量。950的FLOAT16/BFLOAT16路径不支持传入该掩码；非packed公共调用传空。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dw</td>
    <td>输出</td>
    <td>融合权重梯度，shape为<code>[4H, I+H]</code>；布局、门序与<code>w</code>一致。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>db</td>
    <td>输出</td>
    <td>有偏置时为融合偏置梯度，shape为<code>[4H]</code>（不是<code>[4, H]</code>）。即使<code>b</code>为<code>[8H]</code>，也只输出一份<code>[4H]</code>；两份原始bias的导数相同，由公共适配分别返回。无偏置时l0op分配占位输出，不作为有效偏置梯度读取。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dx</td>
    <td>输出</td>
    <td>输入序列梯度，shape为<code>[T, B, I]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dh_prev</td>
    <td>输出</td>
    <td>初始隐藏状态<code>init_h</code>的梯度，shape为<code>[1, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>dc_prev</td>
    <td>输出</td>
    <td>初始细胞状态<code>init_c</code>的梯度，shape为<code>[1, B, H]</code>。</td>
    <td>FLOAT、FLOAT16、BFLOAT16（仅950）</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>direction</td>
    <td>可选属性</td>
    <td>指定对应正向层沿序列的遍历方向，支持<code>UNIDIRECTIONAL</code>（默认）和<code>REDIRECTIONAL</code>。后者表示反向遍历的单方向层，不表示本算子一次计算双向LSTM，也不表示选择是否求梯度。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>gate_order</td>
    <td>可选属性</td>
    <td>融合权重和偏置的门排列，支持<code>ijfo</code>（默认）或<code>ifjo</code>；公共<code>aclnnLstmBackward</code>适配传<code>ifjo</code>。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  </tbody>
</table>

## 约束说明

- 本算子处理单层、单方向、time-first的内部张量。多层、batch-first转换、各层/方向梯度拆分由公共ACLNN适配负责，不能把公共API的shape直接作为内部shape。
- `x/w/init_h/init_c`、三个上游梯度和七类保存状态必须来自同一个正向配置。950窄类型路径会重算状态，但保存状态输入在接口上仍为必需项，不能因重算而省略或改成FP32。
- 内部要求`T > 0、B > 0、H > 0`。950的regbase路径支持`I = 0`递推；共用matmul路径要求`I > 0`。公共API的`H = 0`行为由适配层处理，不表示这个kernel接受零隐藏维度。
- 950的FLOAT16/BFLOAT16不支持`seq_length`掩码；不能把正向的INT64长度标量原样传给反向。BF16及双bias的`[8H]`形式不扩展到910B/910_93。
- 是否可以生成tiling还取决于shape、片上空间及workspace大小；不支持的组合返回错误，不以不同dtype读取张量。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_single_layer_lstm_grad.cpp](examples/test_aclnn_single_layer_lstm_grad.cpp) | 通过[aclnnLstmBackward](docs/aclnnLstmBackward.md)接口方式调用SingleLayerLstmGrad算子。 |
