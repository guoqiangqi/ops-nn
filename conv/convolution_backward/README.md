# ConvolutionBackward

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾910_95 AI处理器</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |
| <term>Atlas 200/300/500 推理产品</term>                      |    ×     |


## 功能说明

- 算子功能：卷积的反向传播。根据输出掩码设置计算输入、权重和偏差的梯度。此函数支持1D、2D和3D卷积。  

- 计算公式

  输入input($N,C_{in},D_{in},H_{in},W_{in}$)、输出out($N,C_{out},D_{out},H_{out},W_{out}$)和卷积步长($stride$)、卷积核大小($kernelSize，kD,kH,kW$)、膨胀参数($dilation$)的关系是：

  $$
    D_{out}=\lfloor \frac{D_{in}+2*padding[0]-dilation[0] * (kernelSize[0] - 1) - 1}{stride[0]}+1 \rfloor
  $$

  $$
    H_{out}=\lfloor \frac{H_{in}+2*padding[1]-dilation[1] * (kernelSize[1] - 1) - 1}{stride[1]}+1 \rfloor
  $$

  $$
    W_{out}=\lfloor \frac{W_{in}+2*padding[2]-dilation[2] * (kernelSize[2] -1) -1}{stride[2]}+1 \rfloor
  $$
  
  卷积反向传播需要计算对卷积正向的输入张量 $x$、卷积核权重张量 $w$ 和偏置 $b$ 的梯度。  
  - 对于 $x$ 的梯度 $\frac{\partial L}{\partial x}$：
  
    $$
    \frac{\partial L}{\partial x_{n, c_{in}, i, j}} = \sum_{c_{out}=1}^{C_{out}} \sum_{p=1}^{k_H} \sum_{q=1}^{k_W} \frac{\partial L}{\partial y_{n, c_{out}, i-p, j-q}}\cdot w_{c_{out}, c_{in}, p, q}
    $$
  
    其中，$L$ 为损失函数，$\frac{\partial L}{\partial y}$ 为输出张量 $y$ 对 $L$ 的梯度。  
  
  - 对于 $w$ 的梯度 $\frac{\partial L}{\partial w}$：
  
    $$
    \frac{\partial L}{\partial w_{c_{out}, c_{in}, p, q}} = \sum_{n=1}^{N} \sum_{i=1}^{H_{out}} \sum_{j=1}^{W_{out}} x_{n, c_{in}, i \cdot s_H + p, j \cdot s_W + q} \cdot \frac{\partial L}{\partial y_{n, c_{out}, i, j}}
    $$
  
  - 对于 $b$ 的梯度 $\frac{\partial L}{\partial b}$：
  
    $$
    \frac{\partial L}{\partial b_{c_{out}}} = \sum_{n=1}^{N}       \sum_{i=1}^{H_{out}} \sum_{j=1}^{W_{out}} \frac{\partial L}{\partial y_{n, c_{out}, i, j}}
    $$

## 参数说明

| <div style="width:120px">参数名</div>  | <div style="width:120px">输入/输出/属性</div>  | <div style="width:350px">描述</div> | <div style="width:350px">数据类型</div>  | <div style="width:220px">数据格式</div> |
| ------------------| ------------------ | ------------------------------------------------------------------------------------------- | ----------------- | --------------------- |
| gradOutput | 输入 | <ul><li>输出张量$y$对$L$的梯度，相当于公式中的$\frac{\partial L}{\partial y}$。</li></ul> | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8、FLOAT8_E4M3FN| NCL、NCHW、NCDHW |
| input | 输入 | <ul><li>公式中卷积正向的输入张量$x$。</li></ul> | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8、FLOAT8_E4M3FN | NCL、NCHW、NCDHW |
| weight | 输入 | <ul><li>公式中卷积核权重张量$w$。</li></ul> | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8 | NCL、NCHW、NCDHW |
| biasSizes | 输入 | <ul><li>卷积正向过程中偏差(bias)的shape，数组长度是1。</li><li>其在普通卷积中等于[weight.shape[0]],在转置卷积中等于[weight.shape[1] * groups]。</li><li>空Tensor场景下，当outputMask指定偏差的梯度需要计算时，biasSizes不能为nullptr。</li></ul> | INT64 | - |
| stride | 输入 | <ul><li>反向传播过程中卷积核在输入上移动的步长，相当于公式中的stride[0/1/2]。</li><li>数组长度为weight维度减2，数值必须大于0。</li></ul> | INT64 | - |
| padding | 输入 | <ul><li>反向传播过程中对于输入填充，相当于公式中的padding[0/1/2]。</li><li>数组长度可以为weight维度减2，在2d场景下数组长度可以为4。数值必须大于等于0。</li></ul> | INT64 | - |
| dilation | 输入 | <ul><li>反向传播过程中的膨胀参数，相当于公式中的dilation[0/1/2]。</li><li>数组长度可以为weight维度减2。数值必须大于0。</li></ul> | INT64 | - |
| transposed | 输入 | <ul><li>转置卷积使能标志位, 当其值为True时使能转置卷积。</li></ul> | - | - |
| outputPadding | 输入 | <ul><li>反向传播过程中对于输出填充，数组长度可以为weight维度减2，各维度的数值范围满足[0, stride对应维度数值)。transposed为False场景下，要求每个元素值为0。</li></ul> | INT64、HIFLOAT8 | - |
| groups | 输入 | <ul><li>反向传播过程中输入通道的分组数。</li><li>需满足groups*weight的C维度=input的C维度，groups取值范围为[1,65535]。</li></ul> | INT32 | - |
| gradInput | 输出 | <ul><li>输入张量$x$对$L$的梯度，相当于公式中的$\frac{\partial L}{\partial x}$。</li></ul> | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8、FLOAT8_E4M3FN | NCL、NCHW、NCDHW |
| gradWeight | 输出 | <ul><li>卷积核权重张量$w$对$L$的梯度，相当于公式中的$\frac{\partial L}{\partial w}$。</li></ul> | FLOAT、FLOAT16、BFLOAT16、HIFLOAT8 | NCL、NCHW、NCDHW |
| gradBias | 输出 | <ul><li>偏置$b$对$L$的梯度，相当于公式中的$\frac{\partial L}{\partial b}$。</li></ul> | FLOAT、FLOAT16、BFLOAT16 | ND |

* <term>昇腾910_95 AI处理器</term>：
    - 支持FLOAT8_E4M3FN的条件（仅计算输入梯度时）：transposed=false。
    - 对于gradWeight参数：不支持HIFLOAT8、FLOAT8_E4M3FN，当weight为HIFLOAT8时，仅支持FLOAT数据类型。其他场景下，数据类型与weight保持一致。
    - 对于gradBias参数：不支持HIFLOAT8、FLOAT8_E4M3FN。
    - 对于outputPadding参数：当transpose=True求权重的梯度时数据类型为HIFLOAT8，要求每个元素值为0。
* <term>Atlas 推理系列产品</term>、<term>Atlas 训练系列产品</term>： 
    - 不支持BFLOAT16、HIFLOAT8、FLOAT8_E4M3FN。
    - 对于gradOutput与weight参数，不支持空Tensor。
* <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：
    - 不支持HIFLOAT8、FLOAT8_E4M3FN。

## 约束说明

* <term>昇腾910_95 AI处理器</term>：
    - 空Tensor约束：
        - input的维度必须是2维以上。stride、padding、dilation、outputPadding的维度必须等于input维度-2。
        - transposed=false时，D、H、W维度约束满足 $(input_{dim} + pad_{dim} \times 2) \ge ((weight_{dim}  - 1) \times dilation_{dim} + 1)$
        - transposed=true时：
            - weight的N轴必须大于0。
            - weight的N轴必须和input的C轴相等。
    - input约束：
        - transposed=true：支持N维度为0的空Tensor。当N维度为0且满足空Tensor约束时，还支持DHW维度为0。
        - transposed=false：支持N、C维度为0的空Tensor（C维度为0时要求weight的C维度也为0）。当N或C维度为0且满足空Tensor约束时，还支持DHW维度为0。
    - weight约束：
        - transposed=true：H、W的大小应该在[1,255]的范围内，其他维度的大小应该大于等于1。当input为空Tensor且满足空Tensor约束时，此时支持C、D、H、W轴为0。
        - transposed=false：支持C维度等于0（C为0时要求input C维度也为0），H、W的大小应该在[1,511]的范围内，其他维度的大小应该大于等于1。当input为空Tensor且满足空Tensor约束时，此时支持D、H、W轴为0。
    - stride约束：
        - 3d transposed=false场景，strideD应该大于等于1，strideH、strideW应该在[1,63]的范围内。1d和2d transposed=false场景，各个值都应该大于等于1。1d、2d和3d transposed=true场景，strideD应该在[1,1000000]的范围内，strideH、strideW应该在[1,63]的范围内。
    - padding约束：
        - 3d transposed=false场景，paddingD应该大于等于0，paddingH、paddingW应该在[0,255]的范围内。1d和2d transposed=false场景，各个值都应该在[0,255]的范围内。1d、2d和3d transposed=true场景，paddingD应该在[0,1000000]的范围内，paddingH、paddingW应该在[0,255]的范围内。
    - dilation约束：
        - 1d、2d和3d transposed=false场景，各个值都应该在[1,255]的范围内。1d、2d和3d transposed=true场景，dilationD应该在[1,1000000]的范围内，dilationH、dilationW应该在[1,255]的范围内。

* <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件、Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>:
    - 空Tensor约束：
        - input的维度必须是2维以上。stride、padding、dilation、outputPadding的维度必须等于input维度-2。
        - transposed=false时，D、H、W维度约束满足 $(input_{dim} + pad_{dim} \times 2) \ge ((weight_{dim}  - 1) \times dilation_{dim} + 1)$
        - transposed=true时：
            - weight的N轴必须大于0。
            - weight的N轴必须和input的C轴相等。
    - gradOutput约束:
        - 1d、2d和3d transposed=false场景，各个维度的大小应该大于等于1, 当input为空Tensor时，支持N、C、D、H、W维度为0。
    - input约束:
        - 1d、2d和3d transposed=false场景，各个维度的大小应该大于等于1。
            - transposed=true：支持N维度为0的空Tensor。当N维度为0且满足空Tensor约束时，还支持DHW维度为0。
            - transposed=false：支持N、C维度为0的空Tensor（C维度为0时要求weight的C维度也为0）。当N或C维度为0且满足空Tensor约束时，还支持DHW维度为0。
    - weight约束:
        - 2d和3d transposed=false场景，H、W的大小应该在[1,255]的范围内，其他维度的大小应该大于等于1。1d transposed=false场景，L的大小应该在[1,255]的范围内，其他维度的大小应该大于等于1。
            - transposed=true: 当input为空Tensor且满足空Tensor约束时，此时支持C、D、H、W轴为0。
            - transposed=false：支持C维度等于0（C为0时要求input C维度也为0），当input为空Tensor且满足空Tensor约束时，此时支持D、H、W轴为0。
   - stride约束：
        - 3d transposed=false场景，strideD应该大于等于1，strideH、strideW应该在[1,63]的范围内。1d和2d transposed=false场景，各个值都应该大于等于1。
   - padding约束：
        - 3d transposed=false场景，paddingD应该大于等于0，paddingH、paddingW应该在[0,255]的范围内。1d和2d transposed=false场景，各个值都应该在[0,255]的范围内。
   - dilation约束：
        - 1d、2d和3d transposed=false场景，各个值都应该在[1,255]的范围内。

* <term>Atlas 推理系列产品</term>、<term>Atlas 训练系列产品</term>： 
    - gradOutput约束
        - 当input为空tensor时，支持N、C、D、H、W维度为0。
    - 当前仅支持1D和2D卷积的反向传播，暂不支持3D卷积的反向传播。

## 调用说明

| 调用方式  | 样例代码  | 说明                 |
| -----------  | ------------------- | ---------- |
| aclnn接口   | [test_convolution_backward](test_convolution_backward.cpp)  | 通过[aclnnConvolutionBackward](docs/aclnnConvolutionBackward.md)接口方式调用ConvolutionBackward算子 |
