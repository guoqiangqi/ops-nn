# aclnnApplyCamePart3

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/optim/apply_came_part3)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- **接口功能：** 实现CAME（Commutative Adam with Momentum Estimator）优化器第三阶段计算。接口对更新量进行全局裁剪，更新一阶矩估计，并输出逐行、逐列和全局的二阶统计量。

- **计算公式：**

  设输入`u`和`mIn`的shape为$[N,M]$。未传入`globalShapeOptional`时，$N_g=N$、$M_g=M$；否则$[N_g,M_g]$由`globalShapeOptional`指定。

  $$
  scale=\frac{sumSquareU}{N_g\times M_g\times clipThreshold}
  $$

  $$
  divisor=\begin{cases}
  scale,&scale>1\\
  1,&\text{其他情况}
  \end{cases},\qquad \hat{u}=\frac{u}{divisor}
  $$

  $$
  m_{new}=beta1\times mIn+(1-beta1)\times\hat{u}
  $$

  $$
  stat=(\hat{u}-m_{new})^2+eps
  $$

  当`useFirstMoment`为`true`时，`mOutOut`输出$m_{new}$；否则输出`mIn`。其余输出为：

  $$
  sumUROut=\operatorname{reduce\_sum}(stat,axis=1)
  $$

  $$
  sumUCOut=\operatorname{reduce\_sum}(stat,axis=0)
  $$

  $$
  sumURcOut=\operatorname{reduce\_sum}(stat)
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnApplyCamePart3GetWorkspaceSize”接口获取计算所需workspace大小以及包含算子计算流程的执行器，再调用“aclnnApplyCamePart3”接口执行计算。

```Cpp
aclnnStatus aclnnApplyCamePart3GetWorkspaceSize(
    const aclTensor *u,
    const aclTensor *mIn,
    const aclTensor *eps,
    const aclTensor *beta1,
    const aclTensor *clipThreshold,
    const aclTensor *sumSquareU,
    const aclTensor *globalShapeOptional,
    bool useFirstMoment,
    const aclTensor *mOutOut,
    const aclTensor *sumUROut,
    const aclTensor *sumUCOut,
    const aclTensor *sumURcOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```Cpp
aclnnStatus aclnnApplyCamePart3(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnApplyCamePart3GetWorkspaceSize

- **参数说明：**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 210px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 390px">
  <col style="width: 200px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>u（aclTensor*）</td>
      <td>输入</td>
      <td>待裁剪的更新量，对应公式中的u。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[N,M]，N和M均大于0。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mIn（aclTensor*）</td>
      <td>输入</td>
      <td>一阶矩估计，对应公式中的mIn。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须与u相同。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>eps（aclTensor*）</td>
      <td>输入</td>
      <td>二阶统计量的平滑系数，对应公式中的eps。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta1（aclTensor*）</td>
      <td>输入</td>
      <td>一阶矩估计的衰减系数，对应公式中的beta1。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clipThreshold（aclTensor*）</td>
      <td>输入</td>
      <td>全局裁剪阈值，对应公式中的clipThreshold。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sumSquareU（aclTensor*）</td>
      <td>输入</td>
      <td>更新量平方和，对应公式中的sumSquareU。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalShapeOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>计算全局裁剪系数时使用的原始矩阵shape，内容为[N<sub>g</sub>,M<sub>g</sub>]。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[2]，内容中的N<sub>g</sub>和M<sub>g</sub>均大于0。</li><li>传入空指针时使用u的shape。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>useFirstMoment（bool）</td>
      <td>输入</td>
      <td>是否将更新后的一阶矩估计输出到mOutOut。</td>
      <td>可选属性，默认值为false。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mOutOut（aclTensor*）</td>
      <td>输出</td>
      <td>一阶矩估计输出。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape和数据类型必须与mIn相同。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sumUROut（aclTensor*）</td>
      <td>输出</td>
      <td>stat的逐行求和结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[N]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sumUCOut（aclTensor*）</td>
      <td>输出</td>
      <td>stat的逐列求和结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[M]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sumURcOut（aclTensor*）</td>
      <td>输出</td>
      <td>stat的全局求和结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr><th>返回值</th><th>错误码</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>必选输入、输出、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>输入或输出的数据类型不在支持范围内。</td>
    </tr>
    <tr><td>u与mIn的shape不一致，或者输入和输出shape不满足接口要求。</td></tr>
    <tr><td>u或mIn不是非空二维Tensor。</td></tr>
    <tr><td>标量Tensor或globalShapeOptional的shape不满足接口要求。</td></tr>
  </tbody></table>

## aclnnApplyCamePart3

- **参数说明：**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnApplyCamePart3GetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `u`和`mIn`必须为shape相同的非空二维Tensor。
- `globalShapeOptional`未传入时，全局矩阵shape使用`u`的shape。
- `useFirstMoment`为`false`时，算子仍使用$m_{new}$计算二阶统计量，但`mOutOut`输出`mIn`。
- <term>Ascend 950PR/Ascend 950DT</term>：aclnnApplyCamePart3默认确定性实现。
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：aclnnApplyCamePart3默认非确定性实现，支持通过aclrtCtxSetSysParamOpt开启确定性。

## 调用示例

<term>Ascend 950PR/Ascend 950DT</term>完整示例请参见[test_aclnn_apply_came_part3.cpp](../examples/arch35/test_aclnn_apply_came_part3.cpp)，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。两段式接口的核心调用如下：

```Cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
auto ret = aclnnApplyCamePart3GetWorkspaceSize(
    u, mIn, eps, beta1, clipThreshold, sumSquareU, globalShapeOptional,
    useFirstMoment, mOut, sumUR, sumUC, sumURc, &workspaceSize, &executor);
if (ret != ACL_SUCCESS) {
    return ret;
}

void *workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
}
ret = aclnnApplyCamePart3(workspace, workspaceSize, executor, stream);
if (ret == ACL_SUCCESS) {
    ret = aclrtSynchronizeStream(stream);
}
if (workspace != nullptr) {
    aclrtFree(workspace);
}
return ret;
```
