# aclnnApplyAddSign

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | x |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | x |
| <term>Atlas 推理系列产品</term> | x |
| <term>Atlas 训练系列产品</term> | x |

## 功能说明

- 接口功能：完成ApplyAddSign优化器更新计算，根据梯度符号和动量符号的组合来自适应调整学习率，更新权重变量var和动量矩阵m。该算法来源于论文"Neural Optimizer Search with Reinforcement Learning"（Bello et al., 2017）。
- 计算公式：

  $$
  m_{t+1} = \beta \cdot m_t + (1 - \beta) \cdot g
  $$

  $$
  \text{update} = (\alpha + \text{sign\_decay} \cdot \text{sign}(g) \cdot \text{sign}(m_{t+1})) \cdot g
  $$

  $$
  \text{var} = \text{var} - lr \cdot \text{update}
  $$

  其中，$m$ 为动量矩阵，$g$ 为梯度，$lr$ 为学习率，$\alpha$ 为基础缩放因子，$\beta$ 为指数衰减率，$\text{sign\_decay}$ 为符号衰减率。var和m为inplace更新。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnApplyAddSignGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnApplyAddSign"接口执行计算。

```cpp
aclnnStatus aclnnApplyAddSignGetWorkspaceSize(
  const aclTensor  *var,
  const aclTensor  *m,
  const aclScalar  *lr,
  const aclScalar  *signDecay,
  const aclScalar  *alpha,
  const aclScalar  *beta,
  const aclTensor  *grad,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnApplyAddSign(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnApplyAddSignGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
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
    </tr></thead>
  <tbody>
    <tr>
      <td>var（aclTensor*）</td>
      <td>输入/输出</td>
      <td>要更新的权重变量，对应公式中var。inplace操作，计算结果直接写回。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape维度范围1-8。</li><li>var的数据类型为计算主导类型，m和grad的数据类型需满足隐式类型转换规则。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>m（aclTensor*）</td>
      <td>输入/输出</td>
      <td>动量矩阵，对应公式中m。inplace操作，计算结果直接写回。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须与var相同。</li><li>数据类型需与var满足隐式类型转换规则。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>lr（aclScalar*）</td>
      <td>输入</td>
      <td>学习率标量，对应公式中lr。</td>
      <td><ul><li>数据类型需为FLOAT或FLOAT16。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>signDecay（aclScalar*）</td>
      <td>输入</td>
      <td>符号衰减率标量，对应公式中sign_decay。</td>
      <td><ul><li>数据类型需为FLOAT或FLOAT16。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha（aclScalar*）</td>
      <td>输入</td>
      <td>基础缩放因子标量，对应公式中alpha。</td>
      <td><ul><li>数据类型需为FLOAT或FLOAT16。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta（aclScalar*）</td>
      <td>输入</td>
      <td>指数衰减率标量，对应公式中beta。</td>
      <td><ul><li>数据类型需为FLOAT或FLOAT16。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>grad（aclTensor*）</td>
      <td>输入</td>
      <td>梯度，对应公式中g。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须与var相同。</li><li>数据类型需与var满足隐式类型转换规则。</li></ul></td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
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
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>var、m、lr、signDecay、alpha、beta、grad存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>var、m或grad的数据类型不在支持的范围之内（非FLOAT或FLOAT16）。</td>
    </tr>
    <tr>
      <td>lr、signDecay、alpha或beta的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>var、m或grad的shape不一致。</td>
    </tr>
    <tr>
      <td>var、m或grad的数据类型不满足隐式类型转换规则。</td>
    </tr>
  </tbody></table>

## aclnnApplyAddSign

- **参数说明**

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnApplyAddSignGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- aclnnApplyAddSign默认确定性实现。
- var和m为inplace操作，计算结果直接写回输入Tensor。
- var、m、grad的shape必须完全一致，不支持广播。
- 不支持DOUBLE（float64）数据类型。<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>仅支持FLOAT和FLOAT16。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

完整示例代码参见：[examples/test_aclnn_apply_add_sign.cpp](../examples/test_aclnn_apply_add_sign.cpp)

```Cpp
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_apply_add_sign.h"

// 1. 初始化ACL环境
aclInit(nullptr);
aclrtSetDevice(0);
aclrtStream stream;
aclrtCreateStream(&stream);

// 2. 准备输入数据
int64_t shape[] = {2, 4};
int64_t strides[] = {4, 1};
// ... 分配 Device 内存并拷贝 var, m, grad 数据 ...

// 创建 Tensor
aclTensor *tensorVar = aclCreateTensor(shape, 2, ACL_FLOAT, strides, 0,
                                       ACL_FORMAT_ND, shape, 2, devVar);
aclTensor *tensorM = aclCreateTensor(shape, 2, ACL_FLOAT, strides, 0,
                                     ACL_FORMAT_ND, shape, 2, devM);
aclTensor *tensorGrad = aclCreateTensor(shape, 2, ACL_FLOAT, strides, 0,
                                        ACL_FORMAT_ND, shape, 2, devGrad);

// 创建标量参数
float lr = 0.01f, signDecay = 0.9f, alpha = 1.0f, beta = 0.9f;
aclScalar *scalarLr = aclCreateScalar(&lr, ACL_FLOAT);
aclScalar *scalarSignDecay = aclCreateScalar(&signDecay, ACL_FLOAT);
aclScalar *scalarAlpha = aclCreateScalar(&alpha, ACL_FLOAT);
aclScalar *scalarBeta = aclCreateScalar(&beta, ACL_FLOAT);

// 3. 调用两段式接口
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnApplyAddSignGetWorkspaceSize(tensorVar, tensorM, scalarLr, scalarSignDecay,
                                  scalarAlpha, scalarBeta, tensorGrad,
                                  &workspaceSize, &executor);

void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

aclnnApplyAddSign(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 4. 读取结果 (var 和 m 已 inplace 更新在 devVar 和 devM 中)
// ... aclrtMemcpy Device -> Host ...

// 5. 释放资源
aclDestroyTensor(tensorVar);
aclDestroyTensor(tensorM);
aclDestroyTensor(tensorGrad);
aclDestroyScalar(scalarLr);
aclDestroyScalar(scalarSignDecay);
aclDestroyScalar(scalarAlpha);
aclDestroyScalar(scalarBeta);
if (workspace) aclrtFree(workspace);
// ... 释放 Device 内存、Stream、ACL 环境 ...
```
