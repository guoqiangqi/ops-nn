# aclnnGRUBackward

## 产品支持情况

| 产品                                                                            | 是否支持 |
| :------------------------------------------------------------------------------ | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                                          |    ×    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>                        |    √    |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √    |
| <term>Atlas 200I/500 A2 推理产品</term>                                         |    ×    |
| <term>Atlas 推理系列产品 </term>                                                |    ×    |
| <term>Atlas 训练系列产品</term>                                                 |    ×    |

## 功能说明

* 算子功能：GRU的反向传播，计算正向输入input、权重params、初始状态hx的梯度。
* 正向计算公式：
  * 重置门 $r_t= \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr})$
  * 更新门 $z_t = \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz})$
  * 候选隐藏状态 $n_t = \tanh(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn}))$
  * 隐藏状态 $h_t = (1-z) \odot n_t + z_t \odot h_{t-1}$
* 反向计算公式：
  * $\text{上游总梯度：} \quad dh_t = dy_t + dh_{next} \quad $($dy_t$为上层梯度，$dh_{next}$为t+1时刻传回的梯度)
  * $\text{更新门梯度：} \quad dz_t = dh_t * (h_{t-1} - \tilde{h}_t) * z_t * (1 - z_t)$
  * $\text{候选态梯度：} \quad dh_{\tilde{h}t} = dh_t * (1 - z_t) * (1 - \tilde{h}_t^2)$
  * $\text{重置门梯度：} \quad dr_t = dh_{\tilde{h}t} * lin_{hh}[2*hidden\_size:3*hidden\_size] * r_t * (1 - r_t)$
  * $\text{线性变换梯度拆分：}$
    $\quad dlin_{ih} = [dz_t; dr_t; dh_{\tilde{h}t}], \quad dlin_{hh} = [dz_t; dr_t; dh_{\tilde{h}t} * r_t]$
  * $\text{输入梯度（传给下层）：} \quad dx_t = W_{ih}^T @ dlin_{ih}$
  * $\text{前一时刻隐藏态梯度（传给t-1）：} \quad dh_{prev} = W_{hh}^T @ dlin_{hh} + dh_t * z_t$
  * $\text{权重/偏置梯度累加：}$
    $\quad dW_{ih} += dlin_{ih} @ x_t^T, \quad dW_{hh} += dlin_{hh} @ h_{t-1}^T$
    $\quad db_{ih} += dlin_{ih}.sum(dim=1), \quad db_{hh} += dlin_{hh}.sum(dim=1)$

## 函数原型

 每个算子分为两段式接口，必须先调用“aclnnGRUBackwardGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnGRUBackward”接口执行计算。

```Cpp
 aclnnStatus aclnnGRUBackwardGetWorkspaceSize(
   const aclTensor     *input,
   const aclTensorList *params,
   const aclTensorList *hx,
   const aclTensor     *dy,
   const aclTensor     *dh,
   const aclTensorList *r,
   const aclTensorList *z,
   const aclTensorList *n,
   const aclTensorList *h_n,
   const aclTensorList *h,
   const aclTensor     *batchSizesOptional,
   bool                hasBias,
   int64_t             numLayers,
   bool                bidirectional,
   bool                batchFirst,
   aclTensor           *dxOut,
   aclTensor           *dhPrevOut,
   aclTensorList       *dparamsOut,
   uint64_t            *workspaceSize,
   aclOpExecutor       **executor)
```

```Cpp
 aclnnStatus aclnnGRUBackward(
   void            *workspace,
   uint64_t        workspaceSize,
   aclOpExecutor   *executor,
   aclrtStream     stream)
```

## aclnnGRUBackwardGetWorkspaceSize

* **参数说明：**

<table style="undefined;table-layout: fixed; width: 1478px"><colgroup>
   <col style="width: 149px">
   <col style="width: 121px">
   <col style="width: 264px">
   <col style="width: 253px">
   <col style="width: 262px">
   <col style="width: 148px">
   <col style="width: 135px">
   <col style="width: 146px">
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
       <td>input （x）</td>
       <td>输入</td>
       <td>GRU的输入序列，对应公式中的x。</td>
       <td><ul><li>batch_size表示序列组数；time_step表示时间维度；input_size表示输入的特征数量。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td><ul>
       <li>若传入有效batchSizesOptional，为[time_step * batch_size, input_size];</li>
       <li>若传入空指针batchSizesOptional，为[time_step, batch_size, input_size] 或 [batch_size, time_step, input_size]</li></ul></td>
       <td>√</td>
     </tr>
     <tr>
       <td>params(w_ih, w_hh)</td>
       <td>输入</td>
       <td>GRU每层的权重和偏置张量列表，对应公式中的w与b。</td>
       <td><ul><li>bidirection为True时 `D = 2`，否则 `D = 1`，hasBiases为True时 `B = 2`，否则 `B = 1`。列表长度为 D * B * num_layers。</li><li>当bidirection和hasBias均为True时排布为：[weight_ih_0, weight_hh_0, bias_ih_0, bias_hh_0, weight_ih_reverse_0, weight_hh_reverse_0, bias_ih_reverse_0, bias_hh_reverse_0]。</li>
       <li>hasBias为False时无bias项；bidirection为False时无reverse项。</li><li>多层时逐层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>weight_ih: [3*hidden_size, cur_input_size]<br>weight_hh: [3*hidden_size, hidden_size]<br>bias_ih: [3*hidden_size]<br>bias_hh: [3*hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>hx(h_prev)</td>
       <td>输入</td>
       <td>GRU每层的初始hidden状态。对应0时刻的h(t-1)。</td>
       <td><ul><li>多层双向时每个tensor数据沿第0维按先双向后逐层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>每个tensor shape为[numLayers * D, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>dy(dy)</td>
       <td>输入</td>
       <td>GRU正向最后一层输出hidden的梯度。对应公式中的∂L/∂h^(l)。</td>
       <td><ul><li>双向时数据沿最后一维按前后向排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>[time_step, batch_size, hidden_size * D] 或 [batch_size, time_step, hidden_size * D]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>dh(dh)</td>
       <td>输入</td>
       <td>GRU正向每层输出hidden在T时刻从下一个时间步传来的梯度。对应δh_next。</td>
       <td><ul><li>多层双向时数据沿第0维按先双向后逐层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>[numLayers * D, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>r</td>
       <td>输入</td>
       <td>GRU正向中每层每个时刻重置门的激活值。对应公式中的r。</td>
       <td><ul><li>列表长度为 D * num_layers。</li><li>多层双向时tensor间按先双向后多层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>列表中每个shape支持三维[time_step, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>z</td>
       <td>输入</td>
       <td>GRU正向中每层每个时刻更新门的激活值。对应公式中的z。</td>
       <td><ul><li>列表长度为 D * num_layers。</li><li>多层双向时tensor间按先双向后多层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>列表中每个shape支持三维[time_step, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>n</td>
       <td>输入</td>
       <td>GRU正向中每层每个时刻候选隐藏状态的激活值。对应公式中的n。</td>
       <td><ul><li>列表长度为 D * num_layers。</li><li>多层双向时tensor间按先双向后多层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>列表中每个shape支持三维[time_step, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>h_n</td>
       <td>输入</td>
       <td>GRU正向中每层每个时刻候选隐藏状态的中间值。对应公式中的$W_{hn}h_{t-1} + b_{hn}$。</td>
       <td><ul><li>列表长度为 D * num_layers。</li><li>多层双向时tensor间按先双向后多层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>列表中每个shape支持三维[time_step, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>h</td>
       <td>输入</td>
       <td>GRU正向中每层每个时刻的隐藏状态。对应公式中的h。</td>
       <td><ul><li>列表长度为 D * num_layers。</li><li>多层双向时tensor间按先双向后多层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>列表中每个shape支持三维[time_step, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>batchSizesOptional</td>
       <td>输入</td>
       <td>变长GRU输入序列各个时刻的有效序列batch数。</td>
       <td><ul><li>变长序列时支持。</li></ul></td>
       <td>INT64</td>
       <td>ND</td>
       <td>[time_step]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>hasBias</td>
       <td>输入</td>
       <td>表示是否有偏置b。</td>
       <td>-</td>
       <td>BOOL</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
     </tr>
     <tr>
       <td>numLayers</td>
       <td>输入</td>
       <td>表示GRU层数。</td>
       <td><ul><li>值大于0。</li></ul></td>
       <td>INT64</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
     </tr>
     <tr>
       <td>bidirection</td>
       <td>输入</td>
       <td>表示是否是双向。</td>
       <td>-</td>
       <td>BOOL</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
     </tr>
     <tr>
       <td>batchFirst</td>
       <td>输入</td>
       <td>表示输入数据input、y、dy、dxOut格式是否是batch在第一维。</td>
       <td>-</td>
       <td>BOOL</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
     </tr>
     <tr>
       <td>dxOut(grad_x_t)</td>
       <td>输出</td>
       <td>输入input上的梯度，对应公式中的δx。</td>
       <td><ul><li>shape与input一致。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>[time_step, batch_size, input_size] 或 [batch_size, time_step, input_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>dhPrevOut(grad_h_prev)</td>
       <td>输出</td>
       <td>GRU每层初始hidden的梯度，对应t=0时的δh_prev。</td>
       <td><ul><li>多层双向时数据沿第0维按先双向后逐层排布。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>[D * num_layers, batch_size, hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>dparamsOut(total_grad_w_ih, total_grad_w_hh)</td>
       <td>输出</td>
       <td>权重和偏置的梯度张量列表。对应公式中的δw和δb。</td>
       <td><ul><li>列表长度为 D * B * num_layers。</li><li>排布与输入params一致。</li><li>数据类型与input一致。</li></ul></td>
       <td>FLOAT32、FLOAT16</td>
       <td>ND</td>
       <td>dweight_ih: [3*hidden_size, cur_input_size]<br>dweight_hh: [3*hidden_size, hidden_size]<br>dbias: [3*hidden_size]</td>
       <td>√</td>
     </tr>
     <tr>
       <td>workspaceSize</td>
       <td>输出</td>
       <td>返回需要在Device侧申请的workspace大小。</td>
       <td>Host侧出参。</td>
       <td>UINT64</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
     </tr>
     <tr>
       <td>executor</td>
       <td>输出</td>
       <td>返回op执行器，包含了算子计算流程。</td>
       <td>Host侧出参。</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
     </tr>
   </tbody></table>

* **返回值：**

 aclnnStatus: 返回状态码，具体参见[aclnn返回码]。

 第一段接口完成入参校验，出现以下场景时报错：

<table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
   <col style="width: 267px">
   <col style="width: 124px">
   <col style="width: 775px">
   </colgroup>
   <thead>
     <tr>
       <th>返回码</th>
       <th>错误码</th>
       <th>描述</th>
     </tr></thead>
   <tbody>
     <tr>
       <td>ACLNN_ERR_PARAM_NULLPTR</td>
       <td>161001</td>
       <td>如果传入参数为aclTensor或aclTensorList且非batchSizesOptional，是空指针。</td>
     </tr>
     <tr>
       <td rowspan="12">ACLNN_ERR_PARAM_INVALID</td>
       <td rowspan="12">161002</td>
       <td>如果传入参数为aclTensor或aclTensorList，数据类型不在支持的范围之内。</td>
     </tr>
     <tr>
       <td>如果传入参数类型为aclTensor或aclTensorList，数据类型不同。</td>
     </tr>
     <tr>
       <td>如果传入参数类型为aclTensor或aclTensorList，shape不满足对应的shape要求。</td>
     </tr>
     <tr>
       <td>numLayers不满足>0。</td>
     </tr>
   </tbody>
   </table>

## aclnnGRUBackward

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
  <col style="width: 173px">
  <col style="width: 133px">
  <col style="width: 860px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGRUBackwardGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>
- **返回值：**

  aclnnStatus: 返回状态码，具体参见[aclnn返回码]。

## 约束说明

- 确定性计算：

  - aclnnGRUBackward默认确定性实现。
  - 支持FP16/FP32，所有输入的数据类型需保持一致

## 调用示例

 示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "acl/acl.h"
#include "aclnnop/aclnn_gru_backward.h"

#define CHECK_ACL(msg, expr)                                              \
    do {                                                                   \
        aclError _ret = (expr);                                            \
        if (_ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ERROR] " << msg << " ret=" << _ret              \
                      << " " << __FILE__ << ":" << __LINE__ << std::endl;  \
            return -1;                                                     \
        }                                                                  \
    } while (0)

#define CHECK_RET(msg, expr)                                              \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::cerr << "[ERROR] " << msg                                 \
                      << " " << __FILE__ << ":" << __LINE__ << std::endl;  \
            return -1;                                                     \
        }                                                                  \
    } while (0)

static constexpr int64_t GATES = 3;
static constexpr float EPS = 1e-4f;

static int64_t ShapeSize(const std::vector<int64_t> &s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

static int CreateTensor(const std::vector<float> &data,
                        const std::vector<int64_t> &shape,
                        aclDataType dtype, void **addr, aclTensor **tensor) {
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    auto ret = aclrtMalloc(addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return -1;
    ret = aclrtMemcpy(*addr, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { aclrtFree(*addr); return -1; }

    std::vector<int64_t> strides(shape.size());
    strides[shape.size() - 1] = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];

    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                               strides.data(), 0, ACL_FORMAT_ND,
                               shape.data(), shape.size(), *addr);
    return (*tensor != nullptr) ? 0 : -1;
}

static int CreateZeros(const std::vector<int64_t> &shape,
                       aclDataType dtype, void **addr, aclTensor **tensor) {
    return CreateTensor(std::vector<float>(ShapeSize(shape), 0.0f), shape, dtype, addr, tensor);
}

static void PrintResult(const char *name, void *addr, const std::vector<int64_t> &shape) {
    int64_t n = ShapeSize(shape);
    size_t bytes = static_cast<size_t>(n) * sizeof(float);
    std::vector<float> host(n);
    aclrtMemcpy(host.data(), bytes, addr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << name << " shape=(";
    for (size_t i = 0; i < shape.size(); i++)
        std::cout << shape[i] << (i + 1 < shape.size() ? "," : "");
    std::cout << ") =[";
    for (int64_t i = 0; i < std::min(n, (int64_t)10); ++i)
        std::cout << host[i] << (i + 1 < std::min(n, (int64_t)10) ? "," : "");
    if (n > 10) std::cout << ",...";
    std::cout << "]" << std::endl;
}

static std::vector<float> arange(int64_t n, float start = 0.0f) {
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) v[i] = start + static_cast<float>(i) * 0.1f;
    return v;
}

static std::vector<float> ones(int64_t n) { return std::vector<float>(n, 1.0f); }

static std::vector<float> zeros(int64_t n) { return std::vector<float>(n, 0.0f); }

static std::vector<float> sigmoidVec(int64_t n) {
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) {
        float x = (static_cast<float>(i % 10) - 5.0f) * 0.5f;
        v[i] = 1.0f / (1.0f + std::exp(-x));
    }
    return v;
}

struct TL { void *addr; aclTensor *t; aclTensorList *l; };

static int MakeTL(const std::vector<float> &data, const std::vector<int64_t> &shape,
                  aclDataType dtype, TL &out) {
    if (CreateTensor(data, shape, dtype, &out.addr, &out.t) != 0) return -1;
    aclTensor *a[] = {out.t};
    out.l = aclCreateTensorList(a, 1);
    return (out.l != nullptr) ? 0 : -1;
}

int main(int argc, char **argv) {
    int64_t T = 3, B = 2, I = 4, H = 5;
    bool batchFirst = false;
    if (argc >= 5) {
        T = std::atoll(argv[1]); B = std::atoll(argv[2]); I = std::atoll(argv[3]); H = std::atoll(argv[4]);
    }
    if (argc >= 6) batchFirst = (std::atoi(argv[5]) != 0);

    std::cout << "===== GRU Backward Test T=" << T << " B=" << B << " I=" << I << " H=" << H
              << " batchFirst=" << batchFirst << " =====" << std::endl;

    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS && ret != ACL_ERROR_REPEAT_INITIALIZE) {
        std::cerr << "aclInit failed " << ret << std::endl;
        return -1;
    }
    int32_t dev = 3;
    CHECK_ACL("aclrtSetDevice", aclrtSetDevice(dev));
    aclrtStream stream = nullptr;
    CHECK_ACL("aclrtCreateStream", aclrtCreateStream(&stream));

    aclDataType dt = ACL_FLOAT;
    int64_t G3H = GATES * H;

    // ===== Fixed test data =====
    auto xData = arange(T * B * I, 0.1f);        // input: sequential values
    auto h0Data = arange(B * H, 0.2f);           // initial hidden
    auto wIhData = arange(G3H * I, 0.3f);        // w_ih [3H,I]
    auto wHhData = arange(G3H * H, 0.4f);        // w_hh [3H,H]
    auto rData = sigmoidVec(T * B * H);          // reset gate ~ sigmoid
    auto zData = sigmoidVec(T * B * H);          // update gate ~ sigmoid
    auto nData = sigmoidVec(T * B * H);          // new gate ~ sigmoid
    auto hnData = arange(T * B * H, 0.1f);       // hidden-side pre-activation
    auto hOutData = sigmoidVec(T * B * H);       // output hidden
    auto dyData = arange(T * B * H, 0.01f);      // output grad
    auto dhData = arange(B * H, 0.02f);          // final grad

    // ---- inputs ----
    void *xAddr; aclTensor *xT;
    CHECK_RET("create x", CreateTensor(xData, {T,B,I}, dt, &xAddr, &xT) == 0);

    void *hxA; aclTensor *hxT;
    CHECK_RET("create hx", CreateTensor(h0Data, {1,B,H}, dt, &hxA, &hxT) == 0);

    void *wIhA, *wHhA, *bIhA, *bHhA;
    aclTensor *wIhTensor, *wHhT, *bIhT, *bHhT;
    CHECK_RET("w_ih", CreateTensor(wIhData, {G3H,I}, dt, &wIhA, &wIhTensor) == 0);
    CHECK_RET("w_hh", CreateTensor(wHhData, {G3H,H}, dt, &wHhA, &wHhT) == 0);
    CHECK_RET("b_ih", CreateTensor(zeros(G3H), {G3H}, dt, &bIhA, &bIhT) == 0);
    CHECK_RET("b_hh", CreateTensor(zeros(G3H), {G3H}, dt, &bHhA, &bHhT) == 0);
    aclTensor *pArr[] = {wIhTensor, wHhT, bIhT, bHhT};
    auto *paramsL = aclCreateTensorList(pArr, 4);
    CHECK_RET("params list", paramsL != nullptr);

    void *dyA; aclTensor *dyT;
    CHECK_RET("dy", CreateTensor(dyData, {T,B,H}, dt, &dyA, &dyT) == 0);

    void *dhA; aclTensor *dhT;
    CHECK_RET("dh", CreateTensor(dhData, {1,B,H}, dt, &dhA, &dhT) == 0);

    auto makeGateTL = [&](const std::vector<float> &d) -> TL {
        TL tl;
        if (MakeTL(d, {T,B,H}, dt, tl) != 0) { std::cerr << "gateTL failed" << std::endl; }
        return tl;
    };
    TL rTL = makeGateTL(rData), zTL = makeGateTL(zData), nTL = makeGateTL(nData);
    TL hnTL = makeGateTL(hnData), hTL = makeGateTL(hOutData);

    // ---- outputs ----
    void *dxOA; aclTensor *dxOT;
    CHECK_RET("dxOut", CreateZeros({T,B,I}, dt, &dxOA, &dxOT) == 0);
    void *dhPOA; aclTensor *dhPOT;
    CHECK_RET("dhPrevOut", CreateZeros({1,B,H}, dt, &dhPOA, &dhPOT) == 0);
    void *dwIOA, *dwHOA, *dbIOA, *dbHOA;
    aclTensor *dwIOT, *dwHOT, *dbIOT, *dbHOT;
    CHECK_RET("dw_ih_o", CreateZeros({G3H,I}, dt, &dwIOA, &dwIOT) == 0);
    CHECK_RET("dw_hh_o", CreateZeros({G3H,H}, dt, &dwHOA, &dwHOT) == 0);
    CHECK_RET("db_ih_o", CreateZeros({G3H}, dt, &dbIOA, &dbIOT) == 0);
    CHECK_RET("db_hh_o", CreateZeros({G3H}, dt, &dbHOA, &dbHOT) == 0);
    aclTensor *dpArr[] = {dwIOT, dwHOT, dbIOT, dbHOT};
    auto *dpL = aclCreateTensorList(dpArr, 4);
    CHECK_RET("dparamsOut list", dpL != nullptr);

    // ===== Run =====
    std::cout << "[INFO] aclnnGRUBackwardGetWorkspaceSize..." << std::endl;
    uint64_t ws = 0;
    aclOpExecutor *exec = nullptr;
    auto status = aclnnGRUBackwardGetWorkspaceSize(
        xT, paramsL, hxT, dyT, dhT, rTL.l, zTL.l, nTL.l, hnTL.l, hTL.l,
        nullptr, true, 1, false, batchFirst, dxOT, dhPOT, dpL, &ws, &exec);
    if (status != 0) { std::cerr << "[ERROR] GetWorkspaceSize status=" << status << std::endl; return -1; }
    std::cout << "[INFO] ws=" << ws << std::endl;

    void *wsAddr = nullptr;
    if (ws > 0) CHECK_ACL("aclrtMalloc ws", aclrtMalloc(&wsAddr, ws, ACL_MEM_MALLOC_HUGE_FIRST));

    std::cout << "[INFO] aclnnGRUBackward..." << std::endl;
    status = aclnnGRUBackward(wsAddr, ws, exec, stream);
    if (status != 0) { std::cerr << "[ERROR] aclnnGRUBackward status=" << status << std::endl; return -1; }
    CHECK_ACL("aclrtSynchronizeStream", aclrtSynchronizeStream(stream));
    std::cout << "[INFO] OK!" << std::endl;

    // ===== Results =====
    std::cout << "\n===== Results =====" << std::endl;
    PrintResult("dxOut",     dxOA,  {T,B,I});
    PrintResult("dhPrevOut", dhPOA, {1,B,H});
    PrintResult("dwIhOut",   dwIOA, {G3H,I});
    PrintResult("dwHhOut",   dwHOA, {G3H,H});
    PrintResult("dbIhOut",   dbIOA, {G3H});
    PrintResult("dbHhOut",   dbHOA, {G3H});

    // ===== Cleanup =====
    if (wsAddr) aclrtFree(wsAddr);
    aclDestroyTensorList(dpL);
    aclrtFree(dxOA); aclDestroyTensor(dxOT);
    aclrtFree(dhPOA); aclDestroyTensor(dhPOT);
    aclrtFree(dwIOA); aclDestroyTensor(dwIOT);
    aclrtFree(dwHOA); aclDestroyTensor(dwHOT);
    aclrtFree(dbIOA); aclDestroyTensor(dbIOT);
    aclrtFree(dbHOA); aclDestroyTensor(dbHOT);
    auto freeTL = [](TL &tl){ aclDestroyTensorList(tl.l); aclrtFree(tl.addr); aclDestroyTensor(tl.t); };
    freeTL(rTL); freeTL(zTL); freeTL(nTL); freeTL(hnTL); freeTL(hTL);
    aclrtFree(dyA); aclDestroyTensor(dyT);
    aclrtFree(dhA); aclDestroyTensor(dhT);
    aclDestroyTensorList(paramsL);
    aclrtFree(wIhA); aclDestroyTensor(wIhTensor);
    aclrtFree(wHhA); aclDestroyTensor(wHhT);
    aclrtFree(bIhA); aclDestroyTensor(bIhT);
    aclrtFree(bHhA); aclDestroyTensor(bHhT);
    aclrtFree(hxA); aclDestroyTensor(hxT);
    aclrtFree(xAddr); aclDestroyTensor(xT);
    aclrtDestroyStream(stream);
    aclrtResetDevice(dev);
    aclFinalize();
    std::cout << "\n[INFO] TEST PASSED!" << std::endl;
    return 0;
}
```
