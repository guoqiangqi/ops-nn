# aclnnBlockLstmGrad

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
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

- 算子功能：统一TF BlockLSTMGrad（V1+V2）反向传播计算。基于正向输入与前向缓存，计算BlockLSTM的输入、权重、偏置及各门控的梯度。
- 计算公式：

**变量定义**

* **前向输入**：$x$ (`x` [T,B,I])，$cs_{prev}$ (`csPrev` [B,H])，$h_{prev}$ (`hPrev` [B,H])，$w$ (`w` [I+H,4H])，$b$ (`b` [4H])
* **前向缓存**：$i, cs, f, o, ci, co, h$ (各门激活值与细胞状态 [T,B,H])
* **梯度输入**：$\delta cs$ (`csGrad` [T,B,H])，$\delta h$ (`hGrad` [T,B,H])
* **输出梯度**：$\delta x$ (`xGradOut`)，$\delta cs_{prev}$ (`csPrevGradOut`)，$\delta h_{prev}$ (`hPrevGradOut`)，$\delta w$ (`wGradOut`)，$\delta wci$ (`wciGradOut`)，$\delta wcf$ (`wcfGradOut`)，$\delta wco$ (`wcoGradOut`)，$\delta b$ (`bGradOut`)

**反向计算过程**

沿时间步反向递归，计算各门控的预激活梯度 $\delta a_i, \delta a_f, \delta a_g, \delta a_o$，并逐步回传细胞状态梯度与隐藏状态梯度。基于门控梯度进一步计算输入梯度 $\delta x$、权重梯度 $\delta w$ 与偏置梯度 $\delta b$。

$$
\begin{aligned}
\delta c_{total} &= \delta h_t \cdot o_t \cdot (1 - \tanh^2(c_t)) + \delta c_t \\
\delta a_i &= (\delta c_{total} \cdot g_t) \cdot i_t \cdot (1 - i_t) \\
\delta a_f &= (\delta c_{total} \cdot c_{t-1}) \cdot f_t \cdot (1 - f_t) \\
\delta a_g &= (\delta c_{total} \cdot i_t) \cdot (1 - g_t^2) \\
\delta a_o &= (\delta h_t \cdot \tanh(c_t)) \cdot o_t \cdot (1 - o_t)
\end{aligned}
$$

$\delta w$ 和 $\delta b$ 通过对时间步和Batch维度求和累加得到，算子使用原子加（atomic add）进行累加。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnBlockLstmGradGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnBlockLstmGrad”接口执行计算。

```Cpp
aclnnStatus aclnnBlockLstmGradGetWorkspaceSize(
    const aclIntArray *seqLenMax,
    const aclTensor *x,
    const aclTensor *csPrev,
    const aclTensor *hPrev,
    const aclTensor *w,
    const aclTensor *wci,
    const aclTensor *wcf,
    const aclTensor *wco,
    const aclTensor *b,
    const aclTensor *i,
    const aclTensor *cs,
    const aclTensor *f,
    const aclTensor *o,
    const aclTensor *ci,
    const aclTensor *co,
    const aclTensor *h,
    const aclTensor *csGrad,
    const aclTensor *hGrad,
    bool usePeephole,
    char *gateOrderOptional,
    const aclTensor *xGradOut,
    const aclTensor *csPrevGradOut,
    const aclTensor *hPrevGradOut,
    const aclTensor *wGradOut,
    const aclTensor *wciGradOut,
    const aclTensor *wcfGradOut,
    const aclTensor *wcoGradOut,
    const aclTensor *bGradOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```Cpp
aclnnStatus aclnnBlockLstmGradTensorGetWorkspaceSize(
    const aclTensor *seqLenMax,
    const aclTensor *x,
    const aclTensor *csPrev,
    const aclTensor *hPrev,
    const aclTensor *w,
    const aclTensor *wci,
    const aclTensor *wcf,
    const aclTensor *wco,
    const aclTensor *b,
    const aclTensor *i,
    const aclTensor *cs,
    const aclTensor *f,
    const aclTensor *o,
    const aclTensor *ci,
    const aclTensor *co,
    const aclTensor *h,
    const aclTensor *csGrad,
    const aclTensor *hGrad,
    bool usePeephole,
    char *gateOrderOptional,
    const aclTensor *xGradOut,
    const aclTensor *csPrevGradOut,
    const aclTensor *hPrevGradOut,
    const aclTensor *wGradOut,
    const aclTensor *wciGradOut,
    const aclTensor *wcfGradOut,
    const aclTensor *wcoGradOut,
    const aclTensor *bGradOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```Cpp
aclnnStatus aclnnBlockLstmGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                               aclrtStream stream)
```

## aclnnBlockLstmGradGetWorkspaceSize

- **参数说明：**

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
      <td>seqLenMax</td>
      <td>输入</td>
      <td>表示序列最大长度。</td>
      <td>-</td>
      <td>INT64</td>
      <td>ND</td>
      <td>[1]</td>
      <td>-</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, I]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>csPrev</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入细胞状态初始值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hPrev</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入隐藏状态初始值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>w</td>
      <td>输入</td>
      <td>表示BlockLSTM正向权重矩阵。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[I+H, 4H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wci</td>
      <td>输入</td>
      <td>表示peephole权重ci。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wcf</td>
      <td>输入</td>
      <td>表示peephole权重cf。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wco</td>
      <td>输入</td>
      <td>表示peephole权重co。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>b</td>
      <td>输入</td>
      <td>表示BlockLSTM正向偏置。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[4H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>i</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入门激活值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cs</td>
      <td>输入</td>
      <td>表示BlockLSTM正向细胞状态。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>f</td>
      <td>输入</td>
      <td>表示BlockLSTM正向遗忘门激活值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>o</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出门激活值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>ci</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输入门激活前的值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>co</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出门激活前的值。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>h</td>
      <td>输入</td>
      <td>表示BlockLSTM正向隐藏状态。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>csGrad</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出细胞状态的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hGrad</td>
      <td>输入</td>
      <td>表示BlockLSTM正向输出隐藏状态的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>usePeephole</td>
      <td>输入</td>
      <td>是否使用peephole。</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gateOrderOptional</td>
      <td>输入</td>
      <td>门控顺序。</td>
      <td>支持"ifco"和"icfo"。</td>
      <td>CHAR*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xGradOut</td>
      <td>输出</td>
      <td>表示输入x的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[T, B, I]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>csPrevGradOut</td>
      <td>输出</td>
      <td>表示输入细胞状态初始值的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hPrevGradOut</td>
      <td>输出</td>
      <td>表示输入隐藏状态初始值的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[B, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wGradOut</td>
      <td>输出</td>
      <td>表示权重矩阵w的梯度。通过原子加累加，调用前必须清零。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[I+H, 4H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wciGradOut</td>
      <td>输出</td>
      <td>表示peephole权重ci的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wcfGradOut</td>
      <td>输出</td>
      <td>表示peephole权重cf的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>wcoGradOut</td>
      <td>输出</td>
      <td>表示peephole权重co的梯度。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>bGradOut</td>
      <td>输出</td>
      <td>表示偏置b的梯度。通过原子加累加，调用前必须清零。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[4H]</td>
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
- **返回值：**

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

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
      <td>如果传入参数为aclTensor且非可选输入，是空指针。</td>
    </tr>
    <tr>
      <td rowspan="12">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="12">161002</td>
      <td>如果传入参数为aclTensor，数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>如果传入参数类型为aclTensor，数据类型不同。</td>
    </tr>
    <tr>
      <td>如果传入参数类型为aclTensor，shape不满足对应的shape要求。</td>
    </tr>
  </tbody>
  </table>

## aclnnBlockLstmGrad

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnBlockLstmGradGetWorkspaceSize获取。</td>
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

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 所有输入与输出aclTensor的数据类型必须为FLOAT。
- 仅支持Ascend 950PR/Ascend 950DT。
- wGradOut和bGradOut通过原子加（atomic add）累加写入，调用前必须由调用方清零初始化。
- gateOrderOptional支持"ifco"（默认）和"icfo"两种门控顺序。
- 输入维度I和H必须为C0对齐（即8的倍数）。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>
#include "acl/acl.h"
#include "aclnnop/aclnn_block_lstm_grad.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int64_t T = 4;
    int64_t B = 2;
    int64_t I = 8;
    int64_t H = 4;

    std::vector<int64_t> xShape = {T, B, I};
    std::vector<int64_t> bhShape = {B, H};
    std::vector<int64_t> wShape = {I + H, 4 * H};
    std::vector<int64_t> peepholeShape = {H};
    std::vector<int64_t> bShape = {4 * H};
    std::vector<int64_t> tbhShape = {T, B, H};

    int64_t seqLenMaxVal = T;
    auto seqLenMax = aclCreateIntArray(&seqLenMaxVal, 1);

    void* xDeviceAddr = nullptr;
    void* csPrevDeviceAddr = nullptr;
    void* hPrevDeviceAddr = nullptr;
    void* wDeviceAddr = nullptr;
    void* wciDeviceAddr = nullptr;
    void* wcfDeviceAddr = nullptr;
    void* wcoDeviceAddr = nullptr;
    void* bDeviceAddr = nullptr;
    void* iDeviceAddr = nullptr;
    void* csDeviceAddr = nullptr;
    void* fDeviceAddr = nullptr;
    void* oDeviceAddr = nullptr;
    void* ciDeviceAddr = nullptr;
    void* coDeviceAddr = nullptr;
    void* hDeviceAddr = nullptr;
    void* csGradDeviceAddr = nullptr;
    void* hGradDeviceAddr = nullptr;

    void* xGradDeviceAddr = nullptr;
    void* csPrevGradDeviceAddr = nullptr;
    void* hPrevGradDeviceAddr = nullptr;
    void* wGradDeviceAddr = nullptr;
    void* wciGradDeviceAddr = nullptr;
    void* wcfGradDeviceAddr = nullptr;
    void* wcoGradDeviceAddr = nullptr;
    void* bGradDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* csPrev = nullptr;
    aclTensor* hPrev = nullptr;
    aclTensor* w = nullptr;
    aclTensor* wci = nullptr;
    aclTensor* wcf = nullptr;
    aclTensor* wco = nullptr;
    aclTensor* b = nullptr;
    aclTensor* iTensor = nullptr;
    aclTensor* cs = nullptr;
    aclTensor* f = nullptr;
    aclTensor* o = nullptr;
    aclTensor* ci = nullptr;
    aclTensor* co = nullptr;
    aclTensor* h = nullptr;
    aclTensor* csGrad = nullptr;
    aclTensor* hGrad = nullptr;

    aclTensor* xGradOut = nullptr;
    aclTensor* csPrevGradOut = nullptr;
    aclTensor* hPrevGradOut = nullptr;
    aclTensor* wGradOut = nullptr;
    aclTensor* wciGradOut = nullptr;
    aclTensor* wcfGradOut = nullptr;
    aclTensor* wcoGradOut = nullptr;
    aclTensor* bGradOut = nullptr;

    std::vector<float> xHostData(T * B * I, 1.0f);
    std::vector<float> bhHostData(B * H, 1.0f);
    std::vector<float> wHostData((I + H) * 4 * H, 1.0f);
    std::vector<float> peepholeHostData(H, 1.0f);
    std::vector<float> bHostData(4 * H, 1.0f);
    std::vector<float> tbhHostData(T * B * H, 1.0f);

    std::vector<float> xGradHostData(T * B * I, 0.0f);
    std::vector<float> csPrevGradHostData(B * H, 0.0f);
    std::vector<float> hPrevGradHostData(B * H, 0.0f);
    std::vector<float> wGradHostData((I + H) * 4 * H, 0.0f);
    std::vector<float> wciGradHostData(H, 0.0f);
    std::vector<float> wcfGradHostData(H, 0.0f);
    std::vector<float> wcoGradHostData(H, 0.0f);
    std::vector<float> bGradHostData(4 * H, 0.0f);

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bhHostData, bhShape, &csPrevDeviceAddr, aclDataType::ACL_FLOAT, &csPrev);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bhHostData, bhShape, &hPrevDeviceAddr, aclDataType::ACL_FLOAT, &hPrev);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wHostData, wShape, &wDeviceAddr, aclDataType::ACL_FLOAT, &w);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(peepholeHostData, peepholeShape, &wciDeviceAddr, aclDataType::ACL_FLOAT, &wci);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(peepholeHostData, peepholeShape, &wcfDeviceAddr, aclDataType::ACL_FLOAT, &wcf);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(peepholeHostData, peepholeShape, &wcoDeviceAddr, aclDataType::ACL_FLOAT, &wco);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_FLOAT, &b);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &iDeviceAddr, aclDataType::ACL_FLOAT, &iTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &csDeviceAddr, aclDataType::ACL_FLOAT, &cs);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &fDeviceAddr, aclDataType::ACL_FLOAT, &f);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &oDeviceAddr, aclDataType::ACL_FLOAT, &o);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &ciDeviceAddr, aclDataType::ACL_FLOAT, &ci);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &coDeviceAddr, aclDataType::ACL_FLOAT, &co);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &hDeviceAddr, aclDataType::ACL_FLOAT, &h);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &csGradDeviceAddr, aclDataType::ACL_FLOAT, &csGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tbhHostData, tbhShape, &hGradDeviceAddr, aclDataType::ACL_FLOAT, &hGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(xGradHostData, xShape, &xGradDeviceAddr, aclDataType::ACL_FLOAT, &xGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(csPrevGradHostData, bhShape, &csPrevGradDeviceAddr, aclDataType::ACL_FLOAT, &csPrevGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(hPrevGradHostData, bhShape, &hPrevGradDeviceAddr, aclDataType::ACL_FLOAT, &hPrevGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wGradHostData, wShape, &wGradDeviceAddr, aclDataType::ACL_FLOAT, &wGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wciGradHostData, peepholeShape, &wciGradDeviceAddr, aclDataType::ACL_FLOAT, &wciGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wcfGradHostData, peepholeShape, &wcfGradDeviceAddr, aclDataType::ACL_FLOAT, &wcfGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(wcoGradHostData, peepholeShape, &wcoGradDeviceAddr, aclDataType::ACL_FLOAT, &wcoGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(bGradHostData, bShape, &bGradDeviceAddr, aclDataType::ACL_FLOAT, &bGradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnBlockLstmGradGetWorkspaceSize(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
        iTensor, cs, f, o, ci, co, h, csGrad, hGrad, false, const_cast<char*>("ifco"),
        xGradOut, csPrevGradOut, hPrevGradOut, wGradOut, wciGradOut, wcfGradOut, wcoGradOut, bGradOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockLstmGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnBlockLstmGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockLstmGrad failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto xGradSize = GetShapeSize(xShape);
    std::vector<float> resultXGradData(xGradSize, 0);
    ret = aclrtMemcpy(resultXGradData.data(), resultXGradData.size() * sizeof(resultXGradData[0]), xGradDeviceAddr,
                      xGradSize * sizeof(resultXGradData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy xGrad result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < std::min(xGradSize, (int64_t)8); i++) {
        LOG_PRINT("result xGrad[%ld] is: %f\n", i, resultXGradData[i]);
    }

    auto wGradSize = GetShapeSize(wShape);
    std::vector<float> resultWGradData(wGradSize, 0);
    ret = aclrtMemcpy(resultWGradData.data(), resultWGradData.size() * sizeof(resultWGradData[0]), wGradDeviceAddr,
                      wGradSize * sizeof(resultWGradData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy wGrad result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < std::min(wGradSize, (int64_t)8); i++) {
        LOG_PRINT("result wGrad[%ld] is: %f\n", i, resultWGradData[i]);
    }

    auto bGradSize = GetShapeSize(bShape);
    std::vector<float> resultBGradData(bGradSize, 0);
    ret = aclrtMemcpy(resultBGradData.data(), resultBGradData.size() * sizeof(resultBGradData[0]), bGradDeviceAddr,
                      bGradSize * sizeof(resultBGradData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy bGrad result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < bGradSize; i++) {
        LOG_PRINT("result bGrad[%ld] is: %f\n", i, resultBGradData[i]);
    }

    aclDestroyIntArray(seqLenMax);
    aclDestroyTensor(x);
    aclDestroyTensor(csPrev);
    aclDestroyTensor(hPrev);
    aclDestroyTensor(w);
    aclDestroyTensor(wci);
    aclDestroyTensor(wcf);
    aclDestroyTensor(wco);
    aclDestroyTensor(b);
    aclDestroyTensor(iTensor);
    aclDestroyTensor(cs);
    aclDestroyTensor(f);
    aclDestroyTensor(o);
    aclDestroyTensor(ci);
    aclDestroyTensor(co);
    aclDestroyTensor(h);
    aclDestroyTensor(csGrad);
    aclDestroyTensor(hGrad);
    aclDestroyTensor(xGradOut);
    aclDestroyTensor(csPrevGradOut);
    aclDestroyTensor(hPrevGradOut);
    aclDestroyTensor(wGradOut);
    aclDestroyTensor(wciGradOut);
    aclDestroyTensor(wcfGradOut);
    aclDestroyTensor(wcoGradOut);
    aclDestroyTensor(bGradOut);

    aclrtFree(xDeviceAddr);
    aclrtFree(csPrevDeviceAddr);
    aclrtFree(hPrevDeviceAddr);
    aclrtFree(wDeviceAddr);
    aclrtFree(wciDeviceAddr);
    aclrtFree(wcfDeviceAddr);
    aclrtFree(wcoDeviceAddr);
    aclrtFree(bDeviceAddr);
    aclrtFree(iDeviceAddr);
    aclrtFree(csDeviceAddr);
    aclrtFree(fDeviceAddr);
    aclrtFree(oDeviceAddr);
    aclrtFree(ciDeviceAddr);
    aclrtFree(coDeviceAddr);
    aclrtFree(hDeviceAddr);
    aclrtFree(csGradDeviceAddr);
    aclrtFree(hGradDeviceAddr);
    aclrtFree(xGradDeviceAddr);
    aclrtFree(csPrevGradDeviceAddr);
    aclrtFree(hPrevGradDeviceAddr);
    aclrtFree(wGradDeviceAddr);
    aclrtFree(wciGradDeviceAddr);
    aclrtFree(wcfGradDeviceAddr);
    aclrtFree(wcoGradDeviceAddr);
    aclrtFree(bGradDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
