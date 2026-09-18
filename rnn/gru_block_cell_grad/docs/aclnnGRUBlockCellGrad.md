# aclnnGRUBlockCellGrad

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

- 接口功能：GRU block cell 单时间步反向梯度计算。输入上游梯度 d_h 与前向缓存的门控中间量 r、u、c，输出对输入 x 的梯度 d_x、对上一时刻隐状态 h_prev 的梯度 d_h_prev，以及两个门预激活梯度拼接矩阵 d_c_bar、d_r_bar_u_bar。算子在单个 kernel 内完成两条 GEMM 与逐元素梯度链的融合计算，服务于 TensorFlow 图模式下 GRU 网络的训练反向传播。
- 使用场景：通过 aclnn 双段式接口完成 GRU 单时间步反向计算，与前向 GRUBlockCell 的门控输出配合使用。
- 计算公式（∘ 为逐元素乘，× 为矩阵乘，[a | b] 为按列拼接，w_c^T 与 w_ru^T 为权重矩阵的转置）：

  $$
  d\_c\_bar = d\_h \circ (1-u) \circ (1 - c \circ c)
  $$

  $$
  d\_u\_bar = d\_h \circ (h\_prev - c) \circ u \circ (1-u)
  $$

  $$
  [d\_x\_component\_2 \mid d\_h\_prevr] = d\_c\_bar \times w\_c^{T}
  $$

  $$
  d\_r\_bar = (d\_h\_prevr \circ h\_prev \circ r) \circ (1-r)
  $$

  $$
  d\_r\_bar\_u\_bar = [d\_r\_bar \mid d\_u\_bar]
  $$

  $$
  [d\_x\_component\_1 \mid d\_h\_prev\_component\_1] = d\_r\_bar\_u\_bar \times w\_ru^{T}
  $$

  $$
  d\_x = d\_x\_component\_1 + d\_x\_component\_2
  $$

  $$
  d\_h\_prev = d\_h\_prev\_component\_1 + d\_h\_prevr \circ r + d\_h \circ u
  $$

  其中 input_size 为 x 第 1 维的长度，cell_size 为 h_prev 第 1 维的长度；d_x_component_1、d_x_component_2 取两次 GEMM 输出矩阵的前 input_size 列，d_h_prev_component_1、d_h_prevr 取对应输出矩阵的后 cell_size 列。
- 权重与偏置的梯度（d_w_ru、d_w_c、d_b_ru、d_b_c）不在本算子内计算，由上层框架使用输出 d_c_bar、d_r_bar_u_bar 继续完成。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnGRUBlockCellGradGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnGRUBlockCellGrad"接口执行计算。

```cpp
aclnnStatus aclnnGRUBlockCellGradGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *hPrev,
    const aclTensor *wRu,
    const aclTensor *wC,
    const aclTensor *bRu,
    const aclTensor *bC,
    const aclTensor *r,
    const aclTensor *u,
    const aclTensor *c,
    const aclTensor *dH,
    const aclTensor *dXOut,
    const aclTensor *dHPrevOut,
    const aclTensor *dCBarOut,
    const aclTensor *dRBarUBarOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```cpp
aclnnStatus aclnnGRUBlockCellGrad(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnGRUBlockCellGradGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>表示当前时间步输入；数值不进入计算链，仅参与参数校验，其shape定义batch与input_size。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, input_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, input_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>hPrev（const aclTensor*）</td>
      <td>输入</td>
      <td>表示上一时刻隐状态，对应公式中h_prev；其shape定义batch与cell_size。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)，第0维需要与x的第0维一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>wRu（const aclTensor*）</td>
      <td>输入</td>
      <td>表示重置门与更新门的权重，对应公式中w_ru。</td>
      <td><ul><li>不能传入空指针，不支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(input_size+cell_size, 2*cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(input_size+cell_size, 2*cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>wC（const aclTensor*）</td>
      <td>输入</td>
      <td>表示候选状态的权重，对应公式中w_c。</td>
      <td><ul><li>不能传入空指针，不支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(input_size+cell_size, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(input_size+cell_size, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>bRu（const aclTensor*）</td>
      <td>输入</td>
      <td>表示重置门与更新门的偏置；数值不进入计算链，仅参与参数校验。</td>
      <td><ul><li>不能传入空指针，不支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>rank需要为1，shape需要为(2*cell_size,)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(2*cell_size,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>bC（const aclTensor*）</td>
      <td>输入</td>
      <td>表示候选状态的偏置；数值不进入计算链，仅参与参数校验。</td>
      <td><ul><li>不能传入空指针，不支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>rank需要为1，shape需要为(cell_size,)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(cell_size,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>r（const aclTensor*）</td>
      <td>输入</td>
      <td>表示前向重置门输出，对应公式中r。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>u（const aclTensor*）</td>
      <td>输入</td>
      <td>表示前向更新门输出，对应公式中u。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>c（const aclTensor*）</td>
      <td>输入</td>
      <td>表示前向候选状态输出，对应公式中c。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dH（const aclTensor*）</td>
      <td>输入</td>
      <td>表示新隐状态的上游梯度，对应公式中d_h。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dXOut（const aclTensor*）</td>
      <td>输出</td>
      <td>表示对输入x的梯度，对应公式中d_x。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, input_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, input_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dHPrevOut（const aclTensor*）</td>
      <td>输出</td>
      <td>表示对上一时刻隐状态的梯度，对应公式中d_h_prev。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dCBarOut（const aclTensor*）</td>
      <td>输出</td>
      <td>表示对候选状态预激活的梯度，对应公式中d_c_bar。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, cell_size)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dRBarUBarOut（const aclTensor*）</td>
      <td>输出</td>
      <td>表示重置门与更新门预激活梯度的按列拼接，对应公式中d_r_bar_u_bar。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为FLOAT，格式需为ND。</li><li>shape需要为(batch, 2*cell_size)。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>(batch, 2*cell_size)</td>
      <td>×</td>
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
      <td>不能传入空指针。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

  输入形状由(batch, input_size, cell_size)三元组唯一决定，batch、input_size取值需大于等于0，cell_size需大于0。x、bRu、bC为对齐竞品接口保留的参数，数值不进入计算链，仅参与参数校验。

- **返回值**

  aclnnStatus：返回状态码，具体参见aclnn返回码。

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
      <td>任一张量参数或executor为空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>张量数据类型非FLOAT、格式非ND、rank与期望不符，跨张量shape一致性校验不通过，或batch、input_size为负、cell_size小于等于0。</td>
    </tr>
  </tbody></table>

## aclnnGRUBlockCellGrad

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnGRUBlockCellGradGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见aclnn返回码。

## 约束说明

- 确定性说明：aclnnGRUBlockCellGrad默认确定性实现。
- 10个输入与4个输出的rank、shape一致性在接口入口处统一校验，非法参数组合会被拒绝执行。
- 权重与偏置的梯度（d_w_ru、d_w_c、d_b_ru、d_b_c）不在本算子内计算，由上层框架使用输出d_c_bar、d_r_bar_u_bar继续完成。

## 调用示例

示例源码见 [test_aclnn_gru_block_cell_grad.cpp](../examples/test_aclnn_gru_block_cell_grad.cpp)。编译和执行方法参见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)，链接本轮安装的算子库；示例第一个命令行参数为设备 ID，省略时使用 0。

```cpp
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnn_gru_block_cell_grad.h"

namespace {

int32_t CheckAcl(aclError ret, int32_t line)
{
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "ACL error %d at line %d\n", (int32_t)ret, line);
        return 1;
    }
    return 0;
}

int32_t CheckAclnn(aclnnStatus ret, int32_t line)
{
    if (ret != 0) {
        fprintf(stderr, "ACLNN error %d at line %d\n", ret, line);
        return 1;
    }
    return 0;
}

#define CHECK_ACL(call)                                                        \
    do {                                                                       \
        if (CheckAcl((call), __LINE__) != 0) {                                 \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_ACLNN(call)                                                      \
    do {                                                                       \
        if (CheckAclnn((call), __LINE__) != 0) {                               \
            return 1;                                                          \
        }                                                                      \
    } while (0)

// 连续布局的fp32 ND张量：行主序strides，storage shape与view shape一致
struct DeviceTensor {
    void *devMem = nullptr;
    aclTensor *tensor = nullptr;

    ~DeviceTensor()
    {
        if (tensor != nullptr) {
            (void)aclDestroyTensor(tensor);
        }
        if (devMem != nullptr) {
            (void)aclrtFree(devMem);
        }
    }
};

int32_t CreateDeviceTensor(const std::vector<int64_t> &dims,
                           const std::vector<float> &hostData,
                           DeviceTensor &out)
{
    size_t elements = 1;
    for (int64_t dim : dims) {
        elements *= (size_t)dim;
    }
    const size_t bytes = elements * sizeof(float);
    if (CheckAcl(aclrtMalloc(&out.devMem, bytes, ACL_MEM_MALLOC_HUGE_FIRST), __LINE__) != 0) {
        return 1;
    }
    if (!hostData.empty()) {
        if (CheckAcl(aclrtMemcpy(out.devMem, bytes, hostData.data(), bytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE), __LINE__) != 0) {
            return 1;
        }
    }
    std::vector<int64_t> strides(dims.size(), 1);
    for (size_t i = dims.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * dims[i - 1];
    }
    out.tensor = aclCreateTensor(dims.data(), (uint64_t)dims.size(), ACL_FLOAT,
                                 strides.data(), 0, ACL_FORMAT_ND, dims.data(),
                                 (uint64_t)dims.size(), out.devMem);
    return (out.tensor == nullptr) ? 1 : 0;
}

} // namespace

int32_t main(int argc, char **argv)
{
    const int32_t deviceId = argc > 1 ? std::atoi(argv[1]) : 0;
    // 1. 初始化运行时并选择设备
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));

    int32_t exitCode = 0;
    {
        // 2. 构造输入：batch=2、input_size=3、cell_size=4
        const int64_t batch = 2;
        const int64_t inputSize = 3;
        const int64_t cellSize = 4;
        const int64_t kDim = inputSize + cellSize;

        const std::vector<float> xHost((size_t)(batch * inputSize), 0.5f);
        const std::vector<float> hPrevHost((size_t)(batch * cellSize), 0.2f);
        const std::vector<float> wRuHost((size_t)(kDim * 2 * cellSize), 0.05f);
        const std::vector<float> wCHost((size_t)(kDim * cellSize), 0.05f);
        const std::vector<float> bRuHost((size_t)(2 * cellSize), 0.0f);
        const std::vector<float> bCHost((size_t)cellSize, 0.0f);
        const std::vector<float> rHost((size_t)(batch * cellSize), 0.5f);
        const std::vector<float> uHost((size_t)(batch * cellSize), 0.5f);
        const std::vector<float> cHost((size_t)(batch * cellSize), 0.1f);
        const std::vector<float> dHHost((size_t)(batch * cellSize), 1.0f);

        DeviceTensor x, hPrev, wRu, wC, bRu, bC, r, u, c, dH;
        DeviceTensor dX, dHPrev, dCBar, dRBarUBar;
        const std::vector<float> noInit;
        if (CreateDeviceTensor({batch, inputSize}, xHost, x) != 0 ||
            CreateDeviceTensor({batch, cellSize}, hPrevHost, hPrev) != 0 ||
            CreateDeviceTensor({kDim, 2 * cellSize}, wRuHost, wRu) != 0 ||
            CreateDeviceTensor({kDim, cellSize}, wCHost, wC) != 0 ||
            CreateDeviceTensor({2 * cellSize}, bRuHost, bRu) != 0 ||
            CreateDeviceTensor({cellSize}, bCHost, bC) != 0 ||
            CreateDeviceTensor({batch, cellSize}, rHost, r) != 0 ||
            CreateDeviceTensor({batch, cellSize}, uHost, u) != 0 ||
            CreateDeviceTensor({batch, cellSize}, cHost, c) != 0 ||
            CreateDeviceTensor({batch, cellSize}, dHHost, dH) != 0 ||
            CreateDeviceTensor({batch, inputSize}, noInit, dX) != 0 ||
            CreateDeviceTensor({batch, cellSize}, noInit, dHPrev) != 0 ||
            CreateDeviceTensor({batch, cellSize}, noInit, dCBar) != 0 ||
            CreateDeviceTensor({batch, 2 * cellSize}, noInit, dRBarUBar) != 0) {
            exitCode = 1;
        }

        if (exitCode == 0) {
            // 3. 创建Stream并申请workspace
            aclrtStream stream = nullptr;
            CHECK_ACL(aclrtCreateStream(&stream));

            uint64_t workspaceSize = 0;
            aclOpExecutor *executor = nullptr;
            CHECK_ACLNN(aclnnGRUBlockCellGradGetWorkspaceSize(
                x.tensor, hPrev.tensor, wRu.tensor, wC.tensor, bRu.tensor, bC.tensor,
                r.tensor, u.tensor, c.tensor, dH.tensor, dX.tensor, dHPrev.tensor,
                dCBar.tensor, dRBarUBar.tensor, &workspaceSize, &executor));

            void *workspace = nullptr;
            if (workspaceSize > 0) {
                CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
            }

            // 4. 执行计算并同步
            CHECK_ACLNN(aclnnGRUBlockCellGrad(workspace, workspaceSize, executor, stream));
            CHECK_ACL(aclrtSynchronizeStream(stream));

            // 5. 回传结果
            std::vector<float> dXHost((size_t)(batch * inputSize), 0.0f);
            CHECK_ACL(aclrtMemcpy(dXHost.data(), dXHost.size() * sizeof(float), dX.devMem,
                                  dXHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
            printf("d_x[0] = %f\n", dXHost[0]);

            // 6. 释放workspace与Stream
            if (workspace != nullptr) {
                CHECK_ACL(aclrtFree(workspace));
            }
            CHECK_ACL(aclrtDestroyStream(stream));
        }
    }

    // 7. 释放设备与运行时资源
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
    return exitCode;
}
```
