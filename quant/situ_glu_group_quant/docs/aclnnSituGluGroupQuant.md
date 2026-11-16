# aclnnSituGluGroupQuant

## 产品支持情况

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT系列产品</term>：支持

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3系列产品</term>：不支持

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2系列产品</term>：不支持

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2推理产品</term>：不支持

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas推理系列产品</term>：不支持

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas训练系列产品</term>：不支持

<!-- end id6 -->

## 功能说明

- 接口功能：面向 MoE 分组场景的稀疏 SiTU 门控激活与 MXFP8（e4m3fn，blocksize=32）尾轴动态量化融合算子。输入张量 x 的最后一维为拼接的 gate/up 两半（2\*EPR）；激活结果驻留片上不回写 GM，随后按 MX 算法量化为 y(FLOAT8_E4M3FN) + y_scale(FLOAT8_E8M0)。
- 计算公式：

  令 $h = x.shape[-1] // 2$。根据输入参数 activateLeft 对 x 进行前后切分：

  - activateLeft 为 true 时：$gate = x[:, :h], \quad up = x[:, h:]$
  - activateLeft 为 false 时：$gate = x[:, h:], \quad up = x[:, :h]$

  SiTU 激活（全程 fp32 域计算，单次退出舍入）：

  $$
  g = \beta \cdot \tanh\left(\frac{gate}{\beta}\right) \cdot \frac{1}{1+e^{-gate}}, \qquad
  u = linearBeta \cdot \tanh\left(\frac{up}{linearBeta}\right)
  $$

  $$
  act = g \times u
  $$

  可选输入 weight 存在时按行缩放：$act = fp32(act) \times w[row]$。

  MXFP8 量化：沿 axis（当前仅支持 -1）每 32 个元素为一组，由组内最大绝对值 Amax 的指数域导出 FLOAT8_E8M0 缩放因子 s（OCP MX 语义），组内每个元素除以 s 后按 roundMode 舍入并饱和到 FLOAT8_E4M3FN 范围得到 y。Amax 为 NaN 的组整组置零（y=+0，y_scale=0）；Inf 按符号保留。

- 分组语义：可选输入 groupIndex 的第 i 个元素为专家 i 分到的 token 行数（count 模式）；kernel 逐元素累加得到有效行数 validRows = min(sum(groupIndex), totalRows)，仅处理前 validRows 行，其余 padding 行不写出；groupIndex 不传时为全行模式（所有行参与计算）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnSituGluGroupQuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSituGluGroupQuant"接口执行计算。

```cpp
aclnnStatus aclnnSituGluGroupQuantGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *groupIndex,
    double beta,
    double linearBeta,
    bool activateLeft,
    int64_t axis,
    int64_t quantMode,
    int64_t dstType,
    double dstTypeMax,
    const char *roundMode,
    int64_t groupListType,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```cpp
aclnnStatus aclnnSituGluGroupQuant(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnSituGluGroupQuantGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 160px">
  <col style="width: 90px">
  <col style="width: 260px">
  <col style="width: 330px">
  <col style="width: 140px">
  <col style="width: 80px">
  <col style="width: 100px">
  <col style="width: 120px">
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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>待激活量化的数据，最后一维为拼接的 gate/up 两半。</td>
      <td><ul><li>最后一维必须为正偶数。</li><li>EPR = 末维/2 必须为 32 的倍数且在 [128, 3072] 内（tiling 防呆校验拒收）。</li><li>零长维度退化为 0 行计算，不拒收。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-25</td>
      <td>√（自动转连续）</td>
    </tr>
    <tr>
      <td>weight（aclTensor*）</td>
      <td>输入</td>
      <td>可选输入。逐 token（行）的缩放因子，按全局行号索引；存在时激活结果在 fp32 域按行缩放后再量化。</td>
      <td><ul><li>不传（nullptr）则不缩放。</li><li>元素个数必须等于 x 展开后的总行数（tiling 校验拒收）。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>groupIndex（aclTensor*）</td>
      <td>输入</td>
      <td>可选输入。每个专家分到的 token 行数（count 模式）。</td>
      <td><ul><li>不传（nullptr）为全行模式（所有行参与计算）。</li><li>传入为分组语义：validRows = min(sum, totalRows)，padding 行不写出。</li><li>groupListType 必须为 1。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>beta（double）</td>
      <td>输入</td>
      <td>gate 支路的 SiTU 激活参数。</td>
      <td>必须大于 0，默认 1.0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>linearBeta（double）</td>
      <td>输入</td>
      <td>up 支路的 SiTU 激活参数。</td>
      <td>必须大于 0，默认 1.0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activateLeft（bool）</td>
      <td>输入</td>
      <td>gate/up 方向选择。</td>
      <td>true：gate 取 x 前半部分；false（默认）：gate 取 x 后半部分。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>输入</td>
      <td>量化轴。</td>
      <td>当前仅支持 -1（尾轴），默认 -1。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode（int64_t）</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td>当前仅支持 0（MX 量化），默认 0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>目标量化数据类型。</td>
      <td>当前仅支持 36（FLOAT8_E4M3FN），默认 36。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax（double）</td>
      <td>输入</td>
      <td>目标数据类型数值上限。</td>
      <td>取值 >= 0，当前不参与计算，默认 0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode（char*）</td>
      <td>输入</td>
      <td>舍入模式。</td>
      <td>当前仅支持 "rint"，默认 "rint"。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groupListType（int64_t）</td>
      <td>输入</td>
      <td>groupIndex 的语义模式。</td>
      <td>当前必须显式传 1（count 模式）；0（cumsum 预留模式）会被拒收。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>输出</td>
      <td>量化结果。</td>
      <td>shape = x.shape[:-1] + [EPR]。</td>
      <td>FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>1-25</td>
      <td>×</td>
    </tr>
    <tr>
      <td>yScaleOut（aclTensor*）</td>
      <td>输出</td>
      <td>MX 量化缩放因子。</td>
      <td>shape = x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2]。</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>2-25</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回 workspace 大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回 op 执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## aclnnSituGluGroupQuant

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 770px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSituGluGroupQuantGetWorkspaceSize获取。</td>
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
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- x.shape[-1] 必须为正偶数；EPR = x.shape[-1] / 2 必须为 32 的倍数且在 [128, 3072] 区间内（越界场景对应原算子已知缺陷：EPR &lt; 128 时 y_scale 静默丢失、EPR % 32 != 0 时尾组垃圾，tiling 防呆直接拒收）。
- beta > 0，linearBeta > 0。
- axis 当前仅支持 -1；quantMode 仅支持 0；dstType 仅支持 36（FLOAT8_E4M3FN）；roundMode 仅支持 "rint"；groupListType 必须显式传 1。非法值均被校验拒收。
- weight 存在时元素个数必须等于 x 展开后的总行数，否则拒收。
- x 支持 1 维及以上（框架上限 25 维），不拒空 Tensor（零长维度退化为 0 行计算）。
- 确定性说明：aclnnSituGluGroupQuant 默认确定性实现。

## 调用示例

示例代码如下（完整工程见 [test_aclnn_situ_glu_group_quant](../examples/arch35/test_aclnn_situ_glu_group_quant.cpp)），仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_situ_glu_group_quant.h"

// 1. 构造输入：x [M, 2*EPR]（gate/up 拼接）、可选 groupIndex（专家行数，INT64）
// 2. 两段式调用：
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;

// 可选输入不使用时传 nullptr：
//   weight 不缩放 / groupIndex 全行模式
aclnnStatus ret = aclnnSituGluGroupQuantGetWorkspaceSize(
    x, nullptr, groupIndex, /*beta*/1.0, /*linearBeta*/1.0,
    /*activateLeft*/false, /*axis*/-1, /*quantMode*/0, /*dstType*/36,
    /*dstTypeMax*/0.0, /*roundMode*/"rint", /*groupListType*/1,
    y, yScale, &workspaceSize, &executor);
// 检查 ret == ACL_SUCCESS 后申请 workspace 并执行第二段
void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
ret = aclnnSituGluGroupQuant(workspace, workspaceSize, executor, stream);
```
