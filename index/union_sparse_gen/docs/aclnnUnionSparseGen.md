# aclnnUnionSparseGen

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960PR&960DT系列产品</term> | x |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | x |
| <term>Atlas推理系列产品</term> | x |
| <term>Atlas训练系列产品</term> | x |

## 功能说明

- **接口功能**：将同一请求内相邻的unionSize个query选中的KV块进行升序去重，生成并集块索引、实际并集块数和逐KVtoken的query位掩码，用于块稀疏注意力的前处理。支持有序或无序索引输入，以及按query自动补入不完整因果尾块。

- **计算公式**：

  以下计算对每个KV头、每个请求分别进行。Qb和KVb分别表示第b个请求的有效query长度和有效KV长度：
  传入seqUsed时使用对应值，否则使用cuSqlen的相邻差分。K是sparseIdx最后一维的存储容量。

  cuQ非空时按真实前缀定位。cuQ为空时B取seqUsedQ.shape[0]，须同时提供seqUsedKv且T可被B整除；Sq=T/B，qBase[b]=b*Sq，有效Q来自seqUsedQ而非其前缀和。B=0时要求T=G=0；不以max补齐长度或存储偏移。固定模式可兼容传入cuKV，但只检查描述符、不读取其内容。

  **分组与块并集。**将一个请求内相邻的unionSize行query分为一组，最后一组可以不足unionSize行，组不跨请求。
  每行只读取sparseCount指定的有效前缀，按residualBlockMode处理选中块后，对组内各行的块ID求并集并升序去重。
  结果写入unionSparseIdx，实际块数写入unionSparseCount。块ID是请求内的逻辑编号，块d对应的KVtoken范围为
  `[d×blockY,(d+1)×blockY)`。

  **尾块处理。**设q为query在请求内的位置，从0开始编号，其因果可见长度为：

  ```text
  V(q) = KVb - Qb + q + 1
  ```

  该query只能看见编号小于V(q)且位于有效KV范围内的token。这是右下对齐：最后一个query可以看到最后一个有效KVtoken。
  residualBlockMode=0时仅使用显式选中的合法块；即使某块的因果掩码全为0，该块仍保留在并集中。
  residualBlockMode=1时，显式索引只采用完整可见块；V(q)>0且V(q)%blockY不为0时，再为该query补入块
  `floor(V(q)/blockY)`。补入块也参与并集，并保留它属于哪个query的信息。

  **逐token位掩码。**每个并集块展开成blockY个KVtoken，每个token对应一个INT32掩码。
  掩码的第i位对应组内第i个query；i是组内编号，q是该query在请求内的编号，两者不要混用。
  对unionSparseIdx[h,g,j]中的块d及块内偏移t：

  ```text
  kvToken = d × blockY + t
  exactMask中的位置 = [h,g,j×blockY+t]
  ```

  仅当组内第i个query存在、该query选中了块d（含自动补入），且满足
  `0<=kvToken<KVb`和`kvToken<V(q)`时，将该掩码的第i位设为1，否则设为0。
  各query的位合并到同一个INT32中，例如值3表示第0、1个query均可见，值2表示仅第1个query可见。
  不足unionSize行的组，其余位为0。

  **输出形状。**H为KV头数，G为所有请求的分组总数，Lmax为各请求逻辑KV块数的最大值（至少为1），U为自动分配的块容量：

  ```text
  G    = Σb ceil(Qb / unionSize)
  Lmax = max(1, max_b ceil(KVb / blockY))
  U    = min(unionSize × (K + residualBlockMode), Lmax)

  unionSparseIdx   : [H,G,U]
  unionSparseCount : [H,G]
  exactMask        : [H,G,U×blockY]
  ```

  U是存储容量，实际块数由unionSparseCount给出；未使用的索引位置填充-1，对应的blockY个掩码填充0。

  例如，H=1、Qb=2、KVb=7、K=1、blockY=4、unionSize=8、residualBlockMode=0，两行都只选择块1。
  两行的V(q)分别为6、7；块1对应KVtoken4、5、6、7，因此query0可以看到token4、5，
  query1可以看到token4、5、6。此时G=1、Lmax=2、U=2，三个输出为：

  ```text
  unionSparseIdx   = [[[1,-1]]]
  unionSparseCount = [[1]]
  exactMask        = [[[3,3,2,0, 0,0,0,0]]]
  ```

  块1的四个掩码依次表示：两行均可见、两行均可见、仅query1可见、均不可见；后四项是未使用索引槽的填充。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnUnionSparseGenGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnUnionSparseGen”接口执行计算。

```cpp
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
  const aclTensor* sparseIdx,
  const aclTensor* sparseCount,
  const aclTensor* cuSqlenQ,
  const aclTensor* cuSqlenKv,
  const aclTensor* seqUsedQ,
  const aclTensor* seqUsedKv,
  int64_t          blockX,
  int64_t          blockY,
  int64_t          unionSize,
  int64_t          maskType,
  int64_t          maxQSeqlen,
  int64_t          maxKvSeqlen,
  int64_t          layoutSparsePattern,
  bool             isInputIdxSorted,
  int64_t          residualBlockMode,
  int64_t          numQUnionGroups,
  int64_t          maxLogicalBlocks,
  aclTensor*       unionSparseIdx,
  aclTensor*       unionSparseCount,
  aclTensor*       exactMask,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor);
```

```cpp
aclnnStatus aclnnUnionSparseGen(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream);
```

## aclnnUnionSparseGenGetWorkspaceSize

- **参数说明：**

  <table style="table-layout: fixed; width: 1550px">
  <colgroup>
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
      <th style="white-space: nowrap">参数名</th>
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
      <td style="white-space: nowrap">sparseIdx（aclTensor*）</td>
      <td>输入</td>
      <td>每个query选中的逻辑KV块索引。</td>
      <td>支持空Tensor，K必须大于0。仅处理每行sparseCount指定的有效前缀，前缀外可填充-1。负索引和超出有效KV逻辑域的索引不参与并集；重复索引合并。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,T,K]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">sparseCount（aclTensor*）</td>
      <td>输入</td>
      <td>每个query的有效索引数量。</td>
      <td>支持空Tensor。shape必须与sparseIdx的前两维一致。有效前缀长度为min(max(sparseCount,0),K)。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,T]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">cuSqlenQ（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求query存储长度的前缀和；前缀模式条件必传。</td>
      <td>非空时为[B+1]，首元素为0，非降序且末元素为T；seqUsedQ优先给出有效长度。可传空指针，此时seqUsedQ和seqUsedKv必传，按固定请求槽位qBase=b*(T/B)寻址。B=0要求T=G=0。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B+1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">cuSqlenKv（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求KV存储长度的前缀和。</td>
      <td>前缀模式非空时首元素为0且非降序；未传seqUsedKv时取差分。省略时须有seqUsedKv。固定槽位模式推荐传空；若传入，仅校验dtype/rank/batch，忽略内容。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B+1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">seqUsedQ（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求的有效query长度。</td>
      <td>支持B=0的空Tensor。前缀模式可省略，传入时优先于cuQ差分；固定槽位模式必传，0≤seqUsedQ[b]≤T/B，实际长度可各不相同。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">seqUsedKv（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求的有效KV长度。</td>
      <td>支持B=0的空Tensor。前缀模式有cuKv时可省略；固定槽位模式或无cuKv时必传。取值非负；仅前缀模式有cuKv时校验不超过相应存储容量，不能用Q槽位限制KV长度。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">blockX（int64_t）</td>
      <td>输入</td>
      <td>输入query块的粒度。</td>
      <td>仅支持1。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">blockY（int64_t）</td>
      <td>输入</td>
      <td>KV块的粒度，对应公式中的Y。</td>
      <td>支持4、8、16、128。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">unionSize（int64_t）</td>
      <td>输入</td>
      <td>每个并集组包含的query行数，对应公式中的W。</td>
      <td>支持8、16、32；按请求分别分组，组不跨请求。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maskType（int64_t）</td>
      <td>输入</td>
      <td>掩码规则整数枚举。</td>
      <td>当前仅支持1=causal，采用右下对齐；0及其他值拒绝。query可见KV长度为V(q)。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maxQSeqlen（int64_t）</td>
      <td>输入</td>
      <td>保留的Q最大长度属性；有实际长度tensor时忽略数值。</td>
      <td>默认-1；任意合法INT64数值均不参与校验、截断、几何或计算，包括-2、0、1。不能代替缺失的实际长度tensor。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maxKvSeqlen（int64_t）</td>
      <td>输入</td>
      <td>保留的KV最大长度属性；有实际长度tensor时忽略数值。</td>
      <td>默认-1；任意合法INT64数值均不参与校验、截断、几何或计算，包括-2、0、1。不能代替缺失的实际长度tensor。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">layoutSparsePattern（int64_t）</td>
      <td>输入</td>
      <td>稀疏模式tensor的布局。</td>
      <td>仅支持4，sparseIdx按[KV头数,总query行数,索引容量]排列。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">isInputIdxSorted（bool）</td>
      <td>输入</td>
      <td>输入索引的排序状态。</td>
      <td>true表示各行有效前缀非降序，允许重复；false表示有效前缀可以无序。有效前缀外不要求有序。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">residualBlockMode（int64_t）</td>
      <td>输入</td>
      <td>不完整KV尾块的处理方式，对应公式中的R。</td>
      <td>支持0或1。0：仅使用显式选择的合法块，因果掩码全零的块仍保留。1：显式索引只采用满足d&lt;floor(max(V(q),0)/Y)的完整可见块；V(q)&gt;0且V(q)%Y!=0时，为该query补入块floor(V(q)/Y)，不挤掉已选块；count为0时也可补尾。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">numQUnionGroups（int64_t）</td>
      <td>输入</td>
      <td>所有请求的并集组总数。</td>
      <td>必须等于公式中的G，取值非负。调用方根据已知的有效query长度计算并传入。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maxLogicalBlocks（int64_t）</td>
      <td>输入</td>
      <td>所有请求的最大逻辑KV块数。</td>
      <td>必须等于公式中的Lmax，取值范围为[1,INT32_MAX]。调用方根据已知的有效KV长度计算并传入。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">unionSparseIdx（aclTensor*）</td>
      <td>输出</td>
      <td>各组的升序去重KV块索引。</td>
      <td>支持空Tensor。shape必须为[H,G,U]，U按公式自动计算。有效前缀外填充-1。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,G,U]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">unionSparseCount（aclTensor*）</td>
      <td>输出</td>
      <td>各组的实际并集块数。</td>
      <td>支持空Tensor。shape必须为[H,G]，输出值为[0,U]。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,G]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">exactMask（aclTensor*）</td>
      <td>输出</td>
      <td>各并集块展开后的逐token查询位掩码，对应公式中的exactMask。</td>
      <td>支持空Tensor。shape必须为[H,G,U×Y]。bit i为1表示组内第i个query可见；bit31为合法位，INT32值可以为负。未使用位置和缺失query对应位为0。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,G,U×Y]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1100px">
  <colgroup>
    <col style="width: 300px">
    <col style="width: 150px">
    <col style="width: 650px">
  </colgroup>
  <thead>
    <tr>
      <th style="white-space: nowrap">返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="white-space: nowrap">ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>sparseIdx、sparseCount、unionSparseIdx、unionSparseCount、exactMask、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入或输出的数据类型、数据格式、shape不满足要求；输入参数取值不在支持范围内；前缀模式cuSqlenKv与seqUsedKv同时为空，或固定模式缺seqUsedQ/Kv；固定模式T不可被B整除（B=0时T/G须为0）；maskType不为1；输出shape不满足推导公式；输入或输出字节范围超出INT64表示范围。</td>
    </tr>
  </tbody>
  </table>

## aclnnUnionSparseGen

- **参数说明：**

  <table style="table-layout: fixed; width: 1100px">
  <colgroup>
    <col style="width: 200px">
    <col style="width: 130px">
    <col style="width: 770px">
  </colgroup>
  <thead>
    <tr>
      <th style="white-space: nowrap">参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="white-space: nowrap">workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnUnionSparseGenGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 默认确定性实现。
- 所有输入、输出tensor须位于同一Device，不支持私有数据格式。
- 输入、输出tensor的维度乘积及INT32数据的字节范围须能由INT64表示。
- 调用方须保证Device侧实际长度数据与numQUnionGroups、maxLogicalBlocks一致；max属性数值被忽略；接口不将Device侧长度回读到Host进行校验。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

<term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：

```cpp
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_union_sparse_gen.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)       \
  do {                                \
    printf(message, ##__VA_ARGS__);    \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                           ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return 1);
  return 0;
}

int main() {
  // 1. device/stream初始化。
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出：H=1，Q=2，KV=4，K=1，Y=4，W=8，G=1，Lmax=1，U=1。
  std::vector<int64_t> sparseShape = {1, 2, 1};
  std::vector<int64_t> countShape = {1, 2};
  std::vector<int64_t> lengthShape = {2};
  std::vector<int64_t> unionShape = {1, 1, 1};
  std::vector<int64_t> unionCountShape = {1, 1};
  std::vector<int64_t> maskShape = {1, 1, 4};
  std::vector<int32_t> sparseHostData = {0, 0};
  std::vector<int32_t> countHostData = {1, 1};
  std::vector<int32_t> cuQHostData = {0, 2};
  std::vector<int32_t> cuKvHostData = {0, 4};
  std::vector<int32_t> unionHostData(1, 0);
  std::vector<int32_t> unionCountHostData(1, 0);
  std::vector<int32_t> maskHostData(4, 0);

  void* sparseDeviceAddr = nullptr;
  void* countDeviceAddr = nullptr;
  void* cuQDeviceAddr = nullptr;
  void* cuKvDeviceAddr = nullptr;
  void* unionDeviceAddr = nullptr;
  void* unionCountDeviceAddr = nullptr;
  void* maskDeviceAddr = nullptr;
  aclTensor* sparseIdx = nullptr;
  aclTensor* sparseCount = nullptr;
  aclTensor* cuSqlenQ = nullptr;
  aclTensor* cuSqlenKv = nullptr;
  aclTensor* unionSparseIdx = nullptr;
  aclTensor* unionSparseCount = nullptr;
  aclTensor* exactMask = nullptr;

  ret = CreateAclTensor(sparseHostData, sparseShape, &sparseDeviceAddr, ACL_INT32, &sparseIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(countHostData, countShape, &countDeviceAddr, ACL_INT32, &sparseCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuQHostData, lengthShape, &cuQDeviceAddr, ACL_INT32, &cuSqlenQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuKvHostData, lengthShape, &cuKvDeviceAddr, ACL_INT32, &cuSqlenKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(unionHostData, unionShape, &unionDeviceAddr, ACL_INT32, &unionSparseIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(unionCountHostData, unionCountShape, &unionCountDeviceAddr,
                        ACL_INT32, &unionSparseCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(maskHostData, maskShape, &maskDeviceAddr, ACL_INT32, &exactMask);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用两段式接口。
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnUnionSparseGenGetWorkspaceSize(
      sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, nullptr, nullptr,
      1, 4, 8, int64_t{1}, -1, -1, 4, true, 0, 1, 1,
      unionSparseIdx, unionSparseCount, exactMask, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnUnionSparseGenGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnUnionSparseGen(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUnionSparseGen failed. ERROR: %d\n", ret); return ret);

  // 4. 同步执行结果并将输出拷贝到Host。
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(unionHostData.data(), sizeof(int32_t), unionDeviceAddr,
                    sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = aclrtMemcpy(unionCountHostData.data(), sizeof(int32_t), unionCountDeviceAddr,
                    sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = aclrtMemcpy(maskHostData.data(), maskHostData.size() * sizeof(int32_t), maskDeviceAddr,
                    maskHostData.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  LOG_PRINT("unionSparseIdx=[%d], unionSparseCount=[%d]\n", unionHostData[0], unionCountHostData[0]);
  LOG_PRINT("exactMask=[%d,%d,%d,%d]\n",
            maskHostData[0], maskHostData[1], maskHostData[2], maskHostData[3]);
  // 预期输出：unionSparseIdx=[0]，unionSparseCount=[1]，exactMask=[3,3,3,2]。

  // 5. 释放资源。
  aclDestroyTensor(sparseIdx);
  aclDestroyTensor(sparseCount);
  aclDestroyTensor(cuSqlenQ);
  aclDestroyTensor(cuSqlenKv);
  aclDestroyTensor(unionSparseIdx);
  aclDestroyTensor(unionSparseCount);
  aclDestroyTensor(exactMask);
  aclrtFree(sparseDeviceAddr);
  aclrtFree(countDeviceAddr);
  aclrtFree(cuQDeviceAddr);
  aclrtFree(cuKvDeviceAddr);
  aclrtFree(unionDeviceAddr);
  aclrtFree(unionCountDeviceAddr);
  aclrtFree(maskDeviceAddr);
  if (workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

固定槽位对等调用：输入为sparseIdx[H,32,2]、sparseCount[H,32]，两个请求各存16行；
Device长度seqUsedQ=[3,9]、seqUsedKv=[257,1024]，输出描述符分别为[H,3,8]、[H,3]、[H,3,1024]。
下面只列执行计划的差异，后续workspace分配及aclnnUnionSparseGen执行与上例相同。
其结果应与cuQ=[0,16,32]、cuKV=[0,257,1281]及相同seqUsed的前缀调用逐位一致。

```cpp
aclnnStatus BuildFixedSlotPlan(const aclTensor* sparseIdx, const aclTensor* sparseCount,
                              const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
                              aclTensor* unionSparseIdx, aclTensor* unionSparseCount,
                              aclTensor* exactMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
  return aclnnUnionSparseGenGetWorkspaceSize(
      sparseIdx, sparseCount, nullptr, nullptr, seqUsedQ, seqUsedKv,
      1, 128, 8, int64_t{1}, -2, 1, 4, true, 0, 3, 8,
      unionSparseIdx, unionSparseCount, exactMask, workspaceSize, executor);
}
```
