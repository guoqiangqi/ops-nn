# aclnnUnionSparseGen

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/index/union_sparse_gen) · [评审PR](https://gitcode.com/cann/ops-nn/merge_requests/14010)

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

- **接口功能**：将每个请求内相邻query显式选择的逻辑KV块求升序去重并集，输出实际并集块数和逐token的query membership位掩码。

- **计算公式**：

  对KV头h、请求b的一组query，令组内query i的显式选中合法块集合为S_i，按升序排列其并集：

  ```text
  D = sort(∪i S_i)
  unionSparseIdx[h,g,r] = D[r]
  unionSparseCount[h,g] = |D|
  p = D[r] × Y + t
  C_0(i,p) = 1
  C_1(i,p) = [p < KV_b - Q_b + q_i + 1]
  exactMask[h,g,r×Y+t] = OR_i (2^i × [D[r]∈S_i] × [0≤p<KV_b] × C_maskType(i,p))
  ```

  q_i是请求内query位置，i是组内位编号，Y=blockShape[1]。
  Q_b、KV_b是有效长度，优先取seqUsed，否则取对应cuSqlen差分。
  maskType=0只保留membership与有效KV边界；maskType=1增加右下对齐causal，最后一个query可见最后一个有效KVtoken。
  两种mask均不改变D和count，合法但全零mask的块仍保留。并集之外idx填-1，mask填0。

  令H为KV头数、K为输入最后一维容量，输出几何为：

  ```text
  G = Σ_b ceil(Q_b / unionSize)
  Lmax = max(1, max_b ceil(KV_b / Y))
  U = min(unionSize × K, Lmax)
  unionSparseIdx   : [H,G,U]
  unionSparseCount : [H,G]
  exactMask        : [H,G,U×Y]
  ```

  例如Q3、KV259，三行分别选择[0,2]、[0]、[1,2]，得到D=[0,1,2]，count=3。
  块0/1的mask分别为128个3/4。块2的前三个token在maskType=0时为[5,5,5]，在maskType=1时为[5,4,4]；其余125列均为0。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnUnionSparseGenGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnUnionSparseGen”接口执行计算。

```cpp
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
  const aclTensor* sparseBlockIdx,
  const aclTensor* sparseBlockCount,
  const aclTensor* cuSqlenQOptional,
  const aclTensor* cuSqlenKvOptional,
  const aclTensor* seqUsedQOptional,
  const aclTensor* seqUsedKvOptional,
  const aclIntArray* blockShape,
  int64_t          unionSize,
  int64_t          maskType,
  int64_t          maxQSeqlen,
  int64_t          maxKvSeqlen,
  int64_t          layoutSparsePattern,
  bool             isInputIdxSorted,
  int64_t          residualBlockMode,
  int64_t          totalqUnionNum,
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

ACLNN 的四个可选 Tensor 形参统一使用 `Optional` 后缀：`cuSqlenQOptional`、`cuSqlenKvOptional`、`seqUsedQOptional`、`seqUsedKvOptional`。属性blockShape不加Optional后缀。GE属性可选表示有默认值，不表示C调用可以省略该实参；升级后ACLNN调用方须重新编译。

- **参数说明**：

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
      <td style="white-space: nowrap">sparseBlockIdx（aclTensor*）</td>
      <td>输入</td>
      <td>每个query选中的逻辑KV块索引。</td>
      <td>逻辑块ID；每行有效前缀之外不参与计算。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,T,K]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">sparseBlockCount（aclTensor*）</td>
      <td>输入</td>
      <td>每个query的有效索引数量。</td>
      <td>每行有效前缀长度，兼容按[0,K]夹取。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,T]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">cuSqlenQOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求query存储长度的前缀和；前缀模式条件必传。</td>
      <td>nullptr选择固定槽位，否则按Q前缀定位。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B+1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">cuSqlenKvOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求KV存储长度的前缀和。</td>
      <td>KV存储前缀；固定槽位仅检查描述符、不读内容。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B+1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">seqUsedQOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求的有效query长度。</td>
      <td>非前缀的有效Q长度；非空时优先于Q前缀差分。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">seqUsedKvOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>各请求的有效KV长度。</td>
      <td>非前缀的有效KV长度；非空时优先于KV前缀差分。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[B]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">blockShape（aclIntArray*）</td>
      <td>输入</td>
      <td>Q、KV块粒度组成的整数数组。</td>
      <td>元素顺序为[X,Y]；GE默认[1,128]，C接口显式传入。</td>
      <td>INT64</td>
      <td>-</td>
      <td>[2]</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">unionSize（int64_t）</td>
      <td>输入</td>
      <td>每个并集组包含的query行数，对应公式中的W。</td>
      <td>GE默认8；每请求独立分组。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maskType（int64_t）</td>
      <td>输入</td>
      <td>掩码规则整数枚举。</td>
      <td>GE默认0=非因果；1=右下对齐causal；见计算公式。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maxQSeqlen（int64_t）</td>
      <td>输入</td>
      <td>保留的Q最大长度属性；有实际长度tensor时忽略数值。</td>
      <td>GE默认-1；数值忽略，不参与几何及计算。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maxKvSeqlen（int64_t）</td>
      <td>输入</td>
      <td>保留的KV最大长度属性；有实际长度tensor时忽略数值。</td>
      <td>GE默认-1；数值忽略，不参与几何及计算。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">layoutSparsePattern（int64_t）</td>
      <td>输入</td>
      <td>稀疏模式tensor的布局。</td>
      <td>GE默认4，布局见shape列。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">isInputIdxSorted（bool）</td>
      <td>输入</td>
      <td>输入索引的排序状态。</td>
      <td>GE默认true，表示有效前缀的非降序承诺。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">residualBlockMode（int64_t）</td>
      <td>输入</td>
      <td>不完整KV尾块的处理方式，对应公式中的R。</td>
      <td>GE默认0，使用显式列表，不自动补块。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">totalqUnionNum（int64_t）</td>
      <td>输入</td>
      <td>所有请求的并集组总数。</td>
      <td>真实几何G，由调用方已知的有效长度计算。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">maxLogicalBlocks（int64_t）</td>
      <td>输入</td>
      <td>所有请求的最大逻辑KV块数。</td>
      <td>真实几何Lmax，由调用方已知的有效长度计算。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">unionSparseIdx（aclTensor*）</td>
      <td>输出</td>
      <td>各组的升序去重KV块索引。</td>
      <td>升序去重结果；未使用位置填-1。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,G,U]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">unionSparseCount（aclTensor*）</td>
      <td>输出</td>
      <td>各组的实际并集块数。</td>
      <td>实际并集块数。</td>
      <td>INT32</td>
      <td>ND等公有格式</td>
      <td>[H,G]</td>
      <td>√</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">exactMask（aclTensor*）</td>
      <td>输出</td>
      <td>各并集块展开后的逐token查询位掩码，对应公式中的exactMask。</td>
      <td>bit i对应组内query i；未使用位置和缺失query位为0。</td>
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
      <td>sparseBlockIdx、sparseBlockCount、unionSparseIdx、unionSparseCount、exactMask、blockShape、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td style="white-space: nowrap">ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入或输出的数据类型、数据格式、shape不满足要求；输入参数取值不在支持范围内；前缀模式cuSqlenKv与seqUsedKv同时为空，或固定模式缺seqUsedQ/Kv；固定模式T不可被B整除（B=0时T/G须为0）；maskType不为0或1；输出shape不满足推导公式；输入或输出字节范围超出INT64表示范围。</td>
    </tr>
  </tbody>
  </table>

## aclnnUnionSparseGen

- **参数说明**：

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

- 仅支持blockShape=[1,128]、unionSize=8、maskType∈{0,1}、layoutSparsePattern=4、isInputIdxSorted=true、residualBlockMode=0；不开放窗口或Union消费mask模式。blockShape非空且恰有两个元素。
- 所有输入、输出Tensor为同一Device上的INT32公有格式；ACLNN支持非连续Tensor，内部转连续；不支持私有格式。K>0，维度非负，输入输出的维度及INT32字节范围均须能由INT64表示。
- sparseBlockIdx为[H,T,K]，sparseBlockCount为[H,T]。每行有效前缀非降序，允许重复。负ID及超过该请求有效KV逻辑域的ID忽略。合法显式块即使mask全零也保留，不隐式补尾。
- cuSqlenQOptional非空时为[B+1]，从0开始、非降序、末项为T；请求存储起点为cuQ[b]，Q容量为相邻差分。seqUsedQOptional非空时为[B]，其值须在对应Q容量内。
- cuSqlenQOptional为空时，seqUsedQOptional和seqUsedKvOptional均必传[B]；B>0时T须被B整除，槽位容量Sq=T/B，请求起点b×Sq，0≤seqUsedQ[b]≤Sq；不能用cumsum(seqUsedQ)定位。B=0时T=G=0。
- cuSqlenKvOptional非空时shape为[B+1]。前缀模式要求从0开始且非降序；seqUsedKvOptional非空时为[B]、非负且不超过对应KV容量。固定模式忽略cuKV内容，KV有效长度取seqUsedKv，不受Q槽位容量限制。
- 前缀模式cuKV与seqUsedKv不能同时为空。实际长度均为非负INT32；maxQSeqlen/maxKvSeqlen任意合法INT64数值均被忽略，不能替代实际长度输入。不额外限制KV_b≥Q_b。
- totalqUnionNum必须等于公式G且非负，maxLogicalBlocks必须等于Lmax且在[1,INT32_MAX]内；预分配的三个输出shape必须与公式一致，支持G=0空输出。调用方保证Device长度内容与几何一致；接口不回读Device长度进行校验。
- 容量由公式自动确定，不能静默截断。两种mask类型下并集和count相同；尾部越界token及padding mask均为0。位掩码采用INT32位模式；本轮W8仅使用低8位，不开放W32。
- 默认确定性实现。GE/Torch有属性默认值；ACLNN实参均须按C签名显式传入，四个Optional Tensor可传nullptr。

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

  // 2. 构造输入与输出：H=1，Q=2，KV=128，K=1，Y=128，W=8，G=1，Lmax=1，U=1。
  std::vector<int64_t> sparseShape = {1, 2, 1};
  std::vector<int64_t> countShape = {1, 2};
  std::vector<int64_t> lengthShape = {2};
  std::vector<int64_t> unionShape = {1, 1, 1};
  std::vector<int64_t> unionCountShape = {1, 1};
  std::vector<int64_t> maskShape = {1, 1, 128};
  std::vector<int32_t> sparseHostData = {0, 0};
  std::vector<int32_t> countHostData = {1, 1};
  std::vector<int32_t> cuQHostData = {0, 2};
  std::vector<int32_t> cuKvHostData = {0, 128};
  std::vector<int32_t> unionHostData(1, 0);
  std::vector<int32_t> unionCountHostData(1, 0);
  std::vector<int32_t> maskHostData(128, 0);

  void* sparseDeviceAddr = nullptr;
  void* countDeviceAddr = nullptr;
  void* cuQDeviceAddr = nullptr;
  void* cuKvDeviceAddr = nullptr;
  void* unionDeviceAddr = nullptr;
  void* unionCountDeviceAddr = nullptr;
  void* maskDeviceAddr = nullptr;
  aclTensor* sparseBlockIdx = nullptr;
  aclTensor* sparseBlockCount = nullptr;
  aclTensor* cuSqlenQ = nullptr;
  aclTensor* cuSqlenKv = nullptr;
  aclTensor* unionSparseIdx = nullptr;
  aclTensor* unionSparseCount = nullptr;
  aclTensor* exactMask = nullptr;

  ret = CreateAclTensor(sparseHostData, sparseShape, &sparseDeviceAddr, ACL_INT32, &sparseBlockIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(countHostData, countShape, &countDeviceAddr, ACL_INT32, &sparseBlockCount);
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

  // 3. 调用两段式接口；已有causal示例显式传maskType=1。
  const int64_t shapeValues[] = {1, 128};
  auto* blockShape = aclCreateIntArray(shapeValues, 2);
  CHECK_RET(blockShape != nullptr, return 1);
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnUnionSparseGenGetWorkspaceSize(
      sparseBlockIdx, sparseBlockCount, cuSqlenQ, cuSqlenKv, nullptr, nullptr,
      blockShape, 8, int64_t{1}, -1, -1, 4, true, 0, 1, 1,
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
  aclDestroyIntArray(blockShape);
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
  LOG_PRINT("exactMask first=%d, last=%d\n", maskHostData.front(), maskHostData.back());
  // 预期输出：unionSparseIdx=[0]，unionSparseCount=[1]，exactMask前127项为3，最后一项为2。

  // 5. 释放资源。
  aclDestroyTensor(sparseBlockIdx);
  aclDestroyTensor(sparseBlockCount);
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

固定槽位对等调用：输入为sparseBlockIdx[H,32,2]、sparseBlockCount[H,32]，两个请求各存16行；
Device长度seqUsedQ=[3,9]、seqUsedKv=[257,1024]，输出描述符分别为[H,3,8]、[H,3]、[H,3,1024]。
下面只列执行计划的差异，后续workspace分配及aclnnUnionSparseGen执行与上例相同。
调用方创建[1,128]的blockShape，并保持属性对象存活至第二阶段及stream执行完成。
其结果应与cuQ=[0,16,32]、cuKV=[0,257,1281]及相同seqUsed的前缀调用逐位一致。

```cpp
aclnnStatus BuildFixedSlotPlan(const aclTensor* sparseBlockIdx, const aclTensor* sparseBlockCount,
                              const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
                              const aclIntArray* blockShape, aclTensor* unionSparseIdx, aclTensor* unionSparseCount,
                              aclTensor* exactMask, uint64_t* workspaceSize, aclOpExecutor** executor)
{
  const auto status = aclnnUnionSparseGenGetWorkspaceSize(
      sparseBlockIdx, sparseBlockCount, nullptr, nullptr, seqUsedQ, seqUsedKv,
      blockShape, 8, int64_t{1}, -2, 1, 4, true, 0, 3, 8,
      unionSparseIdx, unionSparseCount, exactMask, workspaceSize, executor);
  return status;
}
```
