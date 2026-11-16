# aclnnUnionSparseGen

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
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

- 接口功能：生成稀疏注意力所需的升序KV（Key/Value，键和值）块并集、并集块数和逐KV位置的查询位掩码，不执行注意力计算。

- 计算流程与公式：

设输入块索引为$X$、逐行有效块数为$N$，输出并集索引、并集块数和位掩码依次为$D$、$C$、$M$。$H$为稀疏头数，$T$为查询存储行数，$K$为每行块索引容量，$B$为请求数；$W$为每组查询数，$Y$为KV块大小，$m$为掩码类型。所有块编号和KV位置均相对于所在请求。

请求$b$的有效查询长度、有效KV长度分别记为$Q_b$、$V_b$，查询存储起点记为$A_b$。有效长度优先取已提供的实际长度，否则取对应前缀和的相邻差分。没有查询前缀和时，$A_b=b\times\mathrm{maxQ}$，其中$\mathrm{maxQ}$为等宽查询槽位的宽度。

各请求独立分组，不跨请求合并。组数、最大逻辑块数和静态输出容量为：

$$
\begin{aligned}
G_b&=\left\lceil\frac{Q_b}{W}\right\rceil,\\
G&=\sum_{b=0}^{B-1}G_b,\\
L_{\max}&=\max\left(\{1\}\cup\left\{\left\lceil\frac{V_b}{Y}\right\rceil:0\le b<B\right\}\right),\\
U&=\min(WK,L_{\max}).
\end{aligned}
$$

请求$b$的第$j$组（$0\le j<G_b$）包含$n=\min(W,Q_b-jW)$个有效查询。组内第$i$个查询的位置及输出组号为：

$$
\begin{aligned}
q_i&=jW+i,\qquad r_i=A_b+q_i,\qquad 0\le i<n,\\
g&=\sum_{a=0}^{b-1}G_a+j.
\end{aligned}
$$

先按有效块数读取各行前缀，忽略超出该请求有效KV范围的块编号，得到选中块集合：

$$
\begin{aligned}
c_i&=\min\bigl(K,\max(0,N[h,r_i])\bigr),\\
S_i&=\left\{X[h,r_i,k]:0\le k<c_i,\ 0\le X[h,r_i,k]<\left\lceil\frac{V_b}{Y}\right\rceil\right\}.
\end{aligned}
$$

再取升序去重并集。设实际并集块数为$c$，第$r$个输出块为$d_r$：

$$
\begin{aligned}
(d_0,\ldots,d_{c-1})&=\operatorname{sort}\left(\bigcup_{i=0}^{n-1}S_i\right),\\
C[h,g]&=c,\\
D[h,g,r]&=d_r\qquad(0\le r<c).
\end{aligned}
$$

最后把每个块展开为$Y$个KV位置。令$p=Yd_r+t$，$0\le t<Y$；$\mathbf{1}[\cdot]$表示条件成立取1，否则取0。位掩码的第$i$位记录组内查询$i$是否选择且可见该位置：

$$
\chi_m(i,p)=
\begin{cases}
1,&m=0,\\
\mathbf{1}[p<V_b-Q_b+q_i+1],&m=1,
\end{cases}
$$

$$
M[h,g,Yr+t]=\sum_{i=0}^{n-1}2^i\,
\mathbf{1}[d_r\in S_i]\,
\mathbf{1}[0\le p<V_b]\,
\chi_m(i,p).
$$

$m=0$为非因果模式，仍保留各查询的选择关系与有效KV边界；$m=1$进一步应用右下对齐因果约束。两种模式的块并集和块数相同，合法选中块即使掩码全为0也保留。$D$未使用的位置填-1，$M$未使用的位置和越界KV位置填0。

输出shape依次为$[H,G,U]$、$[H,G]$、$[H,G,UY]$。例如有效查询长度为3，三个查询选择`[0,2]`、`[0]`、`[1,2]`，有效KV长度为259，则并集为`[0,1,2]`，三个块的查询归属位依次为3、4、5。块2只有前三个位置有效：非因果掩码为`[5,5,5]`，因果掩码为`[5,4,4]`，其余位置为0。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnUnionSparseGenGetWorkspaceSize”获取所需workspace大小及包含计算流程的执行器，再调用“aclnnUnionSparseGen”执行计算。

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
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnUnionSparseGen(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnUnionSparseGenGetWorkspaceSize

- **参数说明**

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
|---|---|---|---|---|---|---|---|
| sparseBlockIdx（const aclTensor*） | 输入 | 每个查询选择的逻辑KV块索引，对应$X$。 | shape为[H,T,K]，支持空Tensor。 | INT32 | ND | 3 | √ |
| sparseBlockCount（const aclTensor*） | 输入 | 逐行有效前缀长度，对应$N$。 | shape为[H,T]，支持空Tensor；计算时将有效块数限制在[0,K]内。 | INT32 | ND | 2 | √ |
| cuSqlenQOptional（const aclTensor*） | 可选输入 | 查询存储前缀和，决定$A_b$；未提供seqUsedQOptional时，其差分决定$Q_b$。 | shape为[B+1]；传nullptr时使用等宽槽位，组合要求见约束说明。 | INT64 | ND | 1 | √ |
| cuSqlenKvOptional（const aclTensor*） | 可选输入 | KV存储前缀和，未提供seqUsedKvOptional时，其差分决定$V_b$。 | shape为[B+1]；传nullptr时必须提供seqUsedKvOptional。 | INT64 | ND | 1 | √ |
| seqUsedQOptional（const aclTensor*） | 可选输入 | 各请求实际查询长度，对应$Q_b$，优先于查询前缀和差分。 | shape为[B]，支持空Tensor；传nullptr时使用查询前缀和差分。 | INT32 | ND | 1 | √ |
| seqUsedKvOptional（const aclTensor*） | 可选输入 | 各请求实际KV长度，对应$V_b$，优先于KV前缀和差分。 | shape为[B]，支持空Tensor；传nullptr时使用KV前缀和差分。 | INT32 | ND | 1 | √ |
| blockShape（const aclIntArray*） | 输入 | 查询/KV块大小；第二个元素对应$Y$。 | 必须为[1,128]，不能为nullptr。 | INT64 | - | - | - |
| unionSize（int64_t） | 输入 | 每组查询数，对应$W$。 | 仅支持8。 | - | - | - | - |
| maskType（int64_t） | 输入 | 掩码模式，对应$m$及$\chi_m$。 | 支持0（非因果）和1（右下对齐因果）。 | - | - | - | - |
| maxQSeqlen（int64_t） | 输入 | 查询有效长度上界；无查询前缀和时还对应槽宽$\mathrm{maxQ}$。 | 取值不小于-1；正值限制$Q_b$，固定槽位要求见约束说明。 | - | - | - | - |
| maxKvSeqlen（int64_t） | 输入 | 兼容属性，不参与$V_b$及掩码计算。 | 取值不小于-1，不替代或限制实际KV长度。 | - | - | - | - |
| layoutSparsePattern（int64_t） | 输入 | 稀疏模式布局，表示输入采用[H,T,K]布局。 | 仅支持4。 | - | - | - | - |
| isInputIdxSorted（bool） | 输入 | 对$X$各行有效前缀的排序承诺。 | 仅支持true，表示非降序。 | - | - | - | - |
| residualBlockMode（int64_t） | 输入 | 选中块集合$S_i$的来源模式。 | 仅支持0，表示仅处理显式输入块，不自动补尾块。 | - | - | - | - |
| totalqUnionNum（int64_t） | 输入 | 准确的输出组数，对应$G$。 | 必须等于有效查询长度推导出的非负组数，允许为0。 | - | - | - | - |
| maxLogicalBlocks（int64_t） | 输入 | 准确的最大逻辑块数，对应$L_{\max}$，用于推导$U$。 | 必须等于有效KV长度推导出的值，范围为[1,INT32_MAX]。 | - | - | - | - |
| unionSparseIdx（aclTensor*） | 输出 | 升序去重并集，对应$D$。 | 预分配shape为[H,G,U]，支持空Tensor，补齐值为-1。 | INT32 | ND | 3 | √ |
| unionSparseCount（aclTensor*） | 输出 | 每个输出组的实际并集块数，对应$C$。 | 预分配shape为[H,G]，支持空Tensor。 | INT32 | ND | 2 | √ |
| exactMask（aclTensor*） | 输出 | 逐KV位置的查询位掩码，对应$M$。 | 预分配shape为[H,G,UY]，支持空Tensor；第$i$位对应组内查询$i$。 | INT32 | ND | 3 | √ |
| workspaceSize（uint64_t*） | 输出 | 返回计算需要的设备工作空间字节数，不参与公式。 | 由第一段接口返回。 | - | - | - | - |
| executor（aclOpExecutor**） | 输出 | 返回包含计算流程的执行器，不参与公式。 | 由第一段接口返回，供第二段接口使用。 | - | - | - | - |

- **返回值**

aclnnStatus：返回状态码，参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。第一段接口检查参数描述和属性，可能返回以下错误：

| 返回值 | 错误码 | 描述 |
|---|---|---|
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 必选输入、输出、blockShape、workspaceSize或executor为空指针。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | 数据类型、格式、维度、属性、长度组合、输出shape或地址范围不符合约束。 |

## aclnnUnionSparseGen

- **参数说明**

| 参数名 | 输入/输出 | 描述 |
|---|---|---|
| workspace（void*） | 输入 | 设备工作空间地址，大小按第一段接口返回的workspaceSize申请。 |
| workspaceSize（uint64_t） | 输入 | 第一段接口返回的设备工作空间字节数。 |
| executor（aclOpExecutor*） | 输入 | 第一段接口返回的执行器。 |
| stream（aclrtStream） | 输入 | 执行计算的流。 |

- **返回值**

aclnnStatus：返回状态码，参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 仅支持blockShape=[1,128]、unionSize=8、maskType为0或1、layoutSparsePattern=4、isInputIdxSorted=true、residualBlockMode=0。各属性均按C函数签名显式传入。
- 所有Tensor位于同一设备，采用ND格式。块索引、块数及输出为INT32；前缀和为INT64；实际长度为INT32。H>0、K>0，维度非负；元素个数、字节数及访问地址范围必须能由INT64表示。
- 输入支持非连续Tensor；输出支持各元素存储位置不重叠的非连续Tensor。调用方需提供正确的stride、storageOffset和足够的底层存储，算子按输出视图回写。
- sparseBlockIdx和sparseBlockCount分别为[H,T,K]和[H,T]。每行有效前缀非降序，允许重复。块编号相对于请求自身的KV起点；负编号及超过有效KV范围的编号忽略。
- cuSqlenQOptional非空时为[B+1]，从0开始、非降序、末项为T，查询存储起点为其第b项；seqUsedQOptional非空时为[B]，各值在对应前缀和差分范围内。
- cuSqlenQOptional为空时，必须提供seqUsedQOptional和正数maxQSeqlen，且maxQSeqlen不大于INT32_MAX。T=B×maxQSeqlen，请求b从b×maxQSeqlen开始；实际查询长度在[0,maxQSeqlen]内。B=0时T=G=0。
- KV与查询独立解析：cuSqlenKvOptional非空时为[B+1]，从0开始且非降序，实际KV长度不得超过对应差分；为空时必须提供非负的seqUsedKvOptional[B]。各长度Tensor必须对应同一批请求。
- maxQSeqlen和maxKvSeqlen均不小于-1；正数maxQSeqlen约束实际查询长度。maxKvSeqlen不替代或限制实际KV长度，也不要求有效KV长度大于或等于有效查询长度。
- totalqUnionNum、maxLogicalBlocks及三个预分配输出的shape必须与公式一致。调用方保证设备长度值合法且与传入几何一致；接口不回读设备长度来校验这些值。
- 两种掩码模式都保留合法选中块，并集与块数不因掩码类型改变；KV尾块的越界位置、缺失查询位和输出补齐区域均为0。

## 确定性计算

默认支持确定性计算。

## 调用示例

示例代码如下，编译和执行过程参见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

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

int main(int argc, char**) {
  // 无参数时按cu前缀定位；传任意参数（例如 ./example fixed）时运行固定槽位调用。
  const bool fixedSlots = argc > 1;
  // 1. device/stream初始化。
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出：H=1，Q=2，KV=128，K=1，Y=128，W=8，G=1，Lmax=1，U=1。
  std::vector<int64_t> sparseShape = {1, 2, 1};
  std::vector<int64_t> countShape = {1, 2};
  std::vector<int64_t> lengthShape = {2};
  std::vector<int64_t> usedShape = {1};
  std::vector<int64_t> unionShape = {1, 1, 1};
  std::vector<int64_t> unionCountShape = {1, 1};
  std::vector<int64_t> maskShape = {1, 1, 128};
  std::vector<int32_t> sparseHostData = {0, 0};
  std::vector<int32_t> countHostData = {1, 1};
  std::vector<int64_t> cuQHostData = {0, 2};
  std::vector<int64_t> cuKvHostData = {0, 128};
  std::vector<int32_t> seqQHostData = {2};
  std::vector<int32_t> seqKvHostData = {128};
  std::vector<int32_t> unionHostData(1, 0);
  std::vector<int32_t> unionCountHostData(1, 0);
  std::vector<int32_t> maskHostData(128, 0);

  void* sparseDeviceAddr = nullptr;
  void* countDeviceAddr = nullptr;
  void* cuQDeviceAddr = nullptr;
  void* cuKvDeviceAddr = nullptr;
  void* seqQDeviceAddr = nullptr;
  void* seqKvDeviceAddr = nullptr;
  void* unionDeviceAddr = nullptr;
  void* unionCountDeviceAddr = nullptr;
  void* maskDeviceAddr = nullptr;
  aclTensor* sparseBlockIdx = nullptr;
  aclTensor* sparseBlockCount = nullptr;
  aclTensor* cuSqlenQ = nullptr;
  aclTensor* cuSqlenKv = nullptr;
  aclTensor* seqUsedQ = nullptr;
  aclTensor* seqUsedKv = nullptr;
  aclTensor* unionSparseIdx = nullptr;
  aclTensor* unionSparseCount = nullptr;
  aclTensor* exactMask = nullptr;

  ret = CreateAclTensor(sparseHostData, sparseShape, &sparseDeviceAddr, ACL_INT32, &sparseBlockIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(countHostData, countShape, &countDeviceAddr, ACL_INT32, &sparseBlockCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuQHostData, lengthShape, &cuQDeviceAddr, ACL_INT64, &cuSqlenQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuKvHostData, lengthShape, &cuKvDeviceAddr, ACL_INT64, &cuSqlenKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(seqQHostData, usedShape, &seqQDeviceAddr, ACL_INT32, &seqUsedQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(seqKvHostData, usedShape, &seqKvDeviceAddr, ACL_INT32, &seqUsedKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(unionHostData, unionShape, &unionDeviceAddr, ACL_INT32, &unionSparseIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(unionCountHostData, unionCountShape, &unionCountDeviceAddr,
                        ACL_INT32, &unionSparseCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(maskHostData, maskShape, &maskDeviceAddr, ACL_INT32, &exactMask);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用两段式接口；maskType=1表示causal。
  // 固定槽位不传cuQ/cuKV，使用seqUsedQ/seqUsedKv，并指定Q槽宽maxQSeqlen=2。
  // 前缀模式和固定槽位模式的有效Q/KV相同，三个输出也相同。
  const int64_t shapeValues[] = {1, 128};
  auto* blockShape = aclCreateIntArray(shapeValues, 2);
  CHECK_RET(blockShape != nullptr, return 1);
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnUnionSparseGenGetWorkspaceSize(
      sparseBlockIdx, sparseBlockCount, fixedSlots ? nullptr : cuSqlenQ,
      fixedSlots ? nullptr : cuSqlenKv, seqUsedQ, seqUsedKv,
      blockShape, 8, int64_t{1}, fixedSlots ? 2 : -1, -1, 4, true, 0, 1, 1,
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

  bool correct = unionHostData[0] == 0 && unionCountHostData[0] == 1;
  for (size_t i = 0; i < maskHostData.size(); ++i) {
    correct = correct && maskHostData[i] == (i + 1 == maskHostData.size() ? 2 : 3);
  }

  // 5. 释放资源。
  aclDestroyTensor(sparseBlockIdx);
  aclDestroyTensor(sparseBlockCount);
  aclDestroyTensor(cuSqlenQ);
  aclDestroyTensor(cuSqlenKv);
  aclDestroyTensor(seqUsedQ);
  aclDestroyTensor(seqUsedKv);
  aclDestroyTensor(unionSparseIdx);
  aclDestroyTensor(unionSparseCount);
  aclDestroyTensor(exactMask);
  aclrtFree(sparseDeviceAddr);
  aclrtFree(countDeviceAddr);
  aclrtFree(cuQDeviceAddr);
  aclrtFree(cuKvDeviceAddr);
  aclrtFree(seqQDeviceAddr);
  aclrtFree(seqKvDeviceAddr);
  aclrtFree(unionDeviceAddr);
  aclrtFree(unionCountDeviceAddr);
  aclrtFree(maskDeviceAddr);
  if (workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return correct ? 0 : 1;
}
```

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/index/union_sparse_gen)。
