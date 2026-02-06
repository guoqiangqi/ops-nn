# aclnnPromptFlashAttentionBatchInvariant

[📄 查看��](https://gitcode.com/cann/ops-transformer/tree/master/attention/prompt_flash_attention_batch_invariant)

## 产�支�情况

|产�      | 是�支� |
|:----------------------------|:-----------:|
|<term>昇腾910_95 AI处�器</term>|      √     |
|<term>Atlas A3 训练系列产�/Atlas A3 ��系列产�</term>|      ×     |
|<term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>|      √     |
|<term>Atlas 200I/500 A2 ��产�</term>|      ×     |
|<term>Atlas ��系列加速�产�</term>|      √    |
|<term>Atlas 训练系列产�</term>|      ×     |
|<term>Atlas 200/300/500 ��产�</term>|      ×     |

## 功能说�

- 算�功能：全���场景的FlashAttention算�。

- 计算公�：

    self-attention（自注�力）利用输入样本自身的关系�建了一�注�力模�。其��是�设有一个长度为$n$的输入样本�列$x$，$x$的�个元素都是一个$d$维��，�以将�个$d$维��看作一个token embedding，将这样一��列�过3个��矩阵��得到3个维度为$n*d$的矩阵。

    self-attention的计算公�一般定义如下，其中$Q�K�V$为输入样本的���性元素，是输入样本�过空间��得到，且�以统一到一个特�空间中。公��算��称中的"Attention"为"self-attention"的简写。
    $$
     Attention(Q,K,V)=Score(Q,K)V
    $$

    本算�中Score函数采用Softmax函数，self-attention计算公�为：

    $$
    Attention(Q,K,V)=Softmax(\frac{QK^T}{\sqrt{d}})V
    $$

    其中：$Q$和$K^T$的乘积代表输入$x$的注�力，为��该值�得过大，通常除以$d$的开根�进行缩放，并对�行进行softmax归一化，�$V$相乘�得到一个n\*d的矩阵。



## 函数��

算�执行��为[两段���](../../../docs/zh/context/两段���.md)，必须先调用“aclnnPromptFlashAttentionBatchInvariantGetWorkspaceSize�����计算所需workspace大�以�包�了算�计算�程的执行器，�调用“aclnnPromptFlashAttentionBatchInvariant���执行计算。

```cpp
aclnnStatus aclnnPromptFlashAttentionBatchInvariantGetWorkspaceSize(
    const aclTensor   *query,
    const aclTensor   *key,
    const aclTensor   *value,
    const aclTensor   *pseShift,
    const aclTensor   *attenMask,
    const aclIntArray *actualSeqLengths,
    int64_t            numHeads,
    double             scaleValue,
    int64_t            preTokens,
    int64_t            nextTokens,
    char             *inputLayout,
    int64_t           numKeyValueHeads,
    const aclTensor  *attentionOut,
    uint64_t         *workspaceSize,
    aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnPromptFlashAttentionBatchInvariant(
    void              *workspace,
    uint64_t           workspaceSize,
    aclOpExecutor     *executor,
    const aclrtStream  stream)
```

## aclnnPromptFlashAttentionBatchInvariantGetWorkspaceSize

- **�数说�**
  
  <div style="overflow-x: auto;">
   <table style="undefined;table-layout: fixed; width: 1567px"><colgroup> 
   <col style="width: 170px"> 
   <col style="width: 120px"> 
   <col style="width: 300px"> 
   <col style="width: 330px"> 
   <col style="width: 212px"> 
   <col style="width: 100px">  
   <col style="width: 190px">  
   <col style="width: 145px">  
   </colgroup>
  <thead>
  <tr>
    <th>�数�</th>
    <th>输入/输出</th>
    <th>�述</th>
    <th>使用说�</th>
    <th>数�类�</th>
    <th>数�格�</th>
    <th>维度(shape)</th>
    <th>��续tensor</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>query</td>
    <td>输入</td>
    <td>公�中的输入Q。</td>
    <td>���key�value的数�类�一致。</td>
    <td>FLOAT16�BFLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>×</td>
  </tr>
  <tr>
    <td>key</td>
    <td>输入</td>
    <td>公�中的输入K。</td>
    <td>���query�value的数�类�一致。</td>
    <td>FLOAT16�BFLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>×</td>
  </tr>
  <tr>
    <td>value</td>
    <td>输入</td>
    <td>公�中的输入V。</td>
    <td>���query�key的数�类�一致。</td>
    <td>FLOAT16�BFLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>×</td>
  </tr>
  <tr>
    <td>pseShift</td>
    <td>输入</td>
    <td>�置编�</td>
    <td>预留�数，暂未使用，目�该�数会被强制设置为nullptr。</td>
    <td>FLOAT16�BFLOAT16</td>
    <td>ND</td>
    <td>4</td>
    <td>×</td>
  </tr>
  <tr>
    <td>attenMask</td>
    <td>输入</td>
    <td>mask矩阵</td>
    <td><ul><li>�使用该功能�传入nullptr。</li></ul>
        <ul><li>综�约�请�<a href="#约�说�">约�说�</a>。</li></ul></td>
    <td>BOOL�INT8�UINT8</td>
    <td>ND</td>
    <td>2-4</td>
    <td>×</td>
  </tr>
  <tr>
    <td>actualSeqLengths</td>
    <td>输入</td>
    <td>��Batch中query的有效�列长度。</td>
    <td><ul><li>�指定�列长度�传入nullptr。</li></ul>
        <ul><li>综�约�请�<a href="#约�说�">约�说�</a>。</li></ul></td>
    <td>INT64</td>
    <td>ND</td>
    <td>1</td>
    <td>-</td>
  </tr>
  <tr>
    <td>numHeads</td>
    <td>输入</td>
    <td>query的head个数。</td>
    <td>�制：在BNSD/NSD场景下，需��shape中的query的N轴shape值相�。</td>
    <td>INT64</td>
    <td>ND</td>
    <td>1</td>
    <td>-</td>
  </tr>
  <tr>
    <td>scaleValue</td>
    <td>输入</td>
    <td>公�中d开根�的倒数。</td>
    <td><ul><li>数�类��query的数�类�需满足数�类��导规则。 </li></ul>
        <ul><li>用户�特�指定时建议传入1.0。 </li></ul></td>
    <td>DOUBLE</td>
    <td>-</td>
    <td>1</td>
    <td>-</td>
  </tr>
  <tr>
    <td>preTokens</td>
    <td>输入</td>
    <td>表示attention需�和�几个Token计算关�。</td>
    <td><ul><li>�特�指定时建议传入2147483647。</li></ul>
      	<ul><li>支�负数。</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>1</td>
    <td>-</td>
  </tr>
  <tr>
    <td>nextTokens</td>
    <td>输入</td>
    <td>表示attention需�和�几个Token计算关�。</td>
    <td><ul><li>�特�指定时建议传入0。</li></ul>
      	<ul><li>支�负数。</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>1</td>
    <td>-</td>
  </tr>
  <tr>
    <td>inputLayout</td>
    <td>输入</td>
    <td>标识输入query�key�value的数��布格�。</td>
    <td><ul><li>�特�指定时建议传入"BSH"。</li></ul>
        <ul><li>综�约�请�<a href="#约�说�">约�说�</a></li></ul></td>
    <td>CHAR</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>numKeyValueHeads</td>
    <td>输入</td>
    <td>key�value中head个数。</td>
    <td><ul><li>用户�特�指定时建议传入0，表示key/value和query的head个数相等。</li></ul>
        <ul><li>综�约�请�<a href="#约�说�">约�说�</a></li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>attentionOut</td>
    <td>输出</td>
    <td>公�中的输出。</td>
    <td>-</td>
    <td>FLOAT16�BFLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>-</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td>输出</td>
    <td>返�用户需�在Device侧申请的workspace大�。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>1</td>
    <td>-</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>输出</td>
    <td>返�op执行器，包�了算�计算�程。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>1</td>
    <td>-</td>
  </tr>
  </tbody></table>
  </div>


- **返�值**

  返�aclnnStatus状��，具体��[aclnn返��](../../../docs/zh/context/aclnn返��.md)。
  
  第一段��完�入�校验，若出�以下错误�，则对应�因为：

    <div style="overflow-x: auto;">
    <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <table><thead>
    <tr>
        <th>返�值</th>
        <th>错误�</th>
        <th>�述</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>如�传入�数是必选输入，输出或者必选�性，且是空指针，则返�161001。</td>
    </tr>
    <tr>
        <td>ACLNN_ERR_PARAM_INVALID</td>
        <td>161002</td>
        <td>query�key�value�pseShift�attenMask�attentionOut的数�类�和数�格��在支�的范围内。</td>
    </tr>
    <tr>
        <td>ACLNN_ERR_RUNTIME_ERROR</td>
        <td>361001</td>
        <td>API内存调用npu runtime的��异常。</td>
    </tr>
    </tbody>
    </table>
    </div>

## aclnnPromptFlashAttentionBatchInvariant

- **�数说�**
    <div style="overflow-x: auto;">
    <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 650px">
    </colgroup>
    <table><thead>
    <tr>
        <th>�数�</th>
        <th>输入/输出</th>
        <th>�述</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>workspace</td>
        <td>输入</td>
        <td>在Device侧申请的workspace内存地�。</td>
    </tr>
    <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在Device侧申请的workspace大�，由第一段��aclnnPromptFlashAttentionBatchInvariantV3GetWorkspaceSize��。</td>
    </tr>
    <tr>
        <td>executor</td>
        <td>输入</td>
        <td>op执行器，包�了算�计算�程。</td>
    </tr>
    <tr>
        <td>stream</td>
        <td>输入</td>
        <td>指定执行任务的Stream。</td>
    </tr>
    </tbody>
    </table>
    </div>
    
-   **返�值**

    返�aclnnStatus状��，具体��[aclnn返��](../../../docs/zh/context/aclnn返��.md)。

## 约�说�

- 确定性计算：
  - aclnnPromptFlashAttentionBatchInvariant默认确定性��。
- 该���PyTorch��使用时，需���CANN相关包�PyTorch相关包的版本匹�。
- 入�为空的处�：算�内部需�判断�数query是�为空，如�是空则直�返�。�数query�为空Tensor，�数key�value为空tensor(�S2为0)，则attentionOut填充为全零。attentionOut为空Tensor时，AscendCLNN框�会处�。其余在上述�数说�中标注了“�传入nullptr�的入�为空指针时，�进行处�。
- query�key�value数��布格�支��多�维度解读，其中B（Batch）表示输入样本批�大��S（Seq-Length）表示输入样本�列长度�H（Head-Size）表示��层的大��N（Head-Num）表示多头数�D（Head-Dim）表示��层最�的�元尺寸，且满足D=H/N。

- query，key，value输入，功能使用�制如下：

  - 输入shape�制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：

      - 支�B轴��等�65536(64k)，输入类�包�INT8时D轴�32对�或输入类�为FLOAT16或BFLOAT16时D轴�16对�时，B轴仅支�到128。

      - 支�N轴��等�256。

      - S支���等�20971520（20M）。部分长�列场景下，如�计算�过大�能会导致pfa算�执行超时（aicore error类�报错，errorStr为:timeout or trap error），此场景下建议�S切分处�，注：这里计算�会�B�S�N�D等的影�，值越大计算�越大。典�的会超时的长�列（�B�S�N�D的乘积较大）场景包括但���：
        <table style="undefined;table-layout: fixed; width: 600px"><colgroup>
        <col style="width: 100px">
        <col style="width: 100px">
        <col style="width: 200px">
        <col style="width: 100px">
        <col style="width: 100px">
        <col style="width: 200px">
        </colgroup><thead>
        <tr>
        <th>B</th>
        <th>Q_N</th>
        <th>Q_S</th>
        <th>D</th>
        <th>KV_N</th>
        <th>KV_S</th>
        </tr></thead>
        <tbody>
        <tr>
        <td>1</td>
        <td>20</td>
        <td>2097152</td>
        <td>256</td>
        <td>1</td>
        <td>2097152</td>
        </tr>
        <tr>
        <td>1</td>
        <td>2</td>
        <td>20971520</td>
        <td>256</td>
        <td>2</td>
        <td>20971520</td>
        </tr>
        <tr>
        <td>20</td>
        <td>1</td>
        <td>2097152</td>
        <td>256</td>
        <td>1</td>
        <td>2097152</td>
        </tr>
        <tr>
        <td>1</td>
        <td>10</td>
        <td>2097152</td>
        <td>512</td>
        <td>1</td>
        <td>2097152</td>
        </tr>
        </tbody>
        </table>
      - 支�D轴��等�512。inputLayout为BSH或者BSND时，�求N*D��65535。
    - Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件： TND场景下query，key，value输入的综��制：
        - T��等�65536;
        - N等�8/16/32/64/128，且Q_N�K_N�V_N相等;
        - Q_D�K_D等�192，V_D等�128/192;
        - 数�类�仅支�BFLOAT16;
        - sparse模�仅支�sparse=0且�传mask，或sparse=3且传入mask；
        - 当sparse=3时，�求�个batch�独的actualSeqLengths < actualSeqLengthsKv。
    - Atlas ��系列加速�产�：
        - 支�B轴��等�128；
        - 支�N轴��等�256；
        - 支�S轴��等�65535(64k), Q_S或KV_S�128对�，Q_S和KV_S�等长的场景�支��置atten_mask；
        - 支�D轴��等�512。
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�FLOAT16�BFLOAT16。
    - Atlas ��系列加速�产�：数�类�仅支�FLOAT16。
- pseShift功能使用�制如下：
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�FLOAT16�BFLOAT16。
    - Atlas ��系列加速�产�：仅支�nullptr。
- attenMask功能使用�制如下：
  - 输入shape�制：通常建议shape输入Q_S, KV_S; B, Q_S, KV_S; 1, Q_S, KV_S; B, 1, Q_S, KV_S; 1, 1, Q_S, KV_S，其中Q_S为query的shape中的S，KV_S为key和value的shape中的S。
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�BOOL�INT8�UINT8。
    - Atlas ��系列加速�产�：仅支�BOOL。
  - 其他�制：对�attenMask的KV_S为�32对�的场景，建议padding到32对���高性能，多余部分填充�1。
- actualSeqLengths输入，功能使用�制如下：
  - 输入值域�制：该入�中�个batch中的有效Sequence Length应该�大�query中对应batch的Sequence Length。
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�INT64。
    - Atlas ��系列加速�产�：数�类�支�INT64。
- preTokens输入，功能使用�制如下：
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�INT64。
    - Atlas ��系列加速�产�：仅支��值2147483647。
- nextTokens输入，功能使用�制如下：
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�INT64。
    - Atlas ��系列加速�产�：仅支��值0和2147483647。
- inputLayout输入，功能使用�制如下：
  - 输入数�类��制：
    - 当�支�BSH�BSND�BNSD�BNSD_BSND（输入为BNSD时，输出格�为BSND）。用户�特�指定时建议传入"BSH"。
- numKeyValueHeads输入，功能使用�制如下：
  - 输入�性�制：需�满足numHeads整除numKeyValueHeads，numHeads�numKeyValueHeads的比值�能大�64，且在BSND�BNSD�BNSD_BSND场景下，需��shape中的key/value的N轴shape值相�，�则报错。
  - 输入数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�INT64。
    - Atlas ��系列加速�产�：仅支��值0。
- attentionOut输出，功能使用�制如下：
  - shape�制：当inputLayout为BNSD_BSND时，输入query的shape是BNSD，输出shape为BSND；其余情况该入�的shape需��入�query的shape��一致。
  - 数�类��制：
    - <term>Atlas A2 训练系列产�/Atlas 800I A2 ��产�/A200I A2 Box 异�组件</term>�<term>昇腾910_95 AI处�器</term>：数�类�支�FLOAT16�BFLOAT16。
    - Atlas ��系列加速�产�：仅支�FLOAT16。

## 调用示例

示例代�如下，仅供�考，具体编译和执行过程请�考[编译��行样例](../../../docs/zh/context/编译��行样例.md)。

```c++
#include <iostream>
#include <vector>
#include <math.h>
#include <cstring>
#include "acl/acl.h"
#include "aclnn/opdev/fp16_t.h"
#include "aclnnop/aclnn_prompt_flash_attention_batch_invariant.h"

using namespace std;

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
      shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，资��始化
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
                  aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数�拷�到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算�续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
      strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor��创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream�始化，�考AscendCL对外��列表
  // 根�自己的�际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. �造输入�输出，需�根�API的��自定义�造
  int32_t batchSize = 1;
  int32_t numHeads = 2;
  int32_t sequenceLengthQ = 1;
  int32_t headDims = 16;
  int32_t keyNumHeads = 2;
  int32_t sequenceLengthKV = 16;
  std::vector<int64_t> queryShape = {batchSize, numHeads, sequenceLengthQ, headDims}; // BNSD
  std::vector<int64_t> keyShape = {batchSize, keyNumHeads, sequenceLengthKV, headDims}; // BNSD
  std::vector<int64_t> valueShape = {batchSize, keyNumHeads, sequenceLengthKV, headDims}; // BNSD
  std::vector<int64_t> attenShape = {batchSize, 1, 1, sequenceLengthKV}; // B11S
  std::vector<int64_t> outShape = {batchSize, numHeads, sequenceLengthQ, headDims}; // BNSD
  void *queryDeviceAddr = nullptr;
  void *keyDeviceAddr = nullptr;
  void *valueDeviceAddr = nullptr;
  void *attenDeviceAddr = nullptr;
  void *outDeviceAddr = nullptr;
  aclTensor *queryTensor = nullptr;
  aclTensor *keyTensor = nullptr;
  aclTensor *valueTensor = nullptr;
  aclTensor *attenTensor = nullptr;
  aclTensor *outTensor = nullptr;
  std::vector<float> queryHostData(batchSize * numHeads * sequenceLengthQ * headDims, 1.0f);
  std::vector<float> keyHostData(batchSize * keyNumHeads * sequenceLengthKV * headDims, 1.0f);
  std::vector<float> valueHostData(batchSize * keyNumHeads * sequenceLengthKV * headDims, 1.0f);
  std::vector<int8_t> attenHostData(batchSize * sequenceLengthKV, 0);
  std::vector<float> outHostData(batchSize * numHeads * sequenceLengthQ * headDims, 1.0f);

  // 创建query aclTensor
  ret = CreateAclTensor(queryHostData, queryShape, &queryDeviceAddr, aclDataType::ACL_FLOAT16, &queryTensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建key aclTensor
  ret = CreateAclTensor(keyHostData, keyShape, &keyDeviceAddr, aclDataType::ACL_FLOAT16, &keyTensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建value aclTensor
  ret = CreateAclTensor(valueHostData, valueShape, &valueDeviceAddr, aclDataType::ACL_FLOAT16, &valueTensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建atten aclTensor
  ret = CreateAclTensor(attenHostData, attenShape, &attenDeviceAddr, aclDataType::ACL_BOOL, &attenTensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &outTensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  std::vector<int64_t> actualSeqlenVector = {sequenceLengthKV};
  auto actualSeqLengths = aclCreateIntArray(actualSeqlenVector.data(), actualSeqlenVector.size());

  int64_t numKeyValueHeads = numHeads;
  double scaleValue = 1 / sqrt(headDims); // 1/sqrt(d)
  int64_t preTokens = 65535;
  int64_t nextTokens = 65535;
  string sLayerOut = "BNSD";
  char layerOut[sLayerOut.length()];
  strcpy(layerOut, sLayerOut.c_str());
  // 3. 调用CANN算�库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用第一段��
  ret = aclnnPromptFlashAttentionBatchInvariantGetWorkspaceSize(queryTensor, keyTensor, valueTensor, nullptr, nullptr, nullptr, numHeads, scaleValue, 
                                                  preTokens, nextTokens, layerOut, numKeyValueHeads, outTensor, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnPromptFlashAttentionBatchInvariantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根�第一段��计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用第二段��
  ret = aclnnPromptFlashAttentionBatchInvariant(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnPromptFlashAttentionBatchInvariant failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）�步等待任务执行结�
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. ��输出的值，将device侧内存上的结�拷�至host侧，需�根�具体API的��定义修改
  auto size = GetShapeSize(outShape);
  std::vector<op::fp16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
      std::cout << "index: " << i << ": " << static_cast<float>(resultData[i]) << std::endl;
  }

  // 6. 释放资�
  aclDestroyTensor(queryTensor);
  aclDestroyTensor(keyTensor);
  aclDestroyTensor(valueTensor);
  aclDestroyTensor(attenTensor);
  aclDestroyTensor(outTensor);
  aclDestroyIntArray(actualSeqLengths);
  aclrtFree(queryDeviceAddr);
  aclrtFree(keyDeviceAddr);
  aclrtFree(valueDeviceAddr);
  aclrtFree(attenDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```