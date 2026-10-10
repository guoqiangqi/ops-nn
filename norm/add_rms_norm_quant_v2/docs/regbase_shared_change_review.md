# RegBase（Ascend 950）修复涉及共用代码的人工审核说明

本次功能修复只面向 RegBase，当前对应 Ascend 950。其他产品不新增参数限制，不主动修改独立实现。以下共用路径需要人工审核，代码隔离与兼容性检查不能替代人工确认。

## 需要人工审核的共用路径

### 1. V2 L0 输出形参与 launcher 属性

文件：[add_rms_norm_quant.cpp](../../add_rms_norm_quant/op_host/op_api/add_rms_norm_quant.cpp) 和 [声明头文件](../../add_rms_norm_quant/op_host/op_api/add_rms_norm_quant.h)。

调用方按 `xOut, resOut` 传入两个输出指针，原声明却把两个名字写反。修正名字后，RegBase 的 `output_res` 由实际是否请求 `resOut` 决定。指针参数类型及顺序没有变化，函数 ABI 不变；两个内部 Tensor 的分配、launcher 输出顺序和返回数组顺序保持原结构。

为防止改变其他产品的 launcher 属性，保留其原取值：

```cpp
bool outputRes = Ops::NN::AclnnUtil::IsRegbase() ? (resOut != nullptr) : (xOut != nullptr);
```

| 调用方提供的输出 | 原非 RegBase 属性 | 修改后非 RegBase 属性 | 修改后 RegBase 行为 |
|---|---:|---:|---|
| xOut，有；resOut，无 | true | true | output_res=false |
| xOut，有；resOut，有 | true | true | output_res=true |
| xOut，无；resOut，有 | false | false | Host 参数检查拒绝 |
| xOut，无；resOut，无 | false | false | Host 参数检查拒绝 |

表中的非 RegBase 属性描述 L0 入参到属性的映射，不表示其 ACLNN 接口接受全部组合。现有 Host 校验保持主线行为。

### 2. V2 Host 参数检查

文件：[aclnn_add_rms_norm_quant_v2.cpp](../op_host/op_api/aclnn_add_rms_norm_quant_v2.cpp)。

新增 `xOut` 非空检查只放在 `if (IsRegbase())` 内。非 RegBase 的校验函数和分支不增加条件；已有 res-only 及 beta/输出组合规则保持原实现。

### 3. 共用 Kernel 入口

文件：[V1 入口](../../add_rms_norm_quant/op_kernel/add_rms_norm_quant_apt.cpp)。

空 Tensor 早退位于既有 RegBase 架构条件内部，其他架构分支不改。V2 的空 Tensor 早退位于已有 RegBase 专用 `_apt.cpp`；其他产品使用的独立 Kernel 文件不改。除法修复仅位于 `arch35/` 实现。

### 4. 通用示例资源管理

文件：[ACLNN 示例](../../add_rms_norm_quant/examples/test_aclnn_add_rms_norm_quant.cpp) 及文档中的相同示例。

RAII 修复用于清理示例正常与提前返回路径中的 stream、Tensor 和设备内存，代码可以被不同产品的示例调用。它不进入算子动态库，不改变算子参数校验或数值算法，但会改变示例的资源释放路径，应由人工单独审核。未做其他产品上板及分配失败注入，不宣称该部分已经硬件全面验证。

## 已撤回的范围外修改

撤回 V1 `CheckDtypeValid` 中新增的“非 RegBase 输出必须为 INT8”校验。该文件恢复主线版本；不得因为后端支持范围或当前文档口径，额外收紧其他产品已有 API 校验。

主线已有的 dtype 修复继续继承，不重复搬入旧 PR 的实现，也不回退主线行为。

## 验证与人工审核边界

950 使用合法输出组合、缺失 xOut 的预期错误码、真实 tilingKey 和全量保存输入回归验证。共用接口使用现有 Host UT 的产品模拟检查兼容性；其他产品不开展独立实现整改，模拟测试不等于其他产品硬件验收。

- [ ] 人工确认：共用 L0 形参修正及非 RegBase 属性保持符合预期。
- [ ] 人工确认：新增 Host 校验仅对 RegBase 生效。
- [ ] 人工确认：共用入口架构隔离与示例资源释放路径可接受。

上述待审核项不会由 AI 自行标为完成。
