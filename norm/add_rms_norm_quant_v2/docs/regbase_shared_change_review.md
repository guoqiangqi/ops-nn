# RegBase（Ascend 950）修复涉及共用代码的人工审核说明

本次功能修复只面向 RegBase，当前对应 Ascend 950。其他产品不新增参数限制，不主动修改独立实现。以下共用路径需要人工审核，代码隔离与兼容性检查不能替代人工确认。

## 需要人工审核的共用路径

### 1. V2 L0 输出形参与 launcher 属性

文件：[add_rms_norm_quant.cpp](../../add_rms_norm_quant/op_host/op_api/add_rms_norm_quant.cpp) 和 [声明头文件](../../add_rms_norm_quant/op_host/op_api/add_rms_norm_quant.h)。

调用方按 `xOut, resOut` 传入两个输出指针，原声明却把两个名字写反。修正名字后，`output_res` 统一由实际是否请求 `resOut` 决定。指针参数类型及顺序没有变化，函数 ABI 不变；两个内部 Tensor 的分配、launcher 输出顺序和返回数组顺序保持原结构。

```cpp
bool outputRes = (resOut != nullptr);
```

| 调用方提供的输出 | 原非 RegBase 属性 | 修改后属性 | RegBase ACLNN 行为 |
|---|---:|---:|---|
| xOut，有；resOut，无 | true | false | output_res=false |
| xOut，有；resOut，有 | true | true | output_res=true |
| xOut，无；resOut，有 | false | true | Host 参数检查拒绝 |
| xOut，无；resOut，无 | false | false | Host 参数检查拒绝 |

非 RegBase 的属性值会随此简化变化，因此不能声称逐值保持。兼容性依据是：共用 InferShape 不读取 `output_res`；[非 RegBase tiling](../../add_rms_norm_quant/op_host/add_rms_norm_quant_tiling.cpp) 按 `mode` 与可选输入生成 tilingKey，不读取此属性；[对应 Kernel 入口](../op_kernel/add_rms_norm_quant_v2.cpp) 按 tilingKey 选择输出；910B、910_93、310P 的 binary 配置对 `output_res` 不限定取值。其他产品仍支持归一化结果输出，只是通过 mode/tilingKey 控制。需要以属性切换后的 tiling、核数、workspace 及 Host 合同检查补充验证，结果记录在 PR 中；未做其他产品硬件验收。

表中的属性描述 L0 入参到属性的映射，不表示 ACLNN 接口接受全部组合。现有 Host 校验保持主线行为。

### 2. V2 Host 参数检查

文件：[aclnn_add_rms_norm_quant_v2.cpp](../op_host/op_api/aclnn_add_rms_norm_quant_v2.cpp)。

新增 `xOut` 非空检查只放在 `if (IsRegbase())` 内。非 RegBase 的校验函数和分支不增加条件；已有 res-only 及 beta/输出组合规则保持原实现。910B、910_93、310P 的合法 res-only 调用为 `betaOptional == nullptr`、`xOut == nullptr`、`resOut != nullptr`，不能把这项判空推广到所有产品。

### 3. 共用 Kernel 入口

文件：[V1 入口](../../add_rms_norm_quant/op_kernel/add_rms_norm_quant_apt.cpp)。

空 Tensor 早退位于既有 RegBase 架构条件内部，其他架构分支不改。V2 的空 Tensor 早退位于已有 RegBase 专用 `_apt.cpp`；其他产品使用的独立 Kernel 文件不改。除法修复仅位于 `arch35/` 实现。

### 4. 通用示例资源管理

文件：[ACLNN 示例](../../add_rms_norm_quant/examples/test_aclnn_add_rms_norm_quant.cpp) 及文档中的相同示例。

RAII 修复用于清理示例正常与提前返回路径中的 stream、Tensor 和设备内存。第一段成功返回的 executor 在调用第二段前由示例持有；若 workspace 申请失败，析构销毁这个尚未提交的 executor。调用第二段前立即移交所有权，默认不可重复执行的 executor 由框架消费，第二段返回错误时也不能由示例再次销毁。

在任务使用的 CANN `9.3.0~weekly.20260923.01` 实际库中核对了这一生命周期，并在 Ascend 950 上编译运行独立示例与文档示例。TTK 单进程的 4 项正常输出检查和 11 项故障注入检查全部通过；workspace 申请失败的旧示例留下 1 个 executor，补齐后销毁 1 个且没有存活的 executor。故障注入覆盖分配、Tensor 创建、拷贝、第一段、第二段和同步 API 返回错误；同步错误在真实同步完成后注入，不代表设备异步故障或挂死验证。

上述代码可以被不同产品的示例调用。它不进入算子动态库，不改变算子参数校验或数值算法，但会改变示例的资源释放路径，应由人工单独审核。公开文档主要将显式销毁 executor 与可重复执行接口配套说明；本次对尚未提交 executor 的销毁依据当前实际库和异常路径实测，不宣称其他 CANN 版本均提供相同保证。未做其他产品上板验证。

## 已撤回的范围外修改

撤回 V1 `CheckDtypeValid` 中新增的“非 RegBase 输出必须为 INT8”校验。该文件恢复主线版本；不得因为后端支持范围或当前文档口径，额外收紧其他产品已有 API 校验。

主线已有的 dtype 修复继续继承，不重复搬入旧 PR 的实现，也不回退主线行为。

## 验证与人工审核边界

950 使用合法输出组合、缺失 xOut 的预期错误码、真实 tilingKey 和全量保存输入回归验证。共用接口使用现有 Host UT 的产品模拟检查兼容性；其他产品不开展独立实现整改，模拟测试不等于其他产品硬件验收。

- [ ] 人工确认：共用 L0 形参修正、output_res 统一按 resOut 判断及非 RegBase 的 mode/tilingKey 行为符合预期。
- [ ] 人工确认：新增 Host 校验仅对 RegBase 生效。
- [ ] 人工确认：共用入口架构隔离与示例资源释放路径可接受。

上述待审核项不会由 AI 自行标为完成。
