# aclnnFusedMulApplyMomentum

适用于 Ascend 950PR/950DT 系列产品。按 FusedMulApplyMomentum 公式更新 var 和 accum，结果写回调用者提供的两个参数 Tensor。

## 接口

```cpp
aclnnStatus aclnnFusedMulApplyMomentumGetWorkspaceSize(
    aclTensor* varRef, aclTensor* accumRef, const aclTensor* lr,
    const aclTensor* x1, const aclTensor* momentum, const aclTensor* x2,
    bool useNesterov, bool useLocking, uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnFusedMulApplyMomentum(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

先调用第一段接口获取 workspace 大小和 executor，再分配 workspace 并调用第二段执行。输入数据和 workspace 在 stream 执行完成前须保持有效。

## 参数与约束

| 参数 | 方向 | 说明 |
|---|---|---|
| varRef | 输入/输出 | 待更新参数；返回后在原视图中保存更新值。 |
| accumRef | 输入/输出 | 动量；shape 和 dtype 与 varRef 相同。 |
| lr | 输入 | 单元素学习率 Tensor。 |
| x1 | 输入 | 梯度分量；shape 和 dtype 与 varRef 相同。 |
| momentum | 输入 | 单元素动量系数 Tensor。 |
| x2 | 输入 | 单元素梯度缩放 Tensor。 |
| useNesterov | 属性 | false 为标准动量，true 为 Nesterov。 |
| useLocking | 属性 | 兼容保留，不提供额外跨 stream 或跨调用互斥。 |
| workspaceSize / executor | 输出 | 第一段接口返回工作区大小及执行器。 |

- 六个 Tensor 指针均必选；数据类型均为 FLOAT16 或均为 FLOAT，格式为 ND。不进行接口层 dtype 转换。
- varRef、accumRef、x1 的逻辑 shape 必须相同；仅三个单元素参数参与标量广播。单元素 Tensor 可为0维，也可为元素数为1的其他 shape。
- 支持转置、步进切片和非零 offset 等非连续视图；stride 必须非负，所有被访问元素须位于所声明的 storage 内。
- varRef、accumRef 视图均不得自身重叠；两个可写视图覆盖的存储跨度区间须互不相交。跨度交错但有公共区间的可写视图不在支持范围内。
- 只更新两个输出视图内的元素，其父 storage 的其它位置保持不变。lr、x1、momentum、x2不被更新。
- 支持合法的空主 Tensor，两个输出同为空；空主 Tensor 不会绕过 dtype、shape、标量及必选参数检查。
- 不新增2³¹元素或4GiB的接口拒绝阈值。实际可执行大小受可用设备内存和框架表示能力约束。
- 精度与原 Kernel 保持一致：FP16路径中间结果按FP16边界舍入；输出 dtype 与输入一致。

## 错误返回

- 161001：必选 Tensor 指针、workspaceSize 或 executor 指针为空。
- 161002：不支持的 dtype/format、输入shape不匹配、标量不是单元素，或不符合上述视图存储/重叠约束。
- 其它执行错误以实际运行时返回码为准。

与直接 Kernel 调用的区别：Kernel入口仍接收连续Tensor；本接口承担非连续视图的输入准备与输出回写，性能统计需要包含这些设备侧操作。
