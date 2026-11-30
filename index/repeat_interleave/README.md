# RepeatInterleave

本目录仅包含RepeatInterleave算子对应的aclnn接口；如您想要贡献该算子的AscendC实现，请参考[贡献流程](../../CONTRIBUTING.md)。

## 图算子约束

图算子 `RepeatInterleave` 的 schema 定义位于 `op_graph/repeat_interleave_proto.h`。省略 `axis` 时使用默认值 `1000`：输入 `x` 先展平，输出为一维 Tensor，`repeats` 的元素个数必须为 `1` 或 `x.numel()`。显式指定 `axis` 时，`repeats` 的元素个数必须为 `1` 或指定轴的长度。
