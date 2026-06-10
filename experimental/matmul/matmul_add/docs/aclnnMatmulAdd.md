# aclnnMatmulAdd

## 功能说明

aclnnMatmulAdd 用于执行矩阵乘与 Bias 累加的融合计算。

计算流程：

y = matmul(a, b) + bias

其中 a 为 [M, K]（或转置后 [K, M]），b 为 [K, N]（或转置后 [N, K]），
bias 为 [N]，输出 y 为 [M, N]。

## 接口

第一段接口：

aclnnMatmulAddGetWorkspaceSize(
    const aclTensor *a,
    const aclTensor *b,
    const aclTensor *bias,
    bool transA,
    bool transB,
    const aclTensor *yOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)

第二段接口：

aclnnMatmulAdd(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)

## 参数说明

a：左矩阵输入 Tensor，2-D。
b：右矩阵输入 Tensor，2-D。
bias：偏置向量 Tensor，1-D，长度为 N。可选，传 nullptr 时不加偏置。
transA：是否转置 a，默认 false。
transB：是否转置 b，默认 false。
yOut：输出 Tensor，shape 为 [M, N]。
workspaceSize：workspace 大小。
executor：算子执行器。

## 约束说明

a、b 的内维度在转置后必须匹配。
bias 元素个数需等于输出的 N 维度。
a、b 支持 FLOAT16、BFLOAT16。
bias 和 y 支持 FLOAT16、FLOAT、BFLOAT16。
