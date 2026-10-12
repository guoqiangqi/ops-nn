# aclnnRotateQuantV2

## 功能

在 `aclnnRotateQuant` 基础上增加 M 轴分组旋转量化。分组模式用于 Ascend 950 / DAV_3510：

- `x` 为二维 `(M, N)`，`rotation` 为三维 `(E, K, K)`。
- `groupList` 是 Device 侧 INT64、ND 格式的一维张量 `(E,)`，`1 <= E <= 1024`。
- `groupListType=0` 表示累计行数 cumsum；`groupListType=1` 表示各组行数 count。
- `K` 为 32、64 或 128，`N > 0` 且 `N % K == 0`。允许 `M=0`。
- 第 `i` 组使用 `rotation[i]`，对 `x[start_i:end_i, :]` 单独执行原 RotateQuant 的旋转、可选 clamp 和 MX 量化。
- 空组不执行计算，但仍占据一个 group/rotation 索引。
- 输出 `yOut` 为 `(M, N)`；`scaleOut` 为 `(M, ceil(N/64), 2)`。

M 轴分组决定使用哪个旋转矩阵；MX 量化仍以 N 轴每 32 个元素为一个量化块，不会将整个 M 分组归约为一个 scale。

当 `groupList=nullptr` 时沿用原接口语义，包括共享 `(K,K)` 旋转矩阵和沿 N 轴的 `(N/K,K,K)` 多旋转矩阵。不传 groupList 时，三维 rotation 的第 0 维不表示 M 分组。

## 接口

头文件：`aclnn_rotate_quant_v2.h`。

```cpp
aclnnStatus aclnnRotateQuantV2GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* rotation,
    const aclTensor* alpha,
    const aclTensor* groupList,
    int64_t groupListType,
    int64_t axis,
    char* roundMode,
    int64_t scaleAlg,
    double dstTypeMax,
    bool trans,
    aclTensor* yOut,
    aclTensor* scaleOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnRotateQuantV2(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

`x/rotation` 的类型为 FLOAT16 或 BFLOAT16，且二者一致；`yOut` 支持 FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2，`scaleOut` 为 FLOAT8_E8M0。

`alpha` 为可选 BFLOAT16 `(1,)`，只在 `(0,1)` 时触发原有 clamp。`axis` 支持 -1 或 1；`trans` 必须为 false。`roundMode`、`scaleAlg`、`dstTypeMax` 的组合约束沿用 [原接口](aclnnRotateQuant.md)。groupList 为空时平台、形状、类型约束也沿用原接口。

输入及输出支持非连续 view；groupList 会先转连续。内部 tiling 的 M/N 字段为 uint32，输入维度和地址计算还受该表示范围约束。

## 分组及部分覆盖约定

count 模式要求每个值非负，所有值之和 `M_eff <= M`；cumsum 模式要求非负且单调不减，最后一个值 `M_eff <= M`。调用期间 groupList 内容不得被修改。

例如 `M=10`：

| 模式 | groupList | 各组行数 | 使用的 rotation | 未覆盖部分 |
| --- | --- | --- | --- | --- |
| count | `[2,0,5]` | `[2,0,5]` | 前 2 行用 rot[0]，之后 5 行用 rot[2] | `[7:10]` |
| cumsum | `[2,2,7]` | `[2,0,5]` | 同上 | `[7:10]` |

`yOut[M_eff:M]` 和 `scaleOut[M_eff:M]` 保持调用前的内容；全空组不更新任何输出。若需要特定尾部值，调用方应预先初始化相应输出。

连续输出直接使用原输出地址。非连续输出先将原始内容复制到连续临时张量，完成覆盖区域计算后再写回原 view，从而保留未覆盖行。该过程可能增加 workspace 和数据搬运开销。

第一阶段校验 groupList 的类型、shape、E 和 groupListType，不读取 Device 列表内容。Device 调度器在同步和计算前检查列表边界；遇到非法列表时不生成任务。此防护不等价于 ACLNN 第一阶段返回参数错误，调用方仍须满足列表值的约束。

## 兼容性与构建

原 `aclnnRotateQuant` 的对外签名不变。内部 RotateQuant 增加可选输入 `group_list` 和末尾属性 `group_list_type`，kernel 内部参数表及 arch35 tiling 结构同步更新，必须配套构建 host、kernel 和本次 ops-tensor 修改。

本地联调可以通过 `OPS_TENSOR_SOURCE_DIR` 指定修改后的 ops-tensor 工作副本，避免默认依赖路径选中另一个 checkout：

```bash
# 在已配置 CANN 环境的 Linux 构建机上执行，路径替换为实际 checkout 路径。
export OPS_TENSOR_SOURCE_DIR=/path/to/ops-tensor_rotate_quant_blaze
cd /path/to/ops-nn_rotate_quant_blaze
bash build.sh --pkg --soc=ascend950 --ops=rotate_quant
```

该变量也可作为 CMake PATH 参数传入；显式指定的目录不会被构建脚本 fetch 或 checkout。Tensor API 优先使用当前 CANN SDK，缺少 SDK 头文件时使用已初始化的 asc-devkit 子模块。

实现细节和验证范围见 [分组实现说明](rotate_quant_grouped_implementation.md)。
