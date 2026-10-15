# GroupedMatmulSituQuant scaleA 调用失败修复与两次漏检复盘

> 日期：2026-10-15
> 现象：算子包编译、安装成功，但调用时 host tiling 报
> `MX scaleA must be [M,K/64,2]`，随后上层显示 `failed to exec tiling`。

## 1. 结论

业务传入的 PyTorch `scaleA` 可以已经是正确的 `[M,K/64,2]`，报错仍然会发生。根因是
Torch C++ 扩展在把它转换成 `aclTensor` 时使用了通用 `TensorWrapper`：

```text
PyTorch view shape:             [M,K/64,2]       # 前置检查看到的形状
通用 TensorWrapper storageDims: [M*K/32]         # 基础格式被压成一维物理 buffer
host tiling 收到的元数据:       rank 1           # 因而拒绝
```

这不是 MX scale 数据内容错误，也不是 `K/64×2` 和 `K/32` 数学数量不一致，而是同一块连续
内存的 ACL 描述符丢失了三维 storage/origin shape。

## 2. 为什么只有 scaleA 报错

之前为了支持 MX 输入，Torch 扩展已经为以下张量使用了
`CreateAclTensorWithTrueStorage()`：

- `x`：保持 `[M,K]`；
- `scaleB/deqScale`：保持 `[E,N,K/64,2]`；
- `weight`：单独构造 `[E,K,N]` view 和 `[E,K/32,N/16,16,32]` FRACTAL_NZ storage。

但 `scaleA/perTokenScale` 仍使用：

```cpp
TensorWrapper perTokenScaleWrapper = {perTokenScale, ACL_FLOAT8_E8M0};
```

通用 `PrepareTensorMeta()` 对 base-format tensor 将 `storageDims` 设置成一个元素：
`storage().nbytes()/itemsize()`。ACLNN 第一段接口的 view-shape 检查看到三维 view，所以能通过；
进入图和 tiling 后，tiling 读取的 origin/storage 元数据已经是一维，于是出现“前面检查通过，
tiling 又说 shape 不对”的表面矛盾。

## 3. 代码修改

### 3.1 Torch 扩展统一保留 MX shape

`torch_extension/csrc/grouped_matmul_situ_quant.cpp` 现在显式构造：

```text
scaleA: [M,K/64,2]          E8M0 / NCL
y:      [M,N/2]             E4M3 / ND
yScale: [M,ceil((N/2)/64),2] E8M0 / NCL
```

这些描述符的 view shape 和 storage shape 都保持真实多维形状，不做数据复制。`groupList`
仍保留为通用 `TensorWrapper`，因为它本来就是一维 `[E]`，同时 `ACLNN_CMD` 需要至少一个
framework tensor 参数来识别当前 NPU device。

该修改只发生在 host 描述符构造阶段，不增加 device memcpy，不改变 scale 数据排列，也不影响
kernel 性能。

### 3.2 增加真实 ACLNN example

新增：

```text
matmul/grouped_matmul_situ_quant/examples/arch35/
  test_aclnn_grouped_matmul_situ_quant.cpp
```

example 使用一个小但完整的 `E=2,M=32,K=256,N=64` case，显式创建：

```text
x view/storage       [32,256]
weight view          [2,256,64]
weight FRACTAL_NZ    [2,8,4,16,32]
scaleB               [2,64,4,2]
scaleA               [32,4,2]
groupList            [2]
y                     [32,32]
yScale                [32,1,2]
```

它调用安装包里的 `aclnnGroupedMatmulSituQuantGetWorkspaceSize` 和第二段执行接口，因此覆盖
的正是本次出错的“安装包 op_api → infer → tiling → kernel”链路，而不仅是源码 UT。

### 3.3 改进 tiling 报错

scaleA 校验失败时现在额外打印 tiling 实际收到的 rank、numel 和期望的 M/K。若将来再出现
framework view 正确但 ACL storage metadata 被压平，可以直接从日志判断，不再只有一条泛化错误。

## 4. 为什么之前审核没有发现编译错误

之前的审核重点是 A5 GMM/SituMxQuant 数学、tiling 数值和源码级依赖，检查环境也是完整 Git
源码树。在源码树中：

```text
quant/situ_mx_quant/op_kernel/arch35/...
```

确实存在，所以文本扫描和源码对比不会报错。真正的 `--pkg --ops=...` 流程会先把每个算子的
`op_kernel` 独立复制到 `tbe/ascendc/<op>`；另一个算子的私有目录不会被复制。审核时没有把
“独立算子 staging 后的文件树”作为验收对象。

同时当前开发机只有 GNU bash 3.2，项目 `build.sh` 使用 `declare -A`，且机器上没有 Ascend
950/CANN 执行环境，无法本地跑用户实际使用的 clean package build。这解释了为什么动态构建
没有提前暴露问题，但不能作为审核充分性的理由。缺失的验收项本质上是：没有使用用户实际的
`--pkg --ops --soc` 流程验证独立包。

## 5. 为什么之前审核没有发现本次调用错误

这次漏检来自四层测试之间的断点：

1. host tiling UT 直接构造了理想的 `StorageShape`，scaleA 的 view/storage 都是
   `[M,K/64,2]`，绕过了 Torch→ACL 转换；
2. Python meta 和 C++ wrapper 前置检查只检查 PyTorch/ACL view shape，它们看到的确实是三维；
3. `x` 和 `scaleB` 已经使用专用描述符，而相邻的 `scaleA` 仍走通用 wrapper，这个不对称没有
   在逐输入审核时被识别；
4. 算子目录此前没有可由 `build.sh --run_example` 找到的 ACLNN example，因此编译成功后没有
   自动执行真实的安装包调用链。

换句话说，原来的测试分别证明了“tiling 在理想输入下正确”和“framework view 正确”，但没有
证明“framework view 经过实际包装后，tiling 收到的 metadata 仍正确”。本轮新增的 example
就是补这个接口边界。

## 6. 推荐的完整板端流程

```bash
# 1. 编译独立自定义算子包
bash build.sh --pkg --ops=grouped_matmul_situ_quant --soc=ascend950

# 2. 安装并加载 vendor 环境
./build_out/<package>.run --install-path=/home/custom
source /home/custom/vendors/custom_nn/bin/set_env.bash

# 3. 安装 Torch extension。原命令中的 force-reintsall 是拼写错误。
pip install /home/ops-nn/torch_extension --no-deps --force-reinstall

# 4. 运行真实 ACLNN example。
# run_example 需要显式给 eager 和 cust；vendor_name 是名称而不是安装路径。
bash build.sh --run_example grouped_matmul_situ_quant eager cust \
  --vendor_name=custom --soc=ascend950

# 5. host tiling UT
bash build.sh -u --ophost --ops=grouped_matmul_situ_quant \
  --vendor_name=custom --soc=ascend950

# 6. Torch 回归和业务 shape
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite regression
python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all-business
```

如果 `set_env.bash` 已正确设置 `ASCEND_CUSTOM_OPP_PATH`，run-example 会优先使用该环境中的
`op_api/include` 和 `op_api/lib`。`--vendor_name=/home/custom` 不应使用：这是安装路径，不是
vendor 名。CMake 会把 `--vendor_name=custom` 安装为 `vendors/custom_nn`，所以不能把已经追加
`_nn` 的目录名再作为参数传入。

## 7. 验收标准

1. package build 不再出现跨算子头文件缺失；
2. example 第一段接口不再报 `failed to exec tiling`；
3. 日志打印 `GroupedMatmulSituQuant example success`；
4. Torch regression 的 `single_row/empty_experts/mx_m_tail_baseM/linear_beta_off` 全部通过；
5. 最后再跑全部业务 shape 和 M=1024/A5 M=1539 性能，确认本次纯 host metadata 修改没有性能变化。
