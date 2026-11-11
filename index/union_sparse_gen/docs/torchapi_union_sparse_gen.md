# torch_extension.union_sparse_gen 接口评审

> 接口核对基线：`cdc55d88daee8296612d0e552bfb7ee37052fe0d`。本次升级可选cuQ、max忽略契约及mask_type整数枚举，调用方须同步重编译。

## 背景

块稀疏 attention 的前处理需要把相邻 query 选中的 KV 块合并，供后续 attention 共享块级计算；
同时保留每个 query 的精确选择关系，避免并集把其他 query 选中的 token 错误地开放给本行。

Step 接入已在外部追加当前区域，并提供有序索引；Qwen 接入提供无序的完整块 ID，
不完整 causal 尾部需要按 query 补入。两者共享“块并集＋逐 token query 位掩码”输出，
通过输入属性描述差异，不增加模型专用接口。

现有实现提供两段式 ACLNN 接口。Torch 扩展负责校验、输出分配及调用
aclnnUnionSparseGen，使 Python 模型和测试工具能够使用同一实现。
算子只生成稀疏元数据，不封装 GBSA Metadata 或 attention。

关联实现：[ops-nn !14010](https://gitcode.com/cann/ops-nn/merge_requests/14010)。
本评审以当前源码接口为准，未另行创建 Issue 或声称接口已经评审通过。

## 价值

- 模型可直接得到升序去重的 union_sparse_idx、union_sparse_count 和 exact_mask，
  无需在 Python 中自行组合过滤、排序、补尾、去重和 mask 生成。
- 同一个接口通过排序承诺和尾部规则支持 Step／Qwen 输入契约，保持三个输出语义一致。
- 提供 CPU 长度元数据可用时的公共入口，以及长度已经在 Device 上时的低层入口；
  低层入口不为输出分配引入 Device→Host 长度回读。
- 便于 ATK 和模型适配代码调用正式 ACLNN 实现，整数输出采用逐位一致的精度标准。

性能取决于规格、重叠率和下游 attention，接口融合不构成所有场景都加速的保证。
前处理性能与 attention 端到端收益分别验证，见[验证结果](validation.md)。

## 实现方案

### 调用关系与职责

```text
公共 Python：ops.union_sparse_gen
  校验 CPU 长度 → 推导 G/Lmax/U → 长度转为 NPU int32
                    ↓
torch.ops.cann_ops_nn.union_sparse_gen_launch
  Meta/Fake：根据形状和 G/Lmax 分配三个符号输出
  NPU：C++ launcher 分配输出并调用 ACLNN
                    ↓
aclnnUnionSparseGenGetWorkspaceSize → aclnnUnionSparseGen
                    ↓
A2/A5 kernel → 三个 int32 输出
```

低层调用方可以直接进入 union_sparse_gen_launch，传入 NPU 长度及 CPU 已知的 G/Lmax。
公共 Python 包装每次会进行 CPU 长度检查和长度下发；该成本应计入使用公共入口的性能测量。
首次调用可能触发扩展加载／JIT 编译，不计作稳态性能。

实现文件：

| 层级 | 文件 | 职责 |
| :--- | :--- | :--- |
| Python 公共入口、schema、Meta | [union_sparse_gen.py](../torch_extension/union_sparse_gen.py) | 长度校验、自动几何、默认值、注册 |
| C++ 原生入口 | [union_sparse_gen.cpp](../torch_extension/csrc/union_sparse_gen.cpp) | Device／dtype／连续性检查、输出分配、ACLNN 调用 |
| ACLNN | [aclnn_union_sparse_gen.cpp](../op_api/aclnn_union_sparse_gen.cpp) | 参数及错误码处理、执行计划和执行 |
| 接口说明 | [ACLNN 文档](aclnnUnionSparseGen.md) | 两段式签名、参数表和精确语义 |

### 产品支持情况

| 产品 | 支持与验证状态 |
| :--- | :--- |
| Atlas A2 系列（Ascend910B） | 已适配，A2 实机验证 |
| Ascend 950PR | 已适配，A5 实机验证 |
| Atlas A3 系列 | ascend910_93 编译通过，无 A3 实机结论 |
| Ascend 950DT | 已配置 ascend950 后端，未单独实机验证 |
| Atlas 200I/500 A2、其他未适配 Atlas 产品 | 不支持 |

需使用与设备及算子安装包匹配的 CANN、PyTorch、torch_npu 和 Torch ABI。
实测环境及工具限制见[验证结果](validation.md)，不将相邻产品的结果作为实机支持证明。

## 函数原型

### 公共 Python 入口

完整安装导出 cann_ops_nn.union_sparse_gen；选择性构建示例包导出
cann_ops_nn_custom.union_sparse_gen。以下统一使用导入别名 ops。

```python
ops.union_sparse_gen(
    sparse_idx: torch.Tensor,
    sparse_count: torch.Tensor,
    cu_sqlen_q: Optional[torch.Tensor] = None,
    cu_sqlen_kv: Optional[torch.Tensor] = None,
    seq_used_q: Optional[torch.Tensor] = None,
    seq_used_kv: Optional[torch.Tensor] = None,
    *,
    block_x: int = 1,
    block_y: int = 8,
    union_size: int = 8,
    mask_type: int = 1,
    max_q_seqlen: int = -1,
    max_kv_seqlen: int = -1,
    layout_sparse_pattern: int = 4,
    is_input_idx_sorted: bool = True,
    residual_block_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

### 参数说明

H 为 KV pattern head 数，T 为 query 总存储行数，K 为每行存储容量，B 为请求数。
query 原始块大小为 1，因此输入第二维逐 query token 排列。

| 参数名 | 类型／默认值 | 使用说明 |
| :--- | :--- | :--- |
| sparse_idx | Tensor，必选 | 同一 NPU 上的连续 int32 [H,T,K]；K>0；存放请求内逻辑 KV 块 ID |
| sparse_count | Tensor，必选 | 与 sparse_idx 同设备的连续 int32 [H,T]；各行有效前缀长度 |
| cu_sqlen_q | CPU Tensor／None | 前缀模式必传int32/int64 [B+1]，首项0、非降序、末项T；省略时按固定槽位解释 |
| cu_sqlen_kv | CPU Tensor／None | 前缀模式非空时首项0且非降序；固定模式仅检查描述符、忽略内容，推荐传None |
| seq_used_q | CPU Tensor／None | int32/int64 [B]；固定模式必传，值须在[0,T/B]内；前缀模式可覆盖cuQ差分 |
| seq_used_kv | CPU Tensor／None | int32/int64 [B]；固定模式或无cuKV时必传；只在前缀模式有cuKV时按该容量校验 |
| block_x | int／1 | 仅支持 1 |
| block_y | int／8 | 支持 4、8、16、128 |
| union_size | int／8 | 支持 8、16、32，组不跨请求 |
| mask_type | int／1 | 当前仅1=causal，右下对齐；0和其他值拒绝 |
| max_q_seqlen | int／-1 | 有Q长度tensor时数值完全忽略，包括-2/0/1；不能替代长度 |
| max_kv_seqlen | int／-1 | 有KV长度tensor时数值完全忽略，包括-2/0/1；不能替代长度 |
| layout_sparse_pattern | int／4 | 本轮仅支持 4，即 [KV head,紧密拼接 query,选择槽] |
| is_input_idx_sorted | bool／True | True 承诺每行有效前缀非降序；False 允许无序；输出始终升序 |
| residual_block_mode | int／0 | 0 为显式列表，1 为完整可见块列表并按 query 补不完整尾块 |

CPU 长度元数据的每个值须在 [0,INT32_MAX] 内，包装层将其转为同设备连续 int32。
公共入口不接受 NPU 长度来推导输出形状；已有 NPU 长度的调用方使用下面的低层入口。
cu 和 seq_used 可以同时存在，seq_used 优先；max 属性不能代替缺失的长度输入。

### 两种长度存储契约

cuQ非空时按前缀定位请求，seqUsedQ覆盖有效长度而不改变存储偏移。cuKV和seqUsedKV至少有一个。
cuQ为空时，两侧seqUsed必传，B取seqUsedQ长度，要求T可被B整除；Sq=T/B，qBase[b]=b*Sq。
有效Q可各不相同，但须在[0,Sq]内；KV不能用Sq限制。B=0要求T=G=0。固定模式兼容的cuKV仅检查描述符，忽略内容。
调用方必须保证输入按固定槽位展平；不能用有效长度前缀和定位带padding的输入，也不能由Union猜测下游布局。

mask_type替换原布尔开关，默认且仅接受整数1。此处1是Union生成mask的规则，不改变下游消费exactMask的mask_mode=3。
max属性只保留ABI参数，在合法长度输入下不再作上界或数值范围检查；实际长度/溢出检查继续保留，缺长度仍拒绝。

### 返回值

令 Qb/KVb 为有效长度，W=union_size、Y=block_y、R=residual_block_mode：

```text
G    = Σb ceil(Qb / W)
Lmax = max(1, max_b ceil(KVb / Y))
U    = min(W × (K + R), Lmax)
```

| 返回值 | shape／dtype／device | 含义 |
| :--- | :--- | :--- |
| union_sparse_idx | [H,G,U]，int32，同输入 NPU | 升序去重块 ID，有效前缀外为 -1 |
| union_sparse_count | [H,G]，int32，同输入 NPU | 每组实际块数，不包含 padding |
| exact_mask | [H,G,U×Y]，int32，同输入 NPU | 对应每个并集块的 Y 个 KV token；bit i=1 表示组内 query i 可见 |

exact_mask 是整数位掩码，不是 bool mask 或 softmax additive mask。
W32 的 bit31 可以使 int32 为负数，不能用大于 0 判断是否存在可见 query。
所有 padding mask 为 0；partial group 的缺失 query 位为 0。
U 自动推导，接口没有 max_union_sparse_count 参数。

### 排序、尾部与 causal 规则

每个有效 query 的可见边界为 `V=KVb-Qb+qLocal+1`，只允许 token<V 且 token<KVb。
例如 Qb=3、KVb=11，query0/1/2 分别可见前 9/10/11 个 KV token。

| 模式 | 行为 |
| :--- | :--- |
| residual=0 | 仅显式选择；有效 KV 逻辑域内的块即使 causal mask 全零也保留 |
| residual=1 | 显式列表只采用完整可见块；V>0 且 V%Y!=0 时加入块 V//Y，携带该 query 的 membership |

补尾不覆盖已选块。count=0 仍可能补尾；恰好完整的末块不会自动补入。
负 ID／超逻辑域 ID 被忽略，重复项合并；有效前缀外内容不参与计算。
实现兼容 count<0 按 0、count>K 按 K，正常调用仍应提供准确的 [0,K] 长度。
完整数学定义见[ACLNN 功能说明](aclnnUnionSparseGen.md)。

## 低层 Torch 入口、Meta 与限制

原生注册名称是 `torch.ops.cann_ops_nn.union_sparse_gen_launch`。
即使导入的是选择性构建包 cann_ops_nn_custom，注册命名空间仍为 cann_ops_nn。

```python
torch.ops.cann_ops_nn.union_sparse_gen_launch(
    sparse_idx, sparse_count, cu_sqlen_q=None,
    cu_sqlen_kv=None, seq_used_q=None, seq_used_kv=None,
    block_x=1, block_y=8, union_size=8, mask_type=1,
    max_q_seqlen=-1, max_kv_seqlen=-1, layout_sparse_pattern=4,
    is_input_idx_sorted=True, residual_block_mode=0,
    num_q_union_groups=0, max_logical_blocks=1,
) -> (Tensor, Tensor, Tensor)
```

- 六个非空 tensor 均须为同一 NPU 上的 int32。sparse_idx、sparse_count、
  cu_sqlen_q/cu_sqlen_kv 要求连续；长度输入统一准备为连续 tensor 可减少额外搬运。
- num_q_union_groups 必须传实际 G，max_logical_blocks 必须传实际 Lmax；
  schema 的默认 0/1 不是非空输入的自动推导方式。
- G/Lmax 从调用方已有 CPU 元数据生成；不通过 .cpu()/.item() 回读 NPU 长度。
  低层不会验证 Device 长度内容与提示完全一致，责任由调用方承担。
- Meta/Fake 仅针对此低层注册入口，根据 G/Lmax 生成输出形状，不读取长度内容。
  公共包装中的 CPU .tolist() 不代表已经支持任意动态图捕获。
- TorchAir／端到端 torch.compile 图模式尚未验收，不据此宣称图模式支持。
- 输入输出均为整数元数据，不提供 attention 的反向传播或浮点梯度接口。
- 公共 Python／C++ 检查失败会抛出异常；ACLNN 错误由调用封装向上传递。
  错误范围见[ACLNN 错误码](aclnnUnionSparseGen.md#aclnnunionsparsegengetworkspacesize)。
- 三个完整输出按逐位一致验收，不采用浮点误差容限。
  输入列表违反排序承诺或 G/Lmax 不匹配时，不保证结果正确。

## 调用示例

### 无序输入、Y4、自动补尾

Qb=3、KVb=11，三行显式选择为 [1,0]、[0]、[1,0]。
块 0 属于三行，块 1 属于 query0/query2；块 2 是三行各自的不完整 causal 尾块。
G=1、Lmax=3、U=3。

```python
import torch
import torch_npu
import cann_ops_nn_custom as ops

device = "npu:0"
idx = torch.tensor(
    [[[1, 0], [0, -1], [1, 0]]], dtype=torch.int32, device=device
)
count = torch.tensor([[2, 1, 2]], dtype=torch.int32, device=device)
cu_q = torch.tensor([0, 3], dtype=torch.int32)       # CPU
used_kv = torch.tensor([11], dtype=torch.int32)     # CPU

union_idx, union_count, mask = ops.union_sparse_gen(
    idx, count, cu_q, seq_used_kv=used_kv,
    block_y=4, is_input_idx_sorted=False, residual_block_mode=1,
)
assert union_idx.cpu().tolist() == [[[0, 1, 2]]]
assert union_count.cpu().tolist() == [[3]]
assert mask.cpu().tolist() == [[[
    7, 7, 7, 7,     # 块 0：query0/1/2
    5, 5, 5, 5,     # 块 1：query0/2
    7, 6, 4, 0,     # 块 2：token8/9/10/11 的 causal 可见位
]]]
```

示例中的 .cpu() 仅用于验证结果，不属于性能计时。
完整安装时将 import 改为 `import cann_ops_nn as ops`。

### 已有 NPU 长度的低层调用

复用上例 idx/count；调用方已知 Qb=3、KVb=11，所以 G=1、Lmax=3：

```python
cu_q_npu = cu_q.to(device=device, dtype=torch.int32).contiguous()
used_kv_npu = used_kv.to(device=device, dtype=torch.int32).contiguous()

low_idx, low_count, low_mask = torch.ops.cann_ops_nn.union_sparse_gen_launch(
    idx, count, cu_q_npu, None, None, used_kv_npu,
    1, 4, 8, 1, -1, -1, 4, False, 1,
    1, 3,  # G, Lmax
)
assert torch.equal(low_idx, union_idx)
assert torch.equal(low_count, union_count)
assert torch.equal(low_mask, mask)
```

## 模型接入和迁移

| 接入 | 输入准备 | Union 参数 |
| :--- | :--- | :--- |
| Step | 保留外部追加当前区域；确认追加后的有效前缀有序 | is_input_idx_sorted=True，residual_block_mode=0 |
| Qwen | 只提取完整块 ID，提供真实逐行 count；不能混入 compact buffer 后部 token ID | block_y=4，is_input_idx_sorted=False，residual_block_mode=1 |

使用原始请求边界分组，不能把每个 query 伪装成独立请求。
向下游 Union 版 GBSA 传递同一组 idx/count/exact_mask；尾部已由 Union 处理，下游 residual=0。
A5 固定消费者版本和 mask_mode=3 等参数，详情见[模型接入指南](model_integration_and_build.md)。
A2 前处理验证不等于 A2 下游 attention 联调通过。

旧 ACLNN／Torch 调用方须同步重新编译、改签名，移除手动容量参数；
不保留旧符号别名，不将旧位置参数直接传给新接口。

## 编译、调用与评审依据

构建和安装见[命令速查](build_install_and_call.md)及[完整模型接入指南](model_integration_and_build.md)。
先安装匹配设备的算子包，再构建／安装 Torch wheel，避免不同 Torch ABI 或 SoC 共用产物。

本轮文档补充只描述现有实现，不新增接口和 kernel 改动。评审需重点确认：
长度优先级、右下对齐 causal、mode1 完整块筛选与按 query 补尾、位掩码极性、G/Lmax 的调用方责任。

文档格式参考用户提供的 GBSA Torch 接口评审结构及
[GBSA Torch 文档链接](https://gitcode.com/Anthony0331/ops-transformer/blob/personal%2Fwjc%2Fgeneric_block_sparse_attention_torch_extension/torch_extension/cann_ops_transformer/docs/zh/generic_block_sparse_attention.md)。
GBSA 的[Issue #4843](https://gitcode.com/cann/ops-transformer/issues/4843)和
[PR #10995](https://gitcode.com/cann/ops-transformer/pull/10995)仅作为格式参考背景，
不是 UnionSparseGen 的需求单或实现依赖。接口事实以本文链接的 Python／C++／ACLNN 实现为准。

### 固定槽位调用示例

```python
# sparse_idx [H,32,K]，两个请求各存16行，有效Q分别为3、9。
used_q = torch.tensor([3, 9], dtype=torch.int32)
used_kv = torch.tensor([257, 1024], dtype=torch.int32)
fixed = ops.union_sparse_gen(
    sparse_idx, sparse_count, cu_sqlen_q=None,
    seq_used_q=used_q, seq_used_kv=used_kv,
    block_y=128, union_size=8, mask_type=1,
    max_q_seqlen=-2, max_kv_seqlen=1,  # 数值忽略
)
# 三个输出应与cuQ=[0,16,32]、同一组seqUsed的调用逐位一致；G=1+2=3。
```

本轮未实施M06的规格收口：保留Y4/8/16/128、W8/16/32及既有排序/尾部模式，block_y默认8，G仍名为num_q_union_groups。
评审附件：[接口表Excel](review/UnionSparseGen_算子接口评审表.xlsx)、[ACLNN内部实现说明](review/aclnnUnionSparseGen_implementation_internal.md)。内部材料独立于对外API文档，合入/正式发布前按仓库规范清理。
