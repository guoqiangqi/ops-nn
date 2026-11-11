# quant_lightning_indexer（Kimi CP/MTP MXFP8）

MXFP8 QLI 使用 Q/K E4M3FN、E8M0 scale 和 FP32 weight。Q 为 TND `[T,32,128]`，K 为 PA_BBND `[blocks,page,1,128]`，scale 尾部为 `[2,2]`。N1=32、N2=1、D=128，常用 topk=2048；仅支持 cmp_ratio=1，不启用压缩；无 candidate 分支。

`cu_seqlens_q` 是各请求 Q 存储长度的累加和，包含 padding。`seqused_q` 接受 None、空 Tensor 或设备上的连续 int32 `[B]` Tensor。None/空 Tensor 表示存储区间全部有效；非空时每项指定该请求有效的 Q 前缀长度，调用方应保证 `0 <= seqused_q[b] <= cu_seqlens_q[b+1]-cu_seqlens_q[b]`。有效行必须位于前缀，padding 位于请求末尾。

例如 `cu_seqlens_q=[0,8,16]`、`seqused_q=[5,2]` 表示两个请求各占 8 行，分别只有前 5、2 行有效。Q、Q scale、weight 和输出仍保留 16 行。padding 行的所有索引为 -1，返回分数为 -inf；其输入数值不参与有效行计算。metadata 与主算子必须传入相同的 `seqused_q`。

## 当前 Python 接口

Torch 调用入口是 `quant_lightning_indexer`，配套入口是
`quant_lightning_indexer_metadata`。`Quant_lightning_indexer` 是设备 kernel 名称，
用于 profiling 筛选，不是另一个 Python 调用接口。

```python
def quant_lightning_indexer(
    q,
    k,
    w,
    descale_q,
    descale_k,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    causal_seqlens_kv_global=None,
    *,
    topk,
    quant_mode=3,
    max_seqlen_q=-1,
    mask_mode=0,
    layout_q="TND",
    layout_k="PA_BBND",
    cmp_ratio=1,
    return_value=False,
    enable_dcp=False,
    cp_world=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=1,
) -> tuple[torch.Tensor, ...]:
    ...
```

配套 metadata 的完整签名见 [metadata 文档](../quant_lightning_indexer_metadata/README.md)。
`topk` 是必填的仅限关键字参数；本工程常规精度、性能和默认出包看护使用 2048。
`quant_mode=3`、N1=32、N2=1、D=128、TND/PA_BBND、MXFP8、cmp_ratio=1 是当前实现的约束。
接口接受 TopK 1～8192，但默认静态出包仅覆盖 TopK2048；其他值不能据此视为已静态命中或完成回归。

| 输入 | 类型与含义 |
|---|---|
| q / k | E4M3FN，分别为 `[T,32,128]` / `[blocks,page,1,128]` |
| w | FP32 `[T,32]` |
| descale_q / descale_k | E8M0，分别为 `[T,32,2,2]` / `[blocks,page,1,2,2]`；这是实际关键字名 |
| cu_seqlens_q | 同设备连续 int32 `[B+1]`，从 0 开始的物理存储累计值，末项等于 T |
| seqused_q | None、空 Tensor 或 int32 `[B]` 的有效 Q 前缀长度；保留此入参，不是累计值 |
| seqused_k | 同设备连续 int32 `[B]`，本 rank 每个请求的实际本地 K 长度 |
| block_table | int32 `[B,max_pages]`；有效前缀必须能寻址实际物理 K 页 |
| metadata | 同设备 int32 `[1024]`，由配套入口生成，必须传入 |
| causal_seqlens_kv_global | CP 且 mask_mode=3 时必填的 int32 `[B]`；每请求最后有效 Q 的全局位置加一 |
| cu_seqlens_k / cmp_residual_k | ASC 顺序兼容项，只接受 None 或空 Tensor，不参与计算 |
| output_idx_offset | CP 仅接受 None/空；非 CP 可传同设备连续 int32 `[T,1]` 偏移 |

`max_seqlen_q=-1` 为默认值，非负值是兼容提示参数，不能替代 cu 和 seqused_q 的实际内容。
核数由当前 stream 的 `get_platform_info` 查询，M/rows 不对外暴露为调用参数。
metadata 与主算子应使用相同的 cu、seqused_q/k、topk、mask、CP world/rank/interleave 和 global causal end。

## Mask 与输出

mask_mode=0 不裁剪本地 K；mask_mode=3 按每请求分别计算右下角 causal mask。
非 CP 第 i 个有效 Q 可见 `min(L, max(0, L-used_q+i+1))` 个 K，其中 L=seqused_k[b]。
CP 第 i 个有效 Q 的全局位置是 `causal_seqlens_kv_global[b]-used_q[b]+i`。
本地位置 j 的全局 K 位置是 `((j // S)*P+rank)*S+j%S`，与全局 Q 位置比较后取得可见本地前缀。
其中 P=cp_world、S=cp_kv_cache_interleave_size。CP 参数为 Python 整数，P/S≥1、0≤rank<P，P*S 不得溢出 int64。
非 CP 或 mask0 时 global causal end 不参与计算，可传 None。

索引为 int32 `[T,1,topk]`，有效数量等于 `min(topk, 可见K数量)`，其余为 -1。
`return_value=True` 返回 BF16 `[T,1,topk]` 分数，无效槽为 -inf；False 返回空分数 Tensor。
不保证输出降序，同分边界允许不同有效索引。CP 输出索引是请求内的本地逻辑位置，跨卡合并由框架完成。

## 可直接运行的调用示例

示例中 seqused_q=None；也可替换为注释所示的空 Tensor 或 padding 有效长度，两个入口保持一致。
在仓库根目录运行，使用 `NPU_DEVICE_ID` 选择可用设备，不依赖外部 PT。

```python
import os
import sys
from pathlib import Path
import torch
import torch_npu

# 在仓库根目录运行源码示例；wheel 的导入方式见下一段。
sys.path.insert(0, str(Path("samples")))
from quant_lightning_indexer.quant_lightning_indexer import quant_lightning_indexer
from quant_lightning_indexer_metadata.quant_lightning_indexer_metadata import quant_lightning_indexer_metadata

device = torch.device("npu", int(os.environ.get("NPU_DEVICE_ID", "0")))
torch.npu.set_device(device)
cu_seqlens_q = torch.tensor([0, 3, 8], dtype=torch.int32, device=device)
seqused_k = torch.tensor([4096, 8192], dtype=torch.int32, device=device)
causal_ends = torch.tensor([8192, 16384], dtype=torch.int32, device=device)
seqused_q = None
# 等价无padding：torch.empty(0, dtype=torch.int32, device=device)
# 有padding示例：torch.tensor([2, 3], dtype=torch.int32, device=device)

page = 128
block_table = torch.full((2, 64), -1, dtype=torch.int32, device=device)
block_table[0, :32] = torch.arange(32, dtype=torch.int32, device=device)
block_table[1, :64] = torch.arange(32, 96, dtype=torch.int32, device=device)
q = torch.ones((8, 32, 128)).to(torch.float8_e4m3fn).to(device)
k = torch.ones((96, page, 1, 128)).to(torch.float8_e4m3fn).to(device)
w = torch.full((8, 32), 1 / 32, dtype=torch.float32, device=device)
descale_q = torch.full((8, 32, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device)
descale_k = torch.full((96, page, 1, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device)

attrs = dict(topk=2048, mask_mode=3, cmp_ratio=1,
             enable_dcp=True, cp_world=2, cp_rank=1,
             cp_kv_cache_interleave_size=128)
metadata = quant_lightning_indexer_metadata(
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=None,
    seqused_q=seqused_q,
    seqused_k=seqused_k,
    cmp_residual_k=None,
    causal_seqlens_kv_global=causal_ends,
    **attrs,
)
indices, values = quant_lightning_indexer(
    q=q, k=k, w=w, descale_q=descale_q, descale_k=descale_k,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_k=None,
    seqused_q=seqused_q,
    seqused_k=seqused_k,
    cmp_residual_k=None,
    block_table=block_table,
    metadata=metadata,
    causal_seqlens_kv_global=causal_ends,
    quant_mode=3, return_value=False,
    **attrs,
)
torch.npu.synchronize(device)
assert indices.shape == (8, 1, 2048)
assert values.numel() == 0
```

安装算子 wheel 后，将上例的两行算子导入替换为以下内容，其余调用参数保持一致：

```python
from ops.quant_lightning_indexer import quant_lightning_indexer
from ops.quant_lightning_indexer_metadata import quant_lightning_indexer_metadata
```

## 平台与实现

支持 DSL 0.8.0。主算子和 metadata 均通过 `get_platform_info(stream=torch.npu.current_stream(device_index))` 获取当前 stream 可用的 Cube 核数，包含 stream 核数配额。主算子和 metadata 应使用相同设备、相同的实际可用核数。同 stream 调用直接满足队列依赖；跨 stream 调用需通过事件等待或同步，确保 metadata 已生成。实际可用核数变化后重新生成 metadata。算子只查询配额，配额由调用方管理。metadata ABI 支持 1～36 个 Cube worker。

保留 Kimi 的 CP/MTP mask、MXFP8 MMAD、FP32 QK/逐 head FMA、CAST_ROUND BF16 转换、精确 uint16 radix TopK 和 LD 归约。长行使用 32K trunk 与历史 TopK 合并；当前没有启用 DeepSelect-dsl 伪随机 DMA 预剪枝。

N1=32 时，非空总 T 小于当前可用 Cube 核数使用 M128（4Q），否则使用 M256（8Q）；N=128、K=128。基本块按物理 T 与当前核数选择，与 padding 是否存在无关。

## Tensor 入口与 profiling

设备 kernel 名为 `Quant_lightning_indexer`。Q、K storage、weight、Q/K scale、临时和最终 TopK 输出以 Tensor 形式传入 host/kernel，不在 Torch 入口将主数据转成裸地址。内部输出按任务使用 Tensor 切片，LD 与完整任务保持独立的写回位置。

`ProfileSpec` 选择公开输入和输出：Q 为 `[T,32,128]`，K 为原始 PA_BBND `[blocks,page,1,128]`，Q scale 为 `[T,32,2,2]`，K scale 为 `[blocks,page,1,2,2]`。计算 storage 视图与用于 profiling 的原始 PA 视图共享存储，不复制 K 数据。返回索引 shape 为 `[T,1,topk]`；`return_value=False` 时 profiling 的分数视图为 `[0,1,topk]`，公开返回值仍为空 Tensor。CANN 的 op_summary 将空 Tensor 的 shape 单元显示为空，因此 seqused_q=None 和关闭分数返回时会看到空项。

## 固定性能看护用例

固定精度看护保留以下14条：原13个正式场景及B8/S8/K4K短LD场景。它们均在工程内的 `test_typical_case` 中，不依赖外部PT。共同参数为 N1=32、N2=1、D=128、TopK=2048、PA128、mask3、MXFP8、FP32 weight、return_value=False、seqused_q=None。单卡对比使用 CP world=1、rank=0，global causal end 与 seqused_k 相同。每请求 seqused_k 均为表中 S2。

| 组 | B | S1 | S2 |
|---|---:|---:|---:|
| 典型 decode | 1 | 8 | 128K |
| 典型 decode | 4 | 8 | 128K |
| 典型 decode | 8 | 8 | 128K |
| 典型 decode | 16 | 8 | 128K |
| 典型 prefill | 1 | 4K | 128K |
| 典型 prefill | 1 | 8K | 128K |
| 典型 prefill | 1 | 16K | 128K |
| 典型 prefill | 1 | 32K | 128K |
| 典型 prefill | 1 | 64K | 128K |
| 固定总 K 四场景 | 8 | 8 | 128K |
| 固定总 K 四场景 | 64 | 8 | 16K |
| 固定总 K 四场景 | 128 | 8 | 8K |
| 固定总 K 四场景 | 256 | 8 | 4K |
| 短 LD 场景 | 8 | 8 | 4K |

两组 B=8/S1=8/S2=128K 使用各自原始输入，分别保留。九个典型场景沿用种子 202610316088 的 make_case 输入并取非负 weight；四个固定总 K 场景使用共同的扁平 K/K scale 池和页表置换，每个 batch 的 Q 是共同 8 行输入的重复。回归必须核对完整输入哈希，并在修改前后使用同一输入及同一清 L2、采样协议。

## 精度测试

输入生成、独立 CPU Golden、结果校验和参数化用例都放在一个文件：
`test/quant_lightning_indexer/test_quant_lightning_indexer.py`。
不依赖外部 PT、临时脚本或其他仓库；直接在仓库根目录运行：

```bash
NPU_DEVICE_ID=0 python3 -m pytest test/quant_lightning_indexer -v
# 快速集合：排除标记slow的14条固定看护；不能代替正式性能精度验收。
NPU_DEVICE_ID=0 python3 -m pytest test/quant_lightning_indexer -v -m "not slow"
# 必跑：14个固定性能输入的全量精度看护（包含大prefill所有行）。
NPU_DEVICE_ID=0 python3 -m pytest test/quant_lightning_indexer -v -k typical_case
```

常规集合控制在 80 条以内，主算子单文件共72条，包含14条固定性能看护、20条确定种子的随机泛化，
以及空输入、TND padding、TopK/页/查询尾块、1M K、物理 PA stride 和 Native 动态序列长度等边界。
两组 B8/S8/K128K 分别保留，14个固定性能输入与原始归档保持逐Tensor哈希一致；短LD输入也直接由固定种子生成。

CPU Golden 按 Q/K 分块执行完整 FP32 QK、ReLU、逐 head FP32 FMA 和 BF16 CAST_ROUND，
检查大 prefill 的全部输出行和可见 K，避免生成整个 T×S2×N1 中间矩阵；不以抽样行代替验收。
CPU 支持融合 addcmul 时使用其执行 FP32 FMA，并用标量/SIMD 尾部的消减样例核验；否则回退到
FP64 乘加后转 FP32。误差阈值和 ASC 返回值复核口径不变，结构错误和有效 NaN/Inf 不放过。
True/False 两种 return_value 在每个 NPU 用例内部检查，不将其扩展成两倍的参数化用例。

## 迁移来源与验证范围

本实现整体替换原 DS4.1 MXFP4 QLI；当前使用 MXFP8、CP/MTP mask、TopK2048 和 cmp_ratio=1。
原 Kimi 实现已完成3000条随机精度回归；这属于迁移来源的验证，不表示本仓重命名版本已重新跑过3000条。
批量泛化脚本及日志保留在工程外，工程 test 不增加3000条扩展入口，当前主算子共72条，配套metadata接口检查7条，总数79条。
重命名后的 AICore/AICPU 需要重新编译，不能直接复用原 DS4.1 或旧 Kimi 名称的静态包。

## Native 入口

源码与配套 metadata 在 [Native 算子清单](../../net/native_package/operator_groups.toml)登记，Native 导出名为 `qli`。主模块及配套 metadata 会一并进入 Native 构建：

```bash
bash net/native_package/run-build.sh --list
bash net/native_package/run-build.sh --operator qli
```

构建环境与产物说明见 [Native 打包](../../net/native_package/README.md)。P/r/S 为运行时标量，导出配置由 `export_qli` 和可选 `CANNBOTDSL_QLI_PROFILES` 定义。

默认同时导出 `query_tile_rows=4/8`，分别覆盖 M128/M256，保持原有运行时按 T 和实际核数选择。
TopK2048、mask0/3、PA64/128、CP开关和两种Q切块共16条配置；mask0合并CP开关后为12种独立AICore编译配置，metadata仍为1个通用AICPU内核。
自定义 profile 未填写 `query_tile_rows` 时也覆盖4和8；填写时只接受整数4或8，可单独导出一种M。
这些配置不增加公开调用参数，核数、B/T/S2和TND padding状态仍不作为独立静态编译轴。

TND padding 不增加 `has_seqused_q` 静态编译或出包轴。`seqused_q` 使用允许长度为 0 的动态 TensorSpec；None 在 host 转为空 Tensor，设备程序根据 `seqused_q.shape[0] > 0` 选择有效长度。None、空 Tensor、非空 `[B]` Tensor 共用同一个二进制，Tensor 内的有效长度同样是动态值。引入 seqused_q 前的主算子与 AICPU metadata 二进制仍需成套重新构建，不能与本次源码混用。


## 通用 LD 短候选路径

短分片通过实际任务边界与逐行可见 K 长度判断，不依赖 B/S1/S2 白名单。
本地有效项不足 TopK 时直接输出全部有效索引和原始 uint16 分数键，跳过 history/radix 筛选。
LD 紧凑路径每片只写入和读取 `ceil(min(valid_len, topk)/16)*16` 项，最多保留 15 个对齐无效槽，
不再把每个短分片填充到完整 TopK。局部分数用于跨片比较，不因 `return_value=False` 而省略。

metadata 按本组首个有效 Q 的真实可见 K 数判断是否存在短片段；可见长度随 Q 行单调不减，
因此不需要逐行遍历，也不使用固定切块长度的经验阈值。CP 使用 global causal end 和本 rank
的 token 映射，非 CP 使用右下角对齐 mask，TND padding 使用有效 Q 长度。
LD 在每行重新计算各片有效长度，跳过零候选片段，候选池容量不足时保留当前 TopK 后继续追加。
长片段保留原合并路径；候选索引仍为请求内真实本地逻辑索引。

metadata Tensor 仍为 int32[1024]：LI 的 enable 字段 bit1/bit2 分别标记首/尾任务允许紧凑输出，
bit0 仍表示任务有效；LD 的 bit1 标记紧凑合并，LD 字段下标 7（第 8 项）记录首个生产核编号加一。
LI 字段下标 7（第 8 项）仍是原局部 workspace 偏移，两者含义不同。每个 query 的片段使用独立的 workspace。
本次 metadata 的 AICPU Args 增加 topk 字段，主算子与 metadata 必须成套重新出包。
打包脚本同时收集 `metadata_kernel.so`，包调用不依赖现场编译 metadata。
上述状态均为运行时数据，不新增静态编译轴，默认仍为 12 种独立 AICore 配置。

## 本次替换验证（2026-11-11）

DSL 0.8.0、NPU1、32 Cube/64 Vector：主算子58项快速精度和metadata 7项接口检查共65项通过。
源码README的None、空Tensor和padding三种调用全部通过，均检查return_value=False/True。
迁移阶段未运行的13项耗时典型场景，已在下述后续验收中补齐；3000条随机泛化尚未在重命名版本重跑。

## 性能场景精度补充验收（2026-11-11）

13个正式性能输入及B8/S8/K4K冻结输入共14例、130920行，全部通过全量CPU Golden和ASC返回值对照，两种return_value均验证。输入与原性能冻结PT逐Tensor哈希一致，沿用原容差；没有用抽样行代替验收。日志与逐case结果保存在工程外归档，test未增加批量泛化入口。

## 固定性能精度回归要求

`test_typical_case`的14条固定输入必须完整运行，不能用快速集合或随机用例替代。
现有CI正式精度阶段采用all模式，包含这些slow用例；不需要外部PT或其他仓库。
原有13条输入保持不变，新增短LD场景复用固定工作量输入构造器，物理池为256页。
CPU Golden必须从第0行连续检查到最后一行，缺行、跳行或提前结束会触发断言；
索引数量、唯一性、mask边界、分数、无效槽和两种return_value沿用既有检查与容差。
ASC全行对照作为工程外的验收补充，工程内独立CPU Golden不依赖ASC扩展。

在仓库根目录执行，日志示例保存在工程外：

```bash
LOG_DIR=../qli_typical_precision_logs
mkdir -p "$LOG_DIR"
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 NPU_DEVICE_ID=1 \
python3 -m pytest test/quant_lightning_indexer/test_quant_lightning_indexer.py \
    -k test_typical_case -vv --junitxml="$LOG_DIR/pytest.xml" \
    > "$LOG_DIR/pytest.log" 2>&1
```

设备1只是示例，应按实际可用设备选择。命令应收集并执行14条固定看护，正式验收不加 `-m "not slow"`。
本次只固定性能用例，不把3000条批量泛化逻辑加入test。

本次看护检查：14个固定输入逐Tensor哈希与原性能数据一致，新增短LD及15项相关边界回归共16项通过。原有13例刚完成的全量CPU/ASC PASS仍对应同一算子和同一数值Golden；本次未重复运行大prefill，未放宽容差。
