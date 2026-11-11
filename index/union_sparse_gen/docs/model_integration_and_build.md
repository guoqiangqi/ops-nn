# UnionSparseGen 模型接入、编译安装与调用指南

> 适用实现基线：`29602ee5f1555ee38756362232f01a6206ba7677`，PR：[ops-nn !14010](https://gitcode.com/cann/ops-nn/merge_requests/14010)。
> 本文的构建命令在 Linux NPU 主机执行。Step/Qwen 适配片段说明接入契约，不修改模型路由。
> 算法与资源见 [完整详设](design.md)，接口事实来源见 [输入契约](qwen_input_contract.md)。

## 1. 接入前准备

需要匹配目标设备的 CANN、编译器、Python、PyTorch、torch_npu，以及可用的 C++ 编译环境、
Python 开发头文件、ninja、build。激活已配置好 torch/torch_npu 的独立环境后再构建Torch扩展。
不要在不同Torch ABI、Python版本或CPU架构之间直接复用已经编译的JIT模块。

本轮验证环境为 A2/Ascend910B+CANN9.2.0、A5/Ascend950PR+CANN9.2.0-beta.2。
这不是对所有CANN/Torch组合的兼容承诺。记录实际环境：

```bash
npu-smi info
python3 -c 'import sys,torch,torch_npu; print(sys.version); print(torch.__version__); print(torch_npu.__version__)'
git rev-parse HEAD
```

从包含上述实现基线的PR来源分支取得源码：

```bash
git clone --branch feat/union-sparse-gen-a2-a5-20261109 \
  https://gitcode.com/bartonfang/ops-nn.git usg-src
cd usg-src
export USG_REPO="$PWD"
git rev-parse HEAD
```

A2/A5或基线/候选分别使用独立源码构建目录、安装目录和JIT缓存。
同一源码目录不并发切换SoC或普通/插桩构建，避免共享CMake缓存或安装产物。

## 2. 构建与隔离安装

以下以A2为例；A5将SOC改为ascend950，并切换到与该构建对应的CANN环境。

```bash
export USG_SOC=ascend910b
export USG_CANN_ROOT=/usr/local/Ascend/cann-9.2.0
# A5示例：
# export USG_SOC=ascend950
# export USG_CANN_ROOT=/usr/local/Ascend/cann-9.2.0-beta.2
source "$USG_CANN_ROOT/set_env.sh"

export USG_WORK="$HOME/usg_runs/$(date +%Y%m%d_%H%M%S)_${USG_SOC}"
export USG_INSTALL="$USG_WORK/opp"
export USG_PY="$USG_WORK/python"
mkdir -p "$USG_WORK" "$USG_PY" "$USG_WORK/jit"

bash build.sh --pkg --ops=union_sparse_gen --soc="$USG_SOC" \
  --vendor_name=custom_nn -j16
bash "build_out/cann-ops-nn-custom_nn_linux-$(uname -m).run" \
  --quiet --nox11 --install-path="$USG_INSTALL"
source "$USG_INSTALL/vendors/custom_nn_nn/bin/set_env.bash"

bash build.sh --torch_extension --ops=union_sparse_gen --vendor_name=custom -j8
# 确认build_out只存在本次构建的目标wheel后安装到新的隔离目录。
python3 -m pip install --no-deps --target="$USG_PY" \
  build_out/cann_ops_nn_custom-*.whl

export USG_VENDOR="$USG_INSTALL/vendors/custom_nn_nn"
export ASCEND_CUSTOM_OPP_PATH="$USG_VENDOR"
export LD_LIBRARY_PATH="$USG_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$USG_PY:$USG_REPO/index/union_sparse_gen/tests:${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="$USG_WORK/jit"
export MAX_JOBS=8
```

`--vendor_name=custom_nn` 的OPP实际安装到 `vendors/custom_nn_nn`；
选择性Torch构建的 `--vendor_name=custom` 导出模块 `cann_ops_nn_custom`。
完整仓库安装可能导出 `cann_ops_nn`，以实际wheel为准，不能同时加载两份同名算子schema。

已有完整依赖缓存时，可按仓库构建选项传入 `--cann_3rd_lib_path=/绝对路径`。
源码、依赖和SDK必须配套；构建失败先检查依赖准备/网络/头文件，不能把旧安装包当作本次构建成功。

首次调用会编译并加载C++桥接模块，属于初始化成本。热调用通过原生PrivateUse1后端执行。
不应把首次JIT耗时计入稳态算子性能；版本切换时使用新的JIT目录。

### 2.1 选择设备与核对安装身份

先选健康、无其它作业的物理卡；以下0仅为示例：

```bash
export USG_DEVICE=0
npu-smi info -t health -i "$USG_DEVICE"
npu-smi info -t proc-mem -i "$USG_DEVICE"
export ASCEND_RT_VISIBLE_DEVICES="$USG_DEVICE"
# 设置后，Python/ACLNN示例使用可见设备中的逻辑device0。

find "$USG_VENDOR" -type f \
  \( -name '*.o' -o -name libcust_opapi.so -o -name libcust_opmaster_rt2.0.so \) \
  -print0 | sort -z | xargs -0 sha256sum > "$USG_WORK/binary_SHA256.txt"
```

记录wheel的SHA、源码commit、CANN/Torch版本、设备型号、实际vendor路径。
若进程启动或导入torch_npu后覆盖了vendor环境，应在导入自定义模块前恢复选择的
ASCEND_CUSTOM_OPP_PATH。后续示例明确执行该步骤。

## 3. 第一次Python调用：完整输出自检

先用小规格确认包、长度、无序输入和补尾契约。以下代码可保存为 `smoke_union.py` 执行。
输入为H=1、Q=8、KV=19、Y4、W8、K3，seqUsedKv提供PA风格实际KV长度。

```python
import os
import torch
import torch_npu  # noqa: F401

os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.environ["USG_VENDOR"]
import cann_ops_nn_custom as ops
from golden import build_union_sparse_gen

idx_cpu = torch.tensor([[[2, 0, 1]] * 8], dtype=torch.int32)
count_cpu = torch.full((1, 8), 3, dtype=torch.int32)
cu_q_cpu = torch.tensor([0, 8], dtype=torch.int32)
used_kv_cpu = torch.tensor([19], dtype=torch.int32)

idx = idx_cpu.npu()
count = count_cpu.npu()
attrs = dict(block_x=1, block_y=4, union_size=8, mask_type=1,
             layout_sparse_pattern=4, is_input_idx_sorted=False,
             residual_block_mode=1)
actual = ops.union_sparse_gen(
    idx, count, cu_q_cpu, seq_used_kv=used_kv_cpu, **attrs
)
expected = build_union_sparse_gen(
    idx_cpu, count_cpu, cu_q_cpu, seq_used_kv=used_kv_cpu,
    block_y=4, union_size=8, is_input_idx_sorted=False, residual_block_mode=1,
)
for got, want in zip(actual, (expected.union_sparse_idx,
                             expected.union_sparse_count, expected.exact_mask)):
    assert got.dtype == torch.int32
    torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)
assert actual[0].cpu().tolist() == [[[0, 1, 2, 3, 4]]]
assert actual[1].cpu().tolist() == [[5]]
assert actual[2].shape == (1, 1, 20)
print("UnionSparseGen full-output smoke passed", [tuple(t.shape) for t in actual])
```

```bash
python3 smoke_union.py
```

CPU标杆只用于验证，不放入模型计时区间。比较三个完整int32输出，不能只检查count或抽样mask。

## 4. 模型适配：先确定输入契约

| 接入项 | Step保留现有行为 | Qwen接入 |
|---|---|---|
| block ID来源 | 模型已有显式列表，保留当前区域追加 | 索引器选中的完整块部分 |
| 常用blockY / unionSize | Y8 / W8 | Y4 / W8 |
| sorted | 确认追加后有效前缀有序时true | 无序TopK时false |
| residualBlockMode | 0 | 1 |
| 请求边界 | 原始请求的cuQ与有效长度 | 同左，不按query伪造请求 |
| KV为PA布局 | 提供实际seqUsedKv | 必须提供实际seqUsedKv |

这些是调用参数，不是kernel内Step/Qwen模式开关。Y必须匹配生产方块粒度与下游block_size，
不能改变Y后直接复用旧块ID；W变化也需确认下游消费能力。

### 4.1 共同输入准备

1. sparseIdx 为 `[H,T,K]` 连续int32 NPU tensor，sparseCount为 `[H,T]`，同设备。
2. count给出每行有效前缀长度，与存储K区分。正常生产方应保证 `0<=count<=K`。
   kernel钳制count是边界保护，不代表调用方可以随意填写count。
3. count之外的padding不参与排序或并集；不把非负padding计入有效前缀。
4. cuQ提供拼接存储边界，其末值与T一致；有效Q长度可由seqUsedQ缩短，不移动存储起点。
5. seqUsedQ/seqUsedKv可独立提供。PA接入可省cuKV，但必须有seqUsedKv。
6. maxQSeqlen/maxKvSeqlen有对应长度tensor时数值完全忽略，不能补齐缺失的实际长度。
7. H按生产方稀疏pattern的head语义设置。GQA的Q heads与KV heads不相同，
   不应无依据地将一份pattern复制到所有Q head。

### 4.2 Step

保留模型已有 `_append_current_region` 所定义的选择集合，再调用：

```python
# step_idx、step_count已由原接入层完成当前区域追加。
# cu_q_cpu、cu_kv_cpu及可选used_*_cpu来自同一批请求的CPU可见元数据。
union_idx, union_count, exact_mask = ops.union_sparse_gen(
    step_idx, step_count, cu_q_cpu, cu_kv_cpu,
    seq_used_q=used_q_cpu, seq_used_kv=used_kv_cpu,
    block_x=1, block_y=8, union_size=8, mask_type=1,
    layout_sparse_pattern=4,
    is_input_idx_sorted=True, residual_block_mode=0,
)
```

只有确认追加后的有效前缀非降序，才传sorted=true；若生产方改变了顺序，可用sorted=false、mode0。
mode1只补不完整尾块，不能代替Step“当前块完整时也可能需要强制选中”的模型规则。
迁移时对同一份追加后的输入比较新旧三个完整输出，确认选择集合、padding和mask位均一致。

### 4.3 Qwen

Qwen给Union的输入是完整块ID列表。若compact buffer同时包含完整块区和尾部token-ID区，
使用生产方明确给出的完整块槽位范围及对应count；不能把整个compact最后一维直接当作K。
以下为适配模板，前提是生产方将完整块ID放在前 `complete_block_slots` 列：

```python
block_idx = compact[..., :complete_block_slots].to(torch.int32).contiguous()
block_count = complete_block_count.to(device=block_idx.device, dtype=torch.int32).contiguous()
assert block_count.shape == block_idx.shape[:2]

union_idx, union_count, exact_mask = ops.union_sparse_gen(
    block_idx, block_count, cu_q_cpu,
    seq_used_q=used_q_cpu, seq_used_kv=used_kv_cpu,
    block_x=1, block_y=4, union_size=8, mask_type=1,
    layout_sparse_pattern=4,
    is_input_idx_sorted=False, residual_block_mode=1,
)
```

`complete_block_slots`及count必须来自该索引器的真实布局，不固定假设为512，不把token ID统一除以Y猜测块ID。
若compact物理布局不同，应只调整提取逻辑，保持Union输入契约。
mode1内部按query计算 `V=effectiveKV-effectiveQ+qLocal+1`，只在V>0且V%Y非0时补入尾块。
它不重现某些旧wrapper“满512后替换最后一块”的容量策略；如模型仍需要该策略，需在生产方明确处理。

若将每个query包装成独立请求，会改变分组、G和causal关系。必须沿用原请求边界，
让组内最多8个query参与同一并集。推理引擎的decode、MTP或FIA/GBSA路由保持模型自身约定。

## 5. 正式Torch入口：长度已在设备上时

公共入口会校验CPU长度并转换为NPU tensor，适合接入与验证。
热路径已有设备长度且已有可信CPU几何时，可使用正式入口，避免重复的长度封送。

以第3节小例为例：

```python
cu_q_npu = cu_q_cpu.to(device=idx.device, dtype=torch.int32).contiguous()
used_kv_npu = used_kv_cpu.to(device=idx.device, dtype=torch.int32).contiguous()
G = 1
Lmax = 5
formal = torch.ops.cann_ops_nn.union_sparse_gen_launch(
    idx, count, cu_q_npu, None, None, used_kv_npu,
    block_x=1, block_y=4, union_size=8, mask_type=1,
    max_q_seqlen=-1, max_kv_seqlen=-1, layout_sparse_pattern=4,
    is_input_idx_sorted=False, residual_block_mode=1,
    num_q_union_groups=G, max_logical_blocks=Lmax,
)
for got, want in zip(formal, actual):
    torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0)
```

选择性wheel模块名为cann_ops_nn_custom，但正式schema命名空间仍是
`torch.ops.cann_ops_nn`。不要把该命名空间替换成包名。

G、Lmax在调用前由相同CPU有效长度计算：

```text
G = sum_b ceil(effectiveQ[b]/W)
Lmax = max(1,max_b ceil(effectiveKV[b]/Y))
U = min(W*(K+residualMode),Lmax)
```

不传手动U。正式入口不回读NPU长度检查提示值，调用方必须保证G/Lmax与设备长度一致。
maxQ/maxKV不是这两个几何提示，也不能用KV存储页容量代替实际有效KV计算Lmax。

## 6. ACLNN/C++接入

完整可编译示例为
[examples/test_aclnn_union_sparse_gen.cpp](../examples/test_aclnn_union_sparse_gen.cpp)，
它包含device/stream、tensor创建、输出读取和资源释放。

```bash
bash build.sh --run_example union_sparse_gen eager cust \
  --soc="$USG_SOC" --vendor_name=custom_nn
```

外部C++工程需使用本次安装包的头文件和 `op_api/lib` 中的库，运行时绑定同一vendor。
核心调用顺序如下；tensor/stream等变量的初始化见完整示例：

```cpp
// 调用方先从CPU有效长度得到G/Lmax，再自动计算U并分配三个输出。
// 不同请求可能有不同长度，G是各请求ceil(Q/W)之和。
uint64_t workspaceBytes = 0;
aclOpExecutor* executor = nullptr;
aclnnStatus status = aclnnUnionSparseGenGetWorkspaceSize(
    sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv,
    blockX, blockY, unionSize, true,
    maxQSeqlen, maxKvSeqlen, 4, isInputIdxSorted, residualBlockMode,
    G, Lmax, unionSparseIdx, unionSparseCount, exactMask,
    &workspaceBytes, &executor);
// 检查status；按workspaceBytes分配workspace，0字节时无需分配。
status = aclnnUnionSparseGen(workspace, workspaceBytes, executor, stream);
// 检查status；验证时同步stream再读回结果，资源使用完成后释放。
```

输出都是int32 ND：idx `[H,G,U]`、count `[H,G]`、mask `[H,G,U*Y]`。
A5的workspace返回值可能包含SDK库工作区，即使Union不创建用户GM排序中间结果也必须按返回值分配。
两阶段调用的完整签名、可选指针和返回码见 [ACLNN API](aclnnUnionSparseGen.md)。
旧UnionSparseMeta名称、旧参数位置和手动容量不能直接沿用，新旧库/头文件不能混合链接。

## 7. A5 Union GBSA对接

本轮联调固定下游 PR15473 commit：
`2b5294c774d2f5ec8754229405c005e54da53efa`。
需要取得并编译包含该Union消费支持的下游包，记录其commit和二进制SHA；
PR持续更新时，不能只记录“用了最新PR”。这里不声称该固定版本等同于未来主干接口。

本轮模型联调覆盖Y4/Y8、W8。Union独立支持W16/32与Y16/128，不自动构成下游对应规格已验收的证据。
A2当前完成Union前处理独立验证，没有本轮Union GBSA端到端验收结论。

### 7.1 绑定两个算子的实际安装包

Union与下游GBSA分别安装时，配置两个vendor及两个wheel路径。下列变量填实际安装结果，
GBSA的vendor/module名由其构建配置决定，不固定为某个测试包名称：

```bash
export USG_GBSA_VENDOR=/absolute/path/to/gbsa/install/vendors/actual_vendor
export USG_GBSA_PY=/absolute/path/to/gbsa/python
export USG_GBSA_PYTHON_MODULE=actual_gbsa_export_module
export ASCEND_CUSTOM_OPP_PATH="$USG_VENDOR:$USG_GBSA_VENDOR"
export LD_LIBRARY_PATH="$USG_VENDOR/op_api/lib:$USG_GBSA_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$USG_PY:$USG_GBSA_PY:$USG_REPO/index/union_sparse_gen/tests:${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="$USG_WORK/jit_joint"
```

在导入torch_npu后、导入两个自定义模块前恢复这两个vendor的路径；
下面的gbsa别名供本节对接片段使用：

```python
import os
import importlib
import torch_npu
os.environ["ASCEND_CUSTOM_OPP_PATH"] = (
    os.environ["USG_VENDOR"] + ":" + os.environ["USG_GBSA_VENDOR"]
)
import cann_ops_nn_custom as ops
gbsa = importlib.import_module(os.environ["USG_GBSA_PYTHON_MODULE"])
```

核对两个包分别导出的API头文件、host/kernel和实际动态库，不把系统内置GBSA或旧JIT模块
误当作固定PR版本。普通单算子smoke仍可使用第3节只绑定Union的环境。

### 7.2 参数转换

| 位置 | sorted / residual | 解释 |
|---|---|---|
| Qwen→Union | false / 1 | Union内部补不完整尾块 |
| Step→Union | true / 0，前提是输入有序 | 保留Step已有显式列表 |
| Union→GBSA | residual_block_mode=0 | 完整并集与exactMask已表达选中关系，不再次隐式补尾 |

GBSA使用 `mask_mode=3, is_consistent_topk=False, softmax_precision=0`。
Metadata和Attention必须使用同一份union_idx/count，exact_mask作为attention的attn_mask。
实际块数使用union_count，不能把静态容量U当作每组实际count。
PA场景提供实际seqUsedKv、真实block_table和与KV缓存匹配的页大小；
Union的block ID仍是逻辑稀疏块号，不能预先改成PA物理页号。

### 7.3 接入片段

以下是已经准备好Q/K/V与PA页表时的对接片段，变量由模型提供。
`gbsa` 为所安装下游wheel导出的模块；本轮测试包使用独立vendor/module命名，
实际工程应按自身包名导入，不把测试环境的包名作为公开接口约定。

```python
# qn: [T,Hq,D]；kn/vn: 下游PA_BBND布局；block_table按模型缓存管理器提供。
# cu_q_cpu与used_*_cpu必须与Union调用对应同一批请求。
# GBSA长度dtype按其API准备；本轮固定版本使用NPU int64前缀和。
common = dict(
    cu_seqlens_q=cu_q_cpu.long().to(qn.device),
    cu_seqlens_kv=None,
    seqused_q=used_q_cpu.to(qn.device) if used_q_cpu is not None else None,
    seqused_kv=used_kv_cpu.to(qn.device),
    layout_q="TND", layout_kv="PA_BBND", layout_sparse_pattern=4,
    mask_mode=3, quant_mode=0, softmax_precision=0,
    win_left=-1, win_right=-1, residual_block_mode=0,
    is_consistent_topk=False,
)
meta = gbsa.generic_block_sparse_attention_metadata(
    union_idx, union_count, Hq, Hkv, D, [1, block_y],
    max_seqlen_q=max_q_storage_capacity,
    max_seqlen_kv=max_kv_page_capacity,
    **common,
)
output, lse = gbsa.generic_block_sparse_attention(
    qn, kn, vn, union_idx, union_count, [1, block_y],
    metadata=meta, block_table=block_table, attn_mask=exact_mask,
    softmax_scale=D**-0.5, return_softmax_lse=True,
    **common,
)
```

GBSA中的容量属性不能套用于Union：Union的max属性在有合法长度tensor时数值被忽略，分别按各自API准备。
不要只因名称相似，就把Union maxKvSeqlen当作PA缓存容量传给Metadata。
本轮测试PA页大小为128，并用非恒等物理页表验证逻辑块和物理页映射。

### 7.4 接入验收

1. 对相同输入，将三个Union输出与独立CPU标杆逐位比较，包含padding和bit31。
2. 用实际Union输出和CPU参考输出分别生成GBSA Metadata，二者逐位比较。
3. 用独立token可见集合计算FP32 attention参考；BF16输出按下游既有标准检查O/LSE。
4. 覆盖partial group、变长/空请求、PA页表、完整块边界、count0补尾、GQA和K512。
5. 小规模检查所有有效query；大规模若采样，记录固定样本与覆盖范围，不能称为整网全量验证。

## 8. 算子回归、性能与内存预估

### 8.1 当前算子测试集合

普通环境已有完整cann_ops_nn导出时可直接pytest；选择性wheel可按下列方式显式绑定测试导入。
历史mode0迁移审计还需要冻结c41的CPU golden快照：

```bash
# 如有迁移审计资产，设置为冻结快照的绝对路径。
# export USM_OLD_GOLDEN=/absolute/path/golden_c41.py
python3 - <<'PY'
import os, sys
import torch_npu
os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.environ["USG_VENDOR"]
import cann_ops_nn_custom as ops
sys.modules["cann_ops_nn"] = ops
import pytest
raise SystemExit(pytest.main(["-q", "index/union_sparse_gen/tests",
                             "--junitxml=" + os.environ["USG_WORK"] + "/pytest.xml"]))
PY
```

本轮带冻结快照的完整集合为486项、0失败/跳过。
没有USM_OLD_GOLDEN时，`test_old_default_contract` 会跳过迁移审计；
应如实记录跳过，不能将此运行写为486项零跳过。C++ host GTest另按仓库UT构建方式执行。

### 8.2 完整前处理流水线性能

```bash
# A2精确FP32外部排序参照，仅在ID和sentinel都能精确表示的范围运行。
python3 index/union_sparse_gen/tests/bench_qwen_pipeline.py \
  --q 16384 --kv 16384 --top-k 512 --pattern random \
  --sort-dtype float32 --out "$USG_WORK/qwen_forward.json"
python3 index/union_sparse_gen/tests/bench_qwen_pipeline.py \
  --q 16384 --kv 16384 --top-k 512 --pattern random \
  --sort-dtype float32 --reverse --out "$USG_WORK/qwen_reverse.json"
# A5使用--sort-dtype int32；另外覆盖overlap和Q2048/KV262144。
```

计时包含外部过滤、补尾、排序和有序Union的完整成本，比较融合Union。
该脚本固定seed20261109，最新50规格矩阵使用seed20261110，两者分开留证，不混为同输入对照。
沿用warmup5/repeat50/3组、固定seed与输入SHA、正反窗口；
公共入口含CPU长度处理与封送，应与正式入口分别记录。
每种构建使用独立vendor和JIT缓存，先完成完整输出比较，再进入计时。
短任务受host频率、CPU绑定和其它作业影响时先做同二进制A/A校准。

模型是否启用Union应比较包含Metadata与Attention的完整链路。
本轮长KV低重叠合成case曾出现完整链路约+35%的耗时增加，不能由前处理变快推断整网必然变快。

### 8.3 输出内存

对H/G/U/Y：

```text
idx_bytes   = 4*H*G*U
count_bytes = 4*H*G
mask_bytes  = 4*H*G*U*Y
```

H1/Q=KV16384/Y4/W8/K512/mode1，G2048、U4096，仅mask就占128MiB，三输出约160MiB。
多head按H线性增长。先做Meta/容量计算再分配大规格；不能以实际overlap高为由少分配输出槽位。
内存不足时按模型允许的请求/批次管理策略调整接入，不能手动缩U或丢选中块。

## 9. 常见问题

| 现象 | 核查与处理 |
|---|---|
| 找不到union_sparse_gen | wheel导出名、PYTHONPATH、是否装到正确Python环境 |
| torch.ops下找不到算子 | 先导入匹配wheel；schema命名空间为cann_ops_nn，不是custom包名 |
| undefined symbol或头文件参数数目不符 | 旧ABI/库或JIT缓存混用；重新编译调用方并使用独立安装/cache |
| 运行仍是旧key或旧性能 | 核对实际vendor、host/kernel/wheel SHA；增量覆盖源码后确认host对象确实重编译 |
| count正确但mask错误 | 同时比较完整idx/mask；检查query请求边界、右下对齐causal和Y |
| mode1缺少当前完整块 | mode1只自动补不完整块；完整块由显式输入决定 |
| idx合法但某块mask全0 | mode0允许causal裁剪后全零块保留在并集中 |
| W32出现负mask | bit31是int32位模式，比较uint32位或完整int32结果 |
| 某些测试skip | 查看冻结旧golden等可选审计资产，不将skip算作通过 |
| 第一次调用慢 | JIT和初始化；单独记录冷启动，稳态计时先warmup |
| NPU调用等待异常 | 保存输入/源码/二进制身份，用同二进制对照及健康空闲卡定位；不停止其它用户作业 |
| 950PR initcheck出现UB提示 | 工具不支持完整UB检查；独立审查初始化/同步，不能屏蔽其它空间错误 |

当前完整验证、已知性能差异和工具限制见 [验证报告](validation.md)。
