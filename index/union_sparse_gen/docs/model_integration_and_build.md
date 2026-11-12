# UnionSparseGen 模型接入、编译安装与调用指南

> 适用接口：本期限定block_shape=[1,128]/W8/mask0/1/layout4/sorted=true/residual0。
> 本文的构建命令在 Linux NPU 主机执行。本轮不修改模型路由；未满足本期属性集合的模型输入不能直接调用。
> 算法与资源见 [完整详设](design.md)，接口事实来源见 [输入契约](aclnnUnionSparseGen.md)。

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

## 3. 公共Python调用：CPU长度已知

```python
import os
import torch
import torch_npu
os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.environ["USG_VENDOR"]
import cann_ops_nn_custom as ops
idx = torch.tensor([[[0,2],[0,-1],[1,2]]], dtype=torch.int32, device="npu:0")
count = torch.tensor([[2,1,2]], dtype=torch.int32, device="npu:0")
cuq = torch.tensor([0,3], dtype=torch.int32)
cukv = torch.tensor([0,259], dtype=torch.int32)
ui, uc, mask = ops.union_sparse_gen(idx,count,cuq,cukv)
assert ui.cpu().tolist() == [[[0,1,2]]]
assert uc.cpu().tolist() == [[3]]
assert torch.equal(mask[0,0,:128].cpu(), torch.full((128,),3,dtype=torch.int32))
assert torch.equal(mask[0,0,128:256].cpu(), torch.full((128,),4,dtype=torch.int32))
assert mask[0,0,256:259].cpu().tolist() == [5,4,4]
assert not mask[0,0,259:].cpu().any()
```

默认block_shape=[1,128]/W8，三个INT32输出逐位比较。CPU长度检查和H2D发生在公共入口，公共入口计时须包含这些成本。
上例Q3/KV259，右下对齐可见长度为257/258/259；输入均是显式选择，算子不追加未选块。

## 4. 固定槽位调用

```python
idx = torch.full((1,32,2),7,dtype=torch.int32,device="npu:0")
idx[:,:3] = 0
idx[:,16:25] = 2
count = torch.full((1,32),2,dtype=torch.int32,device="npu:0")
usedq = torch.tensor([3,9],dtype=torch.int32)
usedkv = torch.tensor([257,1024],dtype=torch.int32)
out = ops.union_sparse_gen(idx,count,seq_used_q=usedq,seq_used_kv=usedkv)
# 不传cuQ：B2、Sq16，两个请求从第0/16行开始，G3/Lmax8/U8。
assert [list(t.shape) for t in out] == [[1,3,8],[1,3],[1,3,1024]]
```

padding行不会参与；不能用有效长度的累加值3定位第二个请求。等价前缀cuQ=[0,16,32]
加相同seqUsed应给出三个完全相同的输出。固定模式两侧seqUsed必传，兼容cuKV只检查描述符、忽略内容。

## 5. 长度已在NPU：低层入口

```python
g, lmax = 3, 8  # 调用方已有CPU元数据推导，不能从NPU长度同步回读来推导。
out = torch.ops.cann_ops_nn.union_sparse_gen_launch(
    idx,count,None,None,usedq.npu(),usedkv.npu(),
    block_shape=[1,128],union_size=8,mask_type=1,
    is_input_idx_sorted=True,residual_block_mode=0,
    totalq_union_num=g,max_logical_blocks=lmax)
```

G=sum ceil(effectiveQ/8)，Lmax=max(1,max ceil(effectiveKV/128))，U=min(8K,Lmax)。
低层必须传真实G/Lmax，不能传T/8。max属性的所有INT64数值都忽略，也不能补齐缺失实际长度。
旧G关键字不保留别名，本轮block_shape合并后属性位置变更；调用方、Torch和OPP须统一版本重编译。

## 6. ACLNN与模型适配

直接ACLNN调用、前缀和固定槽位C++示例见[正式接口](aclnnUnionSparseGen.md)。
GetWorkspaceSize构造执行计划，第二阶段在指定stream执行；输出按G/Lmax/U分配，不能手动缩小容量。
INT32长度及地址/字节约束须满足，ACLNN不在Host回读Device长度内容。

接入方负责准备本期的有序显式列表及准确count，保留原始请求边界。Step的外部追加当前区域行为
须按模型语义保留；但原先Y8调用不属于本期Y128集合。原始Qwen Y4无序TopK、隐式尾块也不属于本期能力，
不能仅换参数强行接入。本轮不改FIA/GBSA路由、decode或MTP，不新增长度/块ID重解释。

下游Union GBSA的mask_mode=3是消费exactMask的契约，与Union自身mask_type=1不同。
消费者必须另行确认Y128和输出布局支持；本轮前处理测试不作为attention端到端结论。

## 7. 验证和性能复现

ATK交付及命令见[tests/st/aclnnUnionSparseGen](../tests/st/aclnnUnionSparseGen/README.md)，本期固定200项七类泛化，三个完整输出使用equal精度标准。
性能基线全部由NPU小算子执行，不调用Union，不把逻辑移到CPU。数据构造、H2D及CPU参考在计时外，
基于实际长度的定位、去重、membership和mask计算全部计时。
先确认小算子输出正确，再在同输入下测warmup5/repeat50/3组正反窗口，保留占用检查和输入SHA。
当前结果、包身份、未验证项见[验证摘要](../tests/st/aclnnUnionSparseGen/validation_report.md)，历史报告不冒充新接口验收。

旧causal接入须显式传mask_type=1；新默认0表示非因果，仍保留membership和有效KV边界。X/Y合并为block_shape=[1,128]后须重新编译调用方并配套安装算子包。
