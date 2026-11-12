# UnionSparseGen Model Integration, Build, and Invocation Guide

> This release supports block_shape=[1,128]/W8/mask0/1/layout4/sorted=true/residual0 only.
> Run build commands on a Linux NPU host. Model routing is not changed. Inputs outside the supported set
> cannot call the operator directly. See the [design](design_en.md) for algorithms/resources and the
> [input contract](aclnnUnionSparseGen.md) for interface details.

## 1. Prerequisites

Use CANN, compiler, Python, PyTorch, and torch_npu versions compatible with the target device. A C++ build
environment, Python development headers, ninja, and build are required. Activate an isolated environment
with torch/torch_npu before building the Torch extension. Do not reuse compiled JIT modules across Torch
ABIs, Python versions, or CPU architectures.

Validated environments are A2/Ascend910B with CANN9.2.0 and A5/Ascend950PR with CANN9.2.0-beta.2. This is
not a compatibility guarantee for every CANN/Torch combination. Record the actual environment:

```bash
npu-smi info
python3 -c 'import sys,torch,torch_npu; print(sys.version); print(torch.__version__); print(torch_npu.__version__)'
git rev-parse HEAD
```

Obtain the PR source branch containing this implementation:

```bash
git clone --branch feat/union-sparse-gen-a2-a5-20261109 \
  https://gitcode.com/bartonfang/ops-nn.git usg-src
cd usg-src
export USG_REPO="$PWD"
git rev-parse HEAD
```

Use separate source/build directories, installations, and JIT caches for A2/A5 and baseline/candidate.
Do not concurrently switch SoC or normal/instrumented builds in one source tree: CMake caches and build
outputs can otherwise be shared accidentally.

## 2. Build and isolated installation

The following builds A2. For A5, change the SoC to ascend950 and use its matching CANN environment.

```bash
export USG_SOC=ascend910b
export USG_CANN_ROOT=/usr/local/Ascend/cann-9.2.0
# A5 example:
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
# Confirm build_out contains only the intended wheel, then install to the new isolated directory.
python3 -m pip install --no-deps --target="$USG_PY" \
  build_out/cann_ops_nn_custom-*.whl

export USG_VENDOR="$USG_INSTALL/vendors/custom_nn_nn"
export ASCEND_CUSTOM_OPP_PATH="$USG_VENDOR"
export LD_LIBRARY_PATH="$USG_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$USG_PY:$USG_REPO/index/union_sparse_gen/tests:${PYTHONPATH:-}"
export TORCH_EXTENSIONS_DIR="$USG_WORK/jit"
export MAX_JOBS=8
```

The OPP built with `--vendor_name=custom_nn` installs under `vendors/custom_nn_nn`. The selective Torch
build with `--vendor_name=custom` exports `cann_ops_nn_custom`. A full repository installation may export
`cann_ops_nn`; inspect the actual wheel and do not load two definitions of the same operator schema.

With a complete dependency cache, the repository build accepts `--cann_3rd_lib_path=/absolute/path`.
Source, dependencies, and SDK must match. Diagnose dependency preparation, network, and headers first if a
build fails. An older installed package is not evidence that the new build succeeded.

The first call compiles and loads the C++ bridge. Warm calls use the native PrivateUse1 backend. First-call
JIT time is initialization cost and must not be included in steady-state timing. Use a fresh JIT directory
when changing versions.

### 2.1 Select a device and verify installation identity

Choose a healthy physical card with no other jobs. Card 0 below is only an example:

```bash
export USG_DEVICE=0
npu-smi info -t health -i "$USG_DEVICE"
npu-smi info -t proc-mem -i "$USG_DEVICE"
export ASCEND_RT_VISIBLE_DEVICES="$USG_DEVICE"
# Python and ACLNN examples now use logical device 0 in the visible-device set.

find "$USG_VENDOR" -type f \
  \( -name '*.o' -o -name libcust_opapi.so -o -name libcust_opmaster_rt2.0.so \) \
  -print0 | sort -z | xargs -0 sha256sum > "$USG_WORK/binary_SHA256.txt"
```

Record the wheel SHA, source commit, CANN/Torch versions, device model, and actual vendor path. If process
startup or torch_npu import overwrites the vendor environment, restore ASCEND_CUSTOM_OPP_PATH before
importing the custom module, as in the following example.

## 3. Public Python API with CPU-visible lengths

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

Y128/W8 are defaults. Compare all three INT32 outputs bit for bit. CPU length checking and H2D transfers
occur inside the public entry, so timing that entry must include those costs. For Q3/KV259, bottom-right
causal alignment gives visible lengths 257/258/259. The example uses explicit selections; the operator
does not add unselected blocks.

## 4. Fixed-slot invocation

```python
idx = torch.full((1,32,2),7,dtype=torch.int32,device="npu:0")
idx[:,:3] = 0
idx[:,16:25] = 2
count = torch.full((1,32),2,dtype=torch.int32,device="npu:0")
usedq = torch.tensor([3,9],dtype=torch.int32)
usedkv = torch.tensor([257,1024],dtype=torch.int32)
out = ops.union_sparse_gen(idx,count,seq_used_q=usedq,seq_used_kv=usedkv)
# Without cuQ: B2/Sq16, requests start at rows 0/16, and G3/Lmax8/U8.
assert [list(t.shape) for t in out] == [[1,3,8],[1,3],[1,3,1024]]
```

Padding rows do not participate. The second request starts at 16, not at the accumulated effective length 3.
An equivalent cuQ=[0,16,32] call with the same seqUsed tensors must produce three identical outputs.
Without cuQ, both seqUsed tensors are required. A supplied cuKV is descriptor-checked but its contents
are ignored in fixed-slot mode.

## 5. Low-level entry with lengths already on NPU

```python
g, lmax = 3, 8  # Derived from existing CPU metadata, not by synchronously reading NPU lengths.
out = torch.ops.cann_ops_nn.union_sparse_gen_launch(
    idx,count,None,None,usedq.npu(),usedkv.npu(),
    block_shape=[1,128],union_size=8,mask_type=1,
    is_input_idx_sorted=True,residual_block_mode=0,
    totalq_union_num=g,max_logical_blocks=lmax)
```

`G=sum ceil(effectiveQ/8)`, `Lmax=max(1,max ceil(effectiveKV/128))`, and `U=min(8K,Lmax)`.
Supply actual G/Lmax, not T/8. All INT64 numeric values of max attributes are ignored and cannot replace
missing actual lengths. Old G keywords have no aliases; attribute positions change when block_shape replaces X/Y. Rebuild the
caller, Torch extension, and OPP against the same interface version.

## 6. ACLNN and model adaptation

See the [formal interface](aclnnUnionSparseGen.md) for direct ACLNN calls and prefix/fixed-slot C++ examples.
GetWorkspaceSize constructs the execution plan; the second API executes it on the supplied stream.
Allocate outputs from G/Lmax/U without manually reducing capacity. INT32 lengths, addressing, and byte-size
limits must be respected. ACLNN does not read device length contents back on the host.

The adapter must provide sorted explicit lists, accurate counts, and original request boundaries. Preserve
Step's external current-region append according to model semantics. Its previous Y8 invocation is outside
the current Y128 set. Raw Qwen Y4 unordered TopK and implicit tails are also unsupported and cannot be
enabled by merely changing parameters. This release does not change FIA/GBSA routing, decode, MTP, or the
interpretation of lengths and block IDs.

Downstream Union GBSA uses mask_mode=3 to consume exactMask. This differs from Union's own mask_type=1.
The consumer must independently support Y128 and this output layout. Preprocessing tests do not establish
end-to-end attention correctness.

## 7. Validation and performance reproduction

See [tests/st/aclnnUnionSparseGen](../tests/st/aclnnUnionSparseGen/README.md) for the ATK delivery and commands.
The release has a frozen 200-case matrix in seven categories, with equal precision for all three complete
outputs. Performance baselines run entirely on NPU small operators without calling Union or moving
algorithmic work to CPU. Input construction, H2D, and CPU references are outside timing. Length-based
addressing, deduplication, membership, and mask computation are inside timing.

Validate the small-operator outputs first, then use identical inputs with warmup5/repeat50/three groups in
forward and reverse windows. Retain occupancy checks and input SHAs. See the
[validation summary](../tests/st/aclnnUnionSparseGen/validation_report.md) for results, package identity, and
unverified areas. Historical reports are not substitutes for acceptance of a new interface.

Existing causal integrations must explicitly pass mask_type=1. The new default is 0 (noncausal), which still preserves membership and the effective KV boundary. Rebuild the caller and install a matching operator package after replacing X/Y with block_shape=[1,128].
