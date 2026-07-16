# MuonBmmScaleAdd

`MuonBmmScaleAdd` fuses batched matrix multiplication with a scaled BF16 bias epilogue:

```text
acc[b] = x1[b] @ x2[b]
y[b] = alpha * bias[b] + (beta == nullptr ? acc[b] : beta * acc[b])
```

V1 accepts contiguous or non-contiguous public `x1`, `x2`, and `bias` tensors. The aclnn entry always applies
`l0op::Contiguous` to all three inputs. The internal Op and Kernel accept continuous ND BF16 tensors only.

## Supported Shape

```text
x1:   [Batch, M, K]
x2:   [Batch, K, N]
bias: [Batch, M, N]
y:    [Batch, M, N]
```

V1 does not support transpose, broadcast, in-place output, split-K, or additional dtypes.

## Build

```bash
source /home/renzetao/Desktop/CANN/9.1.0/cann/set_env.sh
bash build.sh --ophost --opgraph --opapi --opkernel --ops=muon_bmm_scale_add --soc=ascend950 -j8
```

The current implementation assumes 256 KiB of local space per AIV as confirmed for this project. The exact
physical capacity and all MIX synchronization mappings must be checked during the later board validation.

Detailed design and task tracking are under `designFile/`.
