# AttentionResidualsPhase1

## Function

`AttentionResidualsPhase1` computes the historical-source statistics used by
Attention Residuals Phase 1. The initial implementation is a pure-AIV FP32
path for Ascend 950.

For `block_residual` \(V\) with shape `[T, N, D]`, `effective_query` \(Q\)
with shape `[S, D]`, and device tensor `valid_blocks[0] = Nv`:

```text
inv_rms[t,n] = 1 / sqrt(mean(V[t,n,:]^2) + epsilon)
z[s,t,n]     = dot(Q[s,:], V[t,n,:]) * inv_rms[t,n]
m[s,t]       = max(z[s,t,0:Nv])
e[s,t,n]     = exp(z[s,t,n] - m[s,t])
l[s,t]       = sum(e[s,t,0:Nv])
o[s,t,:]     = sum(e[s,t,n] * V[t,n,:], n=0..Nv-1)
```

`o` is the max-shifted weighted sum and is intentionally not divided by `l`.
When `Nv == 1`, the kernel uses the equivalent degenerate form `l = 1` and
`o[s,t,:] = V[t,0,:]`.

## Inputs and outputs

| Name | Shape | Dtype | Description |
|---|---|---|---|
| `block_residual` | `[T,N,D]` | FP32 | Physical history buffer, with `1 <= N <= 8`. |
| `effective_query` | `[S,D]` | FP32 | Query after external gamma/weight fusion. |
| `valid_blocks` | `[1]` | INT32 | Runtime device scalar, `1 <= Nv <= N`. |
| `epsilon` | scalar attribute | FP32 | Positive RMS epsilon, default `1e-6`. |
| `m` | `[S,T]` | FP32 | Maximum historical logit. |
| `o` | `[S,T,D]` | FP32 | Unnormalized weighted history output. |
| `l` | `[S,T]` | FP32 | Sum of max-shifted exponentials. |

## Scheduling

The host creates one work unit for every `(s,t)` pair and assigns contiguous
groups of work units to AIV cores. Non-tail groups are aligned to eight FP32
statistics (32 bytes), and each core writes `m/l` through an aligned UB-to-GM
copy. This avoids cross-core cache-line sharing without atomics, cross-core
synchronization, or user workspace. `D` is tiled only inside a core. The first
pass computes RMS and dot products; the second pass reloads `V` and accumulates
`o` with scalar-weighted vector AXPY.

The current delivery supports direct single-op execution on Ascend 950; graph
mode and the mixed AIC+AIV template are outside this change.
