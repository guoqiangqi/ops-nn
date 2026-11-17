# FlashKDA Dev C64

Use the Q and K normalized by your existing KDA Prolog (BF16), V (BF16), and the
prepared gate prefix and activated beta (FP32). Pass the original score scale.
The consumer applies scale in VEC at the original FP32 operation.

```python
from flash_kda_dev.flash_kda_dev import flash_kda_dev
from flash_kda_dev.flash_kda_metadata_dev import flash_kda_metadata_dev

metadata = flash_kda_metadata_dev(
    q_normalized, v, initial_state, layout_qkv, cu_seqlens, template="auto"
)
out, final_state = flash_kda_dev(
    q_normalized, k_normalized, v, gate_prefix, beta_plus, scale,
    initial_state, A_log, dt_bias, lower_bound, layout_qkv, metadata,
)
```

Metadata selects staged, persistent or warped in the same C64 entry. The
layouts are TND, BNSD and BSND. TND requires `cu_seqlens`. The head dimension is
128, and all prepared inputs and metadata use the consumer's NPU stream.
The existing `a_log` and `dt_bias` arguments retain the native ABI.

The unified Torch operator is `cannbotdsl_dev_flash_kda::flash_kda_dev`.
The staged and persistent namespaces also register `flash_kda_dev` and share
the same compiled entry. Select the desired route when producing metadata.

## TND with KDA Prolog

Call KDA Prolog with `chunk_size=64` and pass its outputs to `flash_kda_dev`.
Use the same `cu_seqlens` for Prolog and Dev metadata.

```python
from kda_prolog.kda_prolog import kda_prolog

layout_qkv = "TND"
lower_bound = -5.0
q_normalized, k_normalized, v, gate_prefix, beta_plus, conv_state = kda_prolog(
    hidden_states, qkv_weight, conv_weight, f_a_weight, f_b_weight, b_weight,
    conv_state, A_log, dt_bias, cache_indices, cu_seqlens,
    lower_bound=lower_bound, chunk_size=64, layout=layout_qkv,
)
metadata = flash_kda_metadata_dev(
    q_normalized, v, initial_state, layout_qkv, cu_seqlens, template="auto"
)
out, final_state = flash_kda_dev(
    q_normalized, k_normalized, v, gate_prefix, beta_plus, scale,
    initial_state, A_log, dt_bias, lower_bound, layout_qkv, metadata,
)
```

Prolog updates `conv_state` in place. `final_state` is the separate KDA
recurrent state returned by Dev.

Persistent computes compact inverse products and materializes the full C64
inverse before W/U. Staged and warped share the direct NZ writeback changes.
This development branch leaves the original FlashKDA and KDA Prolog untouched.
