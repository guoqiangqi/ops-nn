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

## TND prefill with KDA Prolog

Use the Python helper to invoke the existing KDA Prolog and pass its output
directly to Dev. It requests C64 prefixes from Prolog and forwards the
same `cu_seqlens` to both metadata producers.

```python
from flash_kda_dev.prefill import flash_kda_dev_prefill

out, final_state, conv_state = flash_kda_dev_prefill(
    hidden_states, qkv_weight, conv_weight, f_a_weight, f_b_weight,
    b_weight, conv_state, A_log, dt_bias, cache_indices, cu_seqlens,
    initial_state, scale=128**-0.5, template="auto",
)
```

`conv_state` is the original Conv cache updated by Prolog. `final_state` is
the separate KDA recurrent state returned by Dev. To call the two operators
separately, request `chunk_size=64` explicitly at the Prolog call and pass
its FP32 gate prefixes and activated beta without another activation.

Persistent computes compact inverse products and materializes the full C64
inverse before W/U. Staged and warped share the direct NZ writeback changes.
This development branch leaves the original FlashKDA and KDA Prolog untouched.
