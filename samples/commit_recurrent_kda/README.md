# Commit recurrent KDA — PA checkpoint / FP32 U

`commit_recurrent_kda(checkpoint_state,replay_u,replay_k,replay_decay,
num_accepted_tokens,state_indices,block_num=None,max_batch=512)` writes accepted prefixes in place.

checkpoint_state: FP32 `[block_num,N,128,128]` PA pool; only axis zero may be non-contiguous.
Its real first-axis stride is passed to the kernel. `state_indices[B]` int32 selects distinct slots,
including ordinary valid slot zero. The pool block count and the optional AIC quota `block_num`
are different concepts. U/K/decay: `[max_batch,N,S,128]`, FP32/FP16/FP32, read-only.
`num_accepted_tokens[B]` int32 must be in `[0,S]`; S is any positive length.
For variable-length Verify, the caller must also keep accepted counts within each request's
actually produced prefix and use records from the current round; bare tensors cannot identify stale records.

For each batch, `checkpoint = checkpoint*decay + outer(U,K)` for its accepted prefix;
zero-accepted checkpoints, unselected slots, PA gaps and all records/control values remain unchanged.
All argument/value/alias checks precede launch. The return remains None.
Supported AIC quotas are 8/24/28/32 or None; N and S are dynamic.

Mega itself reads checkpoints without modifying them, explicitly returning out/Conv/U/K/decay.
See [Mega contract](../mega_recurrent_kda/README.md). CPU reference formulas and precision thresholds
are preserved apart from the required FP32 U storage change. No new performance is collected.

## Restored optimized scheduling

The original Commit stage is preserved: current/next checkpoint UB buffers,
depth-two U/K/decay queues, record prefetch, 32/64/128-row work partitioning,
paired full/half-head replay and the minimal-split fallback. State lookup now
uses state_indices[B] and checkpoint_state.stride(0). B comes from control
indices, not the PA pool size or max_batch. FP32 U replaces the old FP16
conversion; the FP32 update formula and accepted-prefix order are unchanged.

The Python signature and Torch schema both use checkpoint_state and require
state_indices. No compatibility parameter named recurrent_state is exposed.
