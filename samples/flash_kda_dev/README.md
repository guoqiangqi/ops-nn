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
inverse before W/U. On a 32-AIC launch, the single-sequence 12-head case can
assign a head's two 64-wide value slices to separate AICs. Each slice keeps
its own FP32 recurrent state rows resident. The split applies to full C64
chunks from 8K through 32K tokens. The packed 12-head cases with 2 or 4
equal-length sequences and 8K, 16K, or 32K total tokens can issue the next
chunk's KKT/QKT ahead of the current chunk's state projection when using
shared gate references.

The packed two-sequence 12-head route assigns one complete value head to each
of 24 AICs. It keeps one FP32 state resident and uses the remaining UB space
for double-buffered C64 Q/K and gate inputs. Fused score preparation publishes
the next chunk's scores while Cube projects the current state. The following
projection waits for the preceding chunk's FP32 state update; partial chunks
use the same zero padding and ascending FMA order as the ordinary route.

For packed 12-head batches of 3 or 4 with equal C64 chunk counts and one
of the measured total lengths (8K, 16K, or 32K), all 32 AICs first process
the complete waves of head tasks. They then distribute the last wave's
state-independent chunks and divide its value columns across 32 recurrent
consumers. Each consumer keeps its FP32 state resident and uses the same
accumulation order as the ordinary persistent path.
With four sequences, the 16 tail heads span the last two sequences. Two AICs
prepare contiguous chunk ranges for each tail head, and two AICs consume its
disjoint 64-wide value slices. The tail workspace grows with the chunk count.
Tail producers prefetch the next gate and Q/K tiles while preparing the current
scores. They issue the next scores before scattering the current inverse and
projecting W. Only the K-beta operand used by W is published to their L1 packet;
QD, KR, V-beta and masked scores go to the existing consumer workspace.

For 96-head shapes with a single physical batch, 8K, 16K, or 32K tokens,
and shared gate references, each of the 32 AICs alternates chunks from three
heads of the same sequence. All three FP32 states stay resident in UB. Cube can
issue the next head's scores while Vector packs its value operand and updates
the previous head's state. The interleaved body and the usual dispatcher use
separate kernels so each can allocate its own synchronization IDs. Metadata
selects which body executes.
Packed 12-head batches of six or eight also use three resident heads per AIC.
Four AICs process each sequence, with each AIC owning a consecutive group of
heads. The six-sequence schedule uses 24 AICs. Interleaving these heads overlaps
their recurrent state updates and removes the separate tail kernels.
These routes and the seven-sequence value-sliced route reuse eight UB score
tiles across two panels and publish all seven copies in one L1 writer epoch. Compact
diagonal inverse storage preserves the ascending FP32 FMA order and leaves room
for a second gate tile. The next gate/beta load starts after the next Q/K front
panel load. Two MQK slots in L1 allow Vector to prepare the next head's inverse
and masked scores while Cube finishes the current output and state delta.
All three FP32 states remain resident; the default compiler places UB usage at
251 KiB, leaving 5 KiB within the 256 KiB capacity.
Seven-sequence batches use all 32 AICs: six sequences use four AICs each, and
the remaining sequence uses eight AICs, each owning a 64-column value slice
of three heads. Each AIC retains its own FP32 recurrent state rows. The shared
operand packet is published in one copy, including a complete V64 slice in
each AIV, while Cube consumes the 64 value columns assigned to that AIC.
Five-sequence batches instead assign six pairs of heads to each sequence,
using 30 AICs. Both FP32 states remain resident. The space saved by the third
state holds double-buffered Q/K and gate tiles. Each Q or K load covers a full
C64 chunk, reducing the input DMA count from seven to five per chunk without
changing the transferred bytes. Vector starts loading the next Q/K and
gate/beta tiles before preparing the current score panels. Two MQK slots in
L1 keep the current scores available during this preparation. The default
compiler places this route's UB usage at 258176 bytes, leaving 3968 bytes
within the 256 KiB capacity. The launch-wide workload
balance for equal chunk counts remains 30/32, matching the ordinary 60-task
schedule's mean/maximum core time.
The interleaved paths and tail producers compute KKT/QKT with four wide MMADs. Each score matrix
uses a 32x32 upper panel and a 32x64 lower panel, with the existing centered
gate references and accumulation order. Both halves issue before publication
to their respective AIVs. The right panels occupy the recurrent L0B slots,
leaving the state projection's L0B available. This reduces score publication
traffic by one quarter without allocating additional on-chip buffers.

The optimization matrix uses 1 through 8 packed sequences, 8K/16K/32K total
tokens, and 12 or 96 heads. The convergence target is to saturate the longest
pipeline and balance work across cores; there is no fixed percentage speedup
requirement. Assess the longest pipeline's utilization together
with end-to-end kernel time and the distribution of core times. Report both
the number of active AICs and the launch-wide mean/maximum core time; equal
times among the working AICs alone do not account for inactive AICs.
Grid barriers can make core durations similar while useful work remains uneven.
Also compare each logical block's busiest data-pipeline service time across the
launch, excluding scalar polling and barrier waits.

Staged and warped share the direct NZ writeback changes.
This development branch leaves the original FlashKDA and KDA Prolog untouched.


Metadata retains its selected template for direct persistent launch. The consumer does not launch an empty template-dispatch kernel first. Missing, pending, or invalidated choices use the existing generic compute entry without waiting.
