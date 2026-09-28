# M=1 L0C ping-pong isolated prototype

Status: source only, provided to root for an isolated **global M=1** experiment. No production source edit, compilation, or NPU run was performed by this subagent. The candidate is frozen after handoff. It is **not ready for general dispatch or production merge**: the configured-tile guard does not establish a bound on SWAT merged actual tiles.

## Files

- `candidate/ops-tensor/include/blaze/gemm/block/block_mmad_weight_prologue_mx.h`: isolated modified header.
- `baseline/ops-tensor/include/blaze/gemm/block/block_mmad_weight_prologue_mx.h`: original header.
- `m1_l0c_ping_pong.patch`: unified patch, rooted at the common parent of ops-tensor.
- `manifest.json`: original/candidate hashes and production-file consistency.
- `source_evidence.json`: hashes of supporting sources.
- `check_address_guard.py`, `address_guard_validation.json`: 360 arithmetic-only address/phase checks assuming actual M/N do not exceed configured M/N. These are **not** a complete scheduler, unit-flag, or device correctness audit.

## What changed

At block initialization, record whether the configured padded FP32 L0C tile fits one half of L0C. At each actual tile, use slot 0/1 alternately only when this guard passes, actual M is one, and the actual padded FP32 footprint also fits one half. Advance the L0C index after issuing the existing Fixpipe copy. Leave MMAD parameters, bias handling, scale handling, L0A/B buffering, AIV credits, and Fixpipe parameters unchanged. Neither wire tiling layout nor the host caller changes.

For BM16/BN64 and actual M1/N64, the footprint is 16*64*4=4096 bytes. The two L0C bases are 0 and 128 KiB on this architecture, so the two output tiles occupy distinct 512-byte unit-flag blocks. M16/M64 full tiles remain on slot zero. The prototype also enables actual-M1 tails of a larger global M; this is the unresolved generalization boundary below.

## M/FIX ordering evidence

1. `include/blaze/gemm/utils/buffer_manager.h:211` initializes two L0C halves at `TOTAL_L0C_SIZE / MaxL0Slots * i`. With BufferIdLayout<4,4,2>, the IDs are 12 and 13, disjoint from L0A/B 10/11 and SCALE 14. Both halves are already initialized in the MX block's InitBufferSlots.
2. `block_mmad_weight_prologue_mx.h:642` sets intermediate K MMAD to unit flag `enable_keep` (2) and the last K MMAD to `enable_update` (3). Its split-N path also marks each fragment's final K result with update. The patch leaves these paths untouched and passes the selected tensor/slot through all K iterations of a tile.
3. `block_mmad_weight_prologue_mx.h:725` issues Fixpipe with `enable_update` (3). There is **no** L0C LockFix here, so M/FIX correctness is already carried by unit flags rather than a matching whole-buffer M/FIX lock. The existing LockM calls remain intact and now use the selected slot's ID.
4. Local primary documentation `asc-devkit/docs/zh/api/SIMD-API/basic_api/cube_compute_TensorAPI/mmad_compute_key_features/UnitFlag.md` states that flags are attached to 512-byte L0C blocks: MMAD 2 waits for zero and leaves zero; MMAD 3 waits for zero then publishes one; Fixpipe 3 waits for one then releases zero. Thus a next tile can use the other half while Fixpipe consumes the first, and later reuse still waits for its previous Fixpipe consumer.
5. The existing `block_mmad_matmul_basic.h:144` selects `GetL0CSlot(l0cPingPong_ & 1)`, uses the same 2/3 MMAD and 3 Fixpipe flags, and advances the index after CopyL0CToGM at lines 203-206. Its output copy also has no L0C LockFix. This is the local reference pattern, not a newly invented synchronization scheme.

No PIPE_ALL or new Fix lock is inserted. Such serialization could erase the intended overlap. The fact that both slots have independent IDs is not itself a proof of M/FIX ordering; the per-address unit flags provide that dependency.

## Tails, object lifetime, and destructor

- N tails preserve the exact baseline logical shape, padded NZ layout, MMAD dimensions, and Fixpipe shape. Only the L0C base changes. The half base is 512-byte aligned. The documentation warns that unmatched MMAD/Fixpipe memory units can hang; this patch does not change their relative memory coverage, but device numerical/tail validation remains required.
- The selected L0C tensor stays fixed throughout every K stage, including a partial final K stage and any generic/split-N path transitions. Slot advancement occurs only after that tile's output copy is issued.
- `kernel_matmul_mix_weight_prologue.h:579` constructs one BlockMmad before the core's tile loop, so phase persists across N tiles. Cores with no tiles return before construction. There is no phantom final tile or final parity-dependent access.
- BufferManager only stores slot addresses/IDs; switching L0C slots introduces no allocation or release destructor. The MX block destructor still only restores SetMMLayoutTransform(false). The reference basic block uses the same destructor pattern with L0C ping-pong and no explicit extra drain. This supports retaining the existing lifecycle; it is not an independent hardware proof of kernel completion semantics.
- Bias starts each tile with the same baseline initialization rules. ND versus NZ weight layout does not change the L0C/FIX handoff. Neither variant was compiled or executed in this audit.

## Important unresolved SWAT boundary

The initial configured-footprint guard and its comment are insufficient to prove all actual tiles fit a half. `block_scheduler_matmul_swat_with_tail_split.h:125-134` obtains m/n tail-main sizes from parameters and derives tail-last sizes from the merged extent. `GetSingleCoreM/N` at lines 215/223 returns those values without clamping to base M/N. Actual M and N can therefore exceed the basic block. A later non-M1 tile takes slot zero, but its actual footprint is not checked against a half by this prototype. Consequently the stated geometric non-alias argument does not cover mixed M tiles under SWAT. The frozen candidate's initialization comment assumes the basic block bounds actual tiles; that assumption is not generally valid and must be revised before merge.

This does not demonstrate a device failure: per-address unit flags may correctly serialize overlapping accesses too. It does mean the present proof of disjoint storage is incomplete, and no claim of mixed-M correctness is made. The 360 arithmetic checks deliberately do not claim to validate merged actual tiles.

For a formal M=1-only implementation, pass a kernel-local `singleRow = (problem M == 1)` boolean into BlockMmad Params from the AIC caller and require it in the eligibility predicate, retaining the actual-footprint bound. This need not change the host tiling wire ABI, but requires a second kernel source change outside this subtask's one-header scope. Also validate maximum actual N for the selected scheduler; if global M1 has a tile exceeding half, all tiles should conservatively use slot zero (or an explicit, reviewed transition protocol is required). For current BM16/BN64 experiment, root controls global M1 and all actual N tiles are small enough.

## Performance interpretation and parent validation

Ping-pong leaves 18 output copies as 18 copies for the reported N64 path. It may hide Fixpipe behind the next N tile's cube work; it cannot remove those instructions or prove a reduction in the aggregate Fixpipe instruction duration. Compare identical N64 tiling and input/cache policy, baseline versus candidate ELF; report task duration and correctness separately from pipe counters. Keep M16/M64 same-path controls. Before general dispatch, validate first/last tile, odd/even tile counts, uneven N tails, generic K tails, split-N K256 where applicable, fp16/bf16, and any intended ND/bias scope. Root performs all builds/device tests.
