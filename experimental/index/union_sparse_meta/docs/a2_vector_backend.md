# A2 vector merge implementation and acceptance boundary

> Historical design and evidence. The current shared implementation and compiled
> layouts are described in [arch22_unified_backend.md](arch22_unified_backend.md).

This backend preserves all three public int32 outputs, effective lengths, request-local groups, sorted unique IDs, causal bits and complete padding. It never reinterprets an old blockY8 dump as another granularity. A5 remains under the existing architecture branch.

## Exact keys and preprocessing

A valid block ID x maps to the uint32 bit pattern C-x, C=0x7effffff. This is a bit reinterpretation as FP32, not a numeric int-to-float conversion. Effective KV is int32 and blockY>=8, so legal IDs are below2^28: their encoded positive normal FP32 keys are strictly monotonic and injective. Descending MrgSort keys therefore give ascending integer IDs without losing IDs above2^24. Negative/out-of-range int32 inputs lie outside the legal encoded interval or are NaNs; ordered comparisons exclude them.

Each input batch is copied to UB, compared with its predecessor and the legal interval, and compacted by GatherMask. The previous raw key crosses batch boundaries. Membership is a row-wide integer duplicate; a per-core cached fixed-offset Gather packs key/payload proposals. On dav_c220, L2 comparisons must use initialized lengths rounded up to64 lanes; compaction still consumes the actual count. K129 exposed this requirement during development.

Run capacities round to8 proposals, including the final K513 tail. Completely empty runs are omitted. The maximum allocation is based on W*ceil(K/8)*8, independent of actual duplicate rate. UB availability and a bounded128-entry local run-length array gate residency; other shapes retain table/tree/stream fallbacks.

## Merge, OR and writer

Resident proposals use two disjoint buffers and multi-level four-way MrgSort; a single stream copies directly. The bounded-window cascade pauses on exhaustion, reads hardware consumption counts, and moves unconsumed suffixes through an independent aligned Gather temporary. It never uses overlapping UB DMA or scalar copying per ID.

After splitting key/payload, segmented prefix OR uses distances1/2/4/8/16. Per-row deduplication bounds each equal-key segment to W elements. OR operates on uint16 halves to preserve every uint32 bit, including bit31; float Select only selects bit patterns. One pending key/membership crosses output chunks until the segment ends.

Compacted pairs accumulate into the existing writer tile. A guarded aligned Gather carries at most seven old tail elements scalarly, avoiding per-ID scalar stores. The public Brcb/causal writer, full idx=-1 and mask=0 padding remain authoritative. Consumer batches use min(vector batch, writer tile), preventing the Y128 pair-buffer overflow found in an early rejected candidate.

## UB and synchronization

For vector batch N=128/256/512, scratch is N*64+1024 bytes, including six guarded data arrays, fixed packing/shift/linear offsets, and initialized bitmap regions. Resident double buffering costs16*W*ceil(K/8)*8 bytes. Streaming costs8*W*leaf*levels plus scratch, with levels3/4 and leaf shrinking to128/64/32 as needed. Input storage uses W windows rather than always32. Metadata, counts, pair buffers, two output buffers and the existing16KiB private/compiler reservation are all included in host budgeting. No public shape whitelist is added.

Optional resident prefetch alternates two disjoint input slots. MTE2->Vector events3/4 pair each queued copy with its consumer. Completion of the previous Pack's Vector->Scalar dependency precedes reuse of a slot. The ordinary immediate fences use event0; output slots retain the original MTE3->Scalar/Vector events1/2. Outstanding output copies finish before slot reuse or group completion. No events remain outstanding at exit; vector mask registers are restored.

A2 internal key108 specializes W8/Y8 at up to512 lanes; key8 caps the other W8 writers at256 lanes. Experimental keys16/32 retain independent forced-vector coverage. B/H/K/seqlen and addresses remain dynamic/int64. Separate compiled variants avoid the fallback regressions observed in one large unspecialized function. A3 requires its own target compilation and hardware acceptance; A2 measurements do not establish A3 performance.

## Dispatch and evidence

The production candidate uses request-local count totals, active rows, input-run count, rounded proposal count, logical KV blocks, U, blockY and full UB budget. It includes the existing O(W) metadata statistics and full-output common work, requires a predicted10% margin, and rejects the uncalibrated four-level stream region. There is no benchmark-label dispatch, CPU return of NPU data, extra metadata kernel or GM atomic.

The calibrated W8 path is enabled after original-baseline309-spec and real6 forward/reverse acceptance with zero stable regressions. The frozen scalar backend retains all other production groups; forced-vector experimental builds remain available for independent verification. Experiments use separately rebuilt kernels and isolated vendors; runtime vendor identity and kernel/tiling SHA256 are captured in every JSON. Required checks compare every int32 in all outputs including padding, then warmup5/repeat50/3 groups in forward/reverse windows. A candidate needs stable>5% benefit and no stable>5% adjacent regression. Pure kernel profiling and formal event/wall timing are reported separately.

Intermediate measured results: vector batch256 lowered real W8/K512,513 formal-event latency to about1.45/1.72ms; resident input prefetch further measured about1.36/1.56ms. These are intermediate tags, not final default acceptance. Unrestricted streaming, unconditional unroll4 and global16KiB output slots were rejected for guard regressions. Full raw evidence lives under `/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102/results`.

## Frozen scalar fallback and safety corrections

The original 6457722a1 scalar implementation is preserved in `union_sparse_meta_scalar_baseline.h`, with a separate namespace and include guard. Production tiling sends W16/32, K<64 and Y128/K<256 to key0, restoring its original32-row,128-ID input reservation and32KiB writer tiles. This is a performance dispatch, not a public shape restriction. The fallback key0 compiled from candidate47 contains exactly the same5,158 machine instructions as the original installed baseline (normalized opcode SHA256 `17b38f0aacbdc26f545bc1895c6bcbf9aee74106fee129c8f50d47be853ecef3`). Compile-time isolation alone had left measurable small-shape regressions; preserving the old dataflow and ISA resolved that uncertainty. Changes to this frozen header require separate regression evidence.

A512-lane batch requires separately initialized64-byte comparison maps; the older32-byte map layout aliased and failed precision. Scratch offsets are explicitly initialized, and tensor views are reconstructed from their owning TBuf instead of copying persistent LocalTensor metadata. Masked Gather staging tails are initialized before physical reads. Earlier sanitizer runs returned exit0 despite reporting errors; acceptance now requires raw-log auditing of active checked launches, complete-output records, provenance, and absence of ignored kernels or error reports. Historical failures remain in the experiment ledger.

## Final prefetch decision

Keep the complete candidate47 configuration. Disabling prefetch globally (candidate51) produced6 gains and3 regressions in309 specifications. Disabling it for Y16/128 together (candidate52) left a Y16/K513 disjoint regression. A separate Y128 key (candidate58) produced0 gains and5 regressions against47 despite equal normalized instruction words for the unchanged kernels. These whole-call results do not support enabling any of these variants; no source-level cause is asserted from instruction equivalence alone. Failed, interrupted and overlapping measurement windows remain separately labeled in the raw ledger. Production source is restored exactly to the accepted47 backend, while the new >2GiB vector-output regression script is retained.
