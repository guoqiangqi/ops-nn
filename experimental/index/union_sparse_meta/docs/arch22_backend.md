# A2/A3 SIMD backend

This backend preserves the existing public UnionSparseMeta interface and A5
SIMT implementation. The independent branch is
`feature/union-sparse-meta-a2a3-simd`; the A5 merge request is unchanged.
Exact candidate history and evidence boundaries are recorded in
[EXPERIMENT_LEDGER_A2A3.md](EXPERIMENT_LEDGER_A2A3.md). Acceptance measurements
must identify their source snapshot, installed vendor and kernel/tiling SHA256.

## Supported contract

All inputs and outputs are contiguous int32. `sparse_idx[H,T,K]` stores sorted
request-local block IDs; `sparse_count[H,T]` specifies each valid prefix. K is
the input row capacity (`maxKvBlockNum`), not the union size or KV token count.
K128/129 and K512/513 are separate valid shapes, not rounded specifications.
The supported attributes remain blockX=1, causal=true,
blockY={8,16,128} (default8), unionSize={8,16,32}.

B/H/K/seqlen have no new discrete whitelist. Existing dtype, address, shape
and allocatable-memory limits apply. Prefix differences define storage
capacity and starts. Independent optional `seq_used_q/kv[B]` define effective
lengths within those capacities; they do not repack storage. Groups never cross
requests: `G=sum ceil(effectiveQ/unionSize)`; G0 yields empty outputs.

Let W=unionSize, Y=blockY, L=max(1,max request ceil(effectiveKV/Y)). The wrapper
resolves U0 to `min(W*K,L)`; explicit U must be at least this lossless bound.
Each group filters negative and request-local out-of-range IDs, emits ascending
unique IDs, and preserves even a fully causally masked valid block in idx.
Outputs are `idx[H,G,U]`, `count[H,G]`, `mask[H,G,U*Y]`. Every padding idx is -1,
every padding mask is zero. Membership uses uint32 bit operations; bit31 is a
legal negative int32 output pattern. Input IDs must already match blockY;
the original Y8 model dump is never rebinned to claim Y16/128 model coverage.

## Work ownership and UB lifetime

The host queries actual AIV count and UB capacity. Flattened (head,group)
intervals have exclusive AIV ownership, with no GM atomics, inter-core barrier,
separate metadata kernel or GM scratch. A core locates its first request, then
advances requests monotonically, caching128 requests at a time. UB metadata
stride136 keeps every DMA destination32-byte aligned, including the extra
prefix endpoint. Source GM addresses may be element-aligned via DataCopyPad.
All global products and offsets use int64.

The default resource plan starts from32 rows ×128 IDs, two32KiB mask buffers,
two idx/membership pair tiles and a16KiB compiler/private reserve. Pair and
mask capacities remain aligned to8 int32 entries. The host shrinks output tiles
and then input windows if resources require it; this does not restrict legal
public shapes. Remaining32-byte-aligned UB is available to the chosen merge
algorithm. A2/A3 request zero GM workspace; the A5 workspace guard is confined
to its own architecture branch.

Read windows live until their row cursor advances. Algorithm UB lives for one
group. The optimized table compactor reuses input-window UB only after all
input rows have been consumed. The two output slots alternate: Scalar/Vector
produce a slot, MTE3 reads it, and the slot's MTE3_S and MTE3_V events must both
complete before reuse. Count writeback completes before the count input buffer
is reused. Explicit events cover MTE2→Scalar, Scalar→Vector, Vector→Scalar,
Scalar/Vector→MTE3. Same-pipeline vector dependencies retain PipeBarrier(V).

## Exact union paths

The generic fallback is an integer tournament tree with8/16/32 leaves. Each
row has a128-ID window, integer cursor/value and separate live state. The
winner ID is consumed from every matching row, including row-local duplicates,
and their query bits are ORed. Thus arbitrary legal K, sparse requests and
large integer IDs need no float conversion or full-U intermediate.

The optimized bounded path builds an integer membership table indexed by
request-local block ID. It scans sorted row windows once, skipping row-local
duplicates before OR. Fusing window/cursor state into scalar locals avoids
the general tree's per-ID cursor-array updates. Integer EQ-zero comparison,
bitmap inversion and GatherMask compact ascending int32 IDs and uint32
membership with the identical bitmap. The ID sequence is created exactly as
int32; bit31 never enters floating arithmetic. Bitmap comparisons are rounded
to64 lanes against initialized table padding; GatherMask still consumes only
the actual n source entries. The short-tail precision failure before this
correction is retained in the experiment ledger.

The table must fit actual remaining UB, including its bitmap. Automatic
dispatch uses on-device count totals, active rows and request L, without a CPU
inspection or input-distribution labels. A conservative work-unit heuristic
requires at least512 entries and predicted benefit above10%; otherwise the
tree remains the fallback. These are internal performance choices, not public
shape limits. Resident preprocessing was evaluated and rejected for general
use because its extra scalar work regressed random/unique inputs. D is
reported by the independent reference for analysis, not copied back from NPU
to choose a path.

When the table and bitmap cannot fit remaining UB, a sufficiently large input
(at least512 declared entries) may use resident four-way merge if BOTH complete
proposal buffers fit. Proposal keys are `0x7effffff-ID` reinterpreted as finite
normal float bits, with separate bit-preserved uint32 membership payloads. Legal
int32 token lengths bound supported IDs below2^28; no numeric integer-to-float
conversion is used. Vector Duplicate initializes proposal padding in bulk before
scalar packing, replacing per-proposal scalar zero stores. The final sorted
stream combines equal integer IDs before emitting. All other cases retain the
integer tree. This UB-based branch was accepted only after237 identical-input
paired windows against the table/tree writer:38 stable gains, no stable
regressions. It does not select paths by test pattern or transfer NPU data to CPU.

Resident and suspended four-way vector merges were also implemented and tested
as controlled candidates. Exact finite-normal float-bit keys preserve integer
order; no numeric int32→float conversion is used. Their packing, decoding and
compaction costs prevented unconditional adoption. Experimental macros are not
public operator attributes; configurations that do not fit always fall back to
the exact tree.

## Mask and padding writer

For query start q0 and n active slots, let c=effectiveKV-effectiveQ+q0. A token
p receives zero if p>=c+n, full membership if p<=c, otherwise
`membership & (0xffffffff << (p-c))`. Only shifts1..n-1 are evaluated. Thus
at most31 token positions per group need different transition masks.
Sorted block IDs identify full-keep prefix, transition and zero suffix by
integer boundary search. Y8 uses Brcb; Y16 uses two strided Brcb operations.
Y128 Brcb versus Duplicate is selected only from complete formal A/B evidence,
not the original prototype assumption. Boundary correction remains scalar and
bounded; most output tokens require no per-token causal computation.

Valid outputs and padding are generated separately. Padding uses vector -1/0
fill plus DMA; the complete output is not cleared and then rewritten. Full
padding tiles leave an immutable -1/0 pattern in each ping-pong slot. Once
that slot's prior DMA completes, subsequent padding can reuse the pattern while
still writing every required GM element. Valid output invalidates the slot;
a partially initialized padding slot cannot establish readiness for a full tile.
The acceptance comparison confirmed six Y128 cases improve about9–10% without
stable regressions across156 cases. Required
public write volume is `4*H*G*(U*(1+Y)+1)` bytes, independent of actual union
count. Performance reports include this volume and padding ratio.

## Build, call and acceptance

Use a fresh shell and unique install directory. Example A2 package build:

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
source /home/chenlinxin/fzy/venv/bin/activate
bash build.sh --pkg --experimental --ops=union_sparse_meta \
  --soc=ascend910b --vendor_name=custom_nn -j40
bash build_out/cann-ops-nn-custom_nn_linux-aarch64.run \
  --quiet --nox11 --install-path=/absolute/private/install
source /absolute/private/install/vendors/custom_nn_nn/bin/set_env.bash
```

Use `--soc=ascend910_93` for the A3 target. Compile the torch extension with
the same operator selection and install its wheel into a private Python target.
The public wrapper and ACLNN signatures are unchanged; see
[build_install_and_call.md](build_install_and_call.md). Copied vendor trees
must have their embedded absolute environment-script paths rewritten, or bind
ASCEND_CUSTOM_OPP_PATH and op_api libraries explicitly. Never infer the loaded
binary from a directory name alone.

`tests/bench_simd_backends.py` performs full independent per-query reference
comparison through both wrapper and formal extension. It covers357 main/edge
cases. The performance complete set has156 synthetic cases (87 primary,
45 small/neighbor-K guards,24 seed/distribution heldouts), with full comparison
before warmup5/repeat50/3 groups in forward/reverse windows. The final-candidates
set adds81 large-L fallback cases, for237 total. Real dump coverage
is six Y8 cases at W8/16/32 and K512/513. Event times include formal launcher
and output allocation; public wrapper wall/event costs and msprof kernel
durations are separate measurements.

Actual output above2GiB is checked by `check_simd_large_output.py`. Original
pytest and native ACLNN examples are separate required integration gates.
Sanitizer acceptance requires a `--mssanitizer` instrumented binary for
synccheck/racecheck/initcheck; a tool saying "temporarily ignored" is not a
pass. Warnings about redundant synchronization are retained and distinguished
from memory/race/uninitialized-access errors. A3 target compilation does not
establish A3 hardware precision or performance. GBSA metadata-only dump timings
do not establish attention/TPS end-to-end speedups.
