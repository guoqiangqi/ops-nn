# Unified arch22 merge backend

The operator uses one shared implementation of request location, input windows,
count handling, exact ID filtering, tree/table merging, causal writing and full
padding. There is no independent frozen scalar backend. SmallK and
OptimizedBackend template switches and the Y128/K16-specific host dispatch
have been removed. A5 remains a separate architecture implementation.

## Compiled layouts

| Key | Layout | Input reservation | Batched vector preparation |
|---|---|---|---|
| 0 DIRECT_MERGE | dynamic W8/16/32 | 32 rows, initial window128 | excluded at compile time |
| 8 ADAPTIVE_VECTOR256 | W8 | W rows, initial window256 | batch capped at256 |
| 108 ADAPTIVE_VECTOR512 | W8 | W rows, initial window512 | batch512 by default |

Host output tiles and remaining algorithm UB retain the measured resource
budget, including metadata, pair buffers, two output slots and16KiB private
reserve. Direct merging starts with32KiB output slots. The host shrinks buffers
under the existing UB constraints; device input allocation uses the same row
count as its selected layout. Key0 is an ordinary merge configuration with
shared algorithms, rather than a source/binary fallback.

The host chooses batched vector preparation for the eight-row topology when
the input capacity bound reaches512 entries. A short logical domain L<=128
with input bound<=512 uses direct merging. The bound calculation clamps K
before multiplication because only comparison with512 is needed. These are
performance/resource envelopes, not public input restrictions or assertions
of universal optimality. Wider public groups use the shared direct layout.
Y affects the writer tile and vector batch width. B/H/Q are dynamic.

## Per-group algorithms

Counts and existing row cursors provide input work and active-row estimates.
An empty group writes padding; one valid row uses the single-row merge.
Multiple rows choose table, tree, or fitting exact proposal merging. Vector
layouts can also choose resident or streaming vector preparation. Resource
eligibility and predicted benefit are checked separately; no ID pre-scan or
host inspection of NPU input data is added.

TableWork is the one shared estimate used by table/tree and vector/table
comparisons. It accounts for short logical domains and the previously
calibrated general domain, using request-local effective KV length and count
metadata. Table initialization, rounded guard and bitmap reads remain bounded
by the budgeted algorithm region. There is no new pipeline, synchronization
scheme, GM workspace or public tiling data layout.

Resident and streaming planning share the same cost formula. Resident planning
is inlined; streaming planning uses a non-inlined function boundary so scalar
planning temporaries do not extend the large merge register-allocation region.
This adds no data pipeline or synchronization.

The supported input/output, effective-length, sorted-prefix and bit31
contracts are unchanged. Historical validation documents apply only to their
recorded versions; acceptance of this refactor is recorded below.

## Focused acceptance (2026-11-04)

Base5883a796c; final candidate unified81. A2 physical1, warmup5/repeat50/3
formal-event groups per window, base->candidate and candidate->base orders.
Event includes launch and allocation. Complete wrapper/formal outputs,
including padding, agree with independent references.

| Input | Base forward/reverse us | New forward/reverse us |
|---|---|---|
| Synthetic Y128/W8/K16 random, Q=KV16384 | 512.65 /509.77 | 515.69 /514.86 |
| Same scale, overlapping groups | 444.09 /442.03 | 447.06 /447.46 |
| Real Y8/W8/K512 | 1072.42 /1075.26 | 1098.29 /1101.74 |
| Real Y8/W8/K513 append-current-region | 1229.08 /1240.13 | 1249.11 /1252.35 |
| Synthetic Y8/W8/K1025/Q512 | 283.75 /284.15 | 259.55 /259.13 |
| Synthetic Y128/W8/K255/Q512 | 136.68 /137.05 | 76.27 /73.83 |

The tested set has40 distinct input configurations and no reproduced>5%
two-window median regression. This does not establish zero performance
impact: real K512 increases2.41-2.46%, and small-call timing has single-window
outliers. Count129/Y16/K513/Q480 shows+26.26%/-3.89%; its independent
BasicInfo sample is57.90 ->60.02us. K17/Q512 shows+6.91%/-1.58%.
Raw outliers are retained, without assigning an unverified cause.

The40-case result combines v79 direct-layout boundary/wide-group results
with final-v81 retests of vector regions and main cases. The final direct
instruction stream, kernel metadata, and host tiling library are identical
to v79. All final main cases were rerun. W16/W32 K513 v79 direct-layout
windows improve about15-24%; no universal performance optimum is claimed.

One H2 multirequest fixture at W8/16/32 passes complete outputs, including
explicit W32 bit31. A separate final instrumented build passes all9 scoped
memcheck/initcheck/synccheck checks: shared direct merge (H2/B4/G43/W32,
partial groups, independent effective lengths, invalid/duplicate IDs, KV0,
KV tail and bit31),256-lane resident and512-lane streaming. Every check has
one active matching launch, No error detected and complete golden agreement.
No ignored kernels, timeouts or reported errors were accepted.

Initial unified77/79 drafts were rejected after a streaming regression of
about14-15%. Splitting scalar planning from the streaming register-allocation
region removed that regression. Static instruction counts were used as a
code-generation clue, not a measurement of dynamic spills.

This is a focused A2 acceptance, not a rerun of the historical287/384/309
matrices, large-output stress, A3/A5 build/hardware tests, or end-to-end model
throughput. Y128 inputs are synthetic and do not reproduce unavailable model
IDs/counts/effective lengths. The existing Y8 dump is not rebinned.

Final release kernel SHA256:
`988be3e971c78be6a0d414ebddf1c893032f2aa6920f706940f5ccab0b553475`.
Host tiling SHA256:
`34e8c8e2cd592a431386fe8a5122dddd631b1cfb2a7a0b060aac156662f7339a`.
