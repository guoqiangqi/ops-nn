# CTCLoss host length validation proposal

Native regression filter: `l2_ctc_loss_lengths_test.*` (eight invalid-length cases and six valid shape controls).
The directory is registered by `add_modules_ut_sources` in its existing CMakeLists.

The candidate rejects negative input/target lengths, input lengths above T,
concatenated target sums outside int64, and lengths for which `2*S+1` or its eight-element alignment overflows.
Padded 2D targets need only their maximum; their unused sum is not computed.
Zero lengths retain the existing host behavior; this does not establish device
support for every zero-length combination. `targetLength > inputLength` is not
newly rejected, preserving infinity/zeroInfinity semantics.

Contract decision: widening, not narrowing, is the unsafe direction here.
`docs/aclnnCtcLoss.md` and `docs/aclnnCtcLoss_en.md` already require
`inputLengths` in $[1, T]$ and `targetlengths` $\geq 1$, but the host checked only
`inputLengths->Size()` and `max(inputLengths) > T`; a negative element never
exceeds T, so it was accepted and forwarded unchanged to `CTCLossV2/V3`, which is
the out-of-bounds case the constraint section warns about. The rejected branch
therefore enforces a documented constraint rather than adding a new one, and the
error-code table plus the constraint section of both interface documents now say
so explicitly. Keeping the previous permissive semantics for negatives was
rejected: the padded 2D path ignores only the *sum*, never the element values, so
relaxing the check would keep passing a negative count to the kernel. Zero
elements are still accepted because existing device lanes rely on that behavior.

Local qualification is limited to source-extracted C++ helpers with explicit
metadata/output-shape doubles under UBSan. It is not native SDK or NPU execution.
The previous eight tests passed in the native `UT_Test_opapi` job on 2026-11-01
at head `91bfb44af798e2c4a485e943730bbc6f71542ed1` (eight unique tests, not sixteen).
The follow-up head `99045248dbe6f3b4a831d750aa664131a28ab707` added valid 1D
concatenated targets for 2D/3D logProbs, nonuniform lengths including zero, both
zeroInfinity modes, and a non-overflowing sum/storage mismatch. This commit adds
a genuinely 1D `{1}` success case, longer 1D `{L}` targets, a sum that only
overflows at the last accumulation step, and a 2^31 sum that stays correct only
with 64-bit accumulation. None of these four new tests has run in native CI.

A *success* case whose sum is close to `int64` max is not constructible at the
API level: the concatenated path requires `targets.GetDim(0)` to equal the sum, so
an accepted sum is also a tensor dimension of that size. The near-limit boundary is
therefore covered on the rejection side only (the last-step overflow above), plus
the 2^31 positive case that proves the accumulation is not truncated to 32 bits.

Before readiness: maintainer agreement on the error/zero-length contract, native
API CI for the updated head, and valid 2D/3D plus zeroInfinity controls
on a supported device (910B3 available to the author in a future authorized run).
A3/950 behavior is untested. No performance claim is made.
