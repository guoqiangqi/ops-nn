# CTCLoss host length validation proposal

Native regression filter: `l2_ctc_loss_lengths_test.*` (seven invalid-length cases and three valid shape controls).
The directory is registered by `add_modules_ut_sources` in its existing CMakeLists.

The candidate rejects negative input/target lengths, input lengths above T,
concatenated target sums outside int64, and lengths for which `2*S+1` or its eight-element alignment overflows.
Padded 2D targets need only their maximum; their unused sum is not computed.
Zero lengths retain the existing host behavior; this does not establish device
support for every zero-length combination. `targetLength > inputLength` is not
newly rejected, preserving infinity/zeroInfinity semantics.

Local qualification is limited to source-extracted C++ helpers with explicit
metadata/output-shape doubles under UBSan. It is not native SDK or NPU execution.
The previous eight tests passed in the native `UT_Test_opapi` job on 2026-11-01
at head `91bfb44af798e2c4a485e943730bbc6f71542ed1` (eight unique tests, not sixteen).
The two new registered tests add valid 1D concatenated targets for 2D/3D
logProbs, nonuniform lengths including zero, both zeroInfinity modes, and a
non-overflowing sum/storage mismatch. They have not yet run in native CI.
Before readiness: maintainer agreement on the error/zero-length contract, native
API CI for the updated head, and valid 2D/3D plus zeroInfinity controls
on a supported device (910B3 available to the author in a future authorized run).
A3/950 behavior is untested. No performance claim is made.
