# CTCLoss host length validation proposal

Native regression filter: `l2_ctc_loss_lengths_test.*` (six invalid-length cases and two valid shape controls).
The directory is registered by `add_modules_ut_sources` in its existing CMakeLists.

The candidate rejects negative input/target lengths, input lengths above T,
concatenated target sums outside int64, and lengths for which `2*S+1` or its eight-element alignment overflows.
Padded 2D targets need only their maximum; their unused sum is not computed.
Zero lengths retain the existing host behavior; this does not establish device
support for every zero-length combination. `targetLength > inputLength` is not
newly rejected, preserving infinity/zeroInfinity semantics.

Local qualification is limited to source-extracted C++ helpers with explicit
metadata/output-shape doubles under UBSan. It is not native SDK or NPU execution.
Before readiness: maintainer agreement on the error/zero-length contract, project
native API CI including the eight cases, and valid 2D/3D plus zeroInfinity controls
on a supported device (910B3 available to the author in a future authorized run).
A3/950 behavior is untested. No performance claim is made.
