# TP8/B8 ReplaySSM with CCU-MS

The published Native artifacts are built with DSL 0.8.0 for Ascend 950,
32 AIC / 64 AIV, TP8 with
per-rank B8 (gathered B64), S8/N12/H7168/D128.
Input is BF16 `[64,8,7168]`; output is the fully reduced/scattered
BF16 local shard `[8,8,7168]`. Commit and AllGather remain in the caller.

```python
from ops.mega_recurrent_kda_replayssm_mc2 import mega_recurrent_kda_replayssm_mc2

output = mega_recurrent_kda_replayssm_mc2(
    *original_18_tensors, scale, lower_bound, rms_norm_eps, group=rs_group,
)
```

Communication uses the fixed 28-lane program. Every publication processes all
28 four-KiB pages. Its Data mission references 224 four-KiB CCU buffers, 28
events and 28 loop engines, reused across eight publications. These are program
requirements, not measured additional physical allocation for the process.

Communication buffers, streams, registered memory, channels and the Control/Data
plan are cached once per caller group, device and hidden shape. Layer weights
and mathematical arguments keep separate bindings. Adding another layer with
the same communication geometry does not register another CCU program.
Initialization failures keep their partial roots until explicit cleanup and do
not trigger repeated resource acquisition on subsequent calls.

The implementation first queries the caller group's explicitly bound instance
through `HcclCommQueryAssignedCcuIns` when available. If that API is absent,
unsupported, or reports no explicit binding, it queries the communicator-owned
instance through `HcclCommQueryCcuIns`. A successful assigned query never triggers
the communicator-owned query. Both handles are borrowed; the operator never calls
`HcommCcuInsCreate` or `HcommCcuInsDestroy`. The communicator-owned query may
initialize that instance if it does not exist. Control observes
OProj publication flags while Data reduces ready chunks. Initialization queries each Control/Data program request and the associated
instance total capacity before registration. Concurrent Control/Data requests
are added, not compared independently. Total capacities do not subtract pinned
resource use; the actual paired registration transaction checks remaining
resources and instruction regions. Failed registration closes its round before
returning an error. Registration must succeed before any task is launched. Available quotas for buffers, events,
variables, instructions and missions depend on the caller's runtime/instance;
a buffer count alone does not establish that every deployment has capacity.

Conv/replay buffers update in place; checkpoint is read-only. Projection weights
retain their NZ storage. Eagerly warm each group/layer binding before graph
capture. Private CCU workspace and synchronization addresses stay fixed;
hidden/checkpoint/indices/counts may be graph-produced tensors. Each call returns
a fresh graph-managed output. Serialize bindings sharing a group/CCU instance,
retain input roots while graphs are alive, and clear cached bindings only after
retiring all graphs and before destroying the caller-owned group. Clearing a
binding does not promise release of HCCL-owned CCU reservations.

Prepare a caller-owned group with the CCU-MS resources required by this program.
AG, RS and MC2 may share that business group; the package does not create extra
groups. Global HCCL selector and expansion settings are not operator entry
requirements. If the packaged tuner is selected, its strict policy applies only
to the binding's registered ReduceScatter scope.

Whole-model execution can keep the DSL default Native policy, `prefer`: matching
artifacts are loaded, while other operators retain their normal compilation
path. `CANNBOTDSL_NATIVE_BINARY_MODE=require` is an optional standalone coverage
check and applies to every DSL compilation in the process; it is not required
by this operator. Warm the model's actual specializations before graph capture.

The runtime does not reject a DSL installation or build receipt solely because
its version string differs from the source's build version. Source/resource
hashes, Native loading/ABI checks and actual CCU resource checks remain in force;
this does not establish compatibility with untested SDK releases. Packaged and
explicit-directory Native entries are not prohibited from sharing a process.

```sh
python net/native_package/build.py --operator mega_recurrent_kda_replayssm_mc2 --target dav-3510
python -m pytest test/mega_recurrent_kda_replayssm_mc2 --run-mc2
python test/mega_recurrent_kda_replayssm_mc2/probe_tp8_replayssm_direct.py
```

The direct probe starts eight workers without a site scheduler or fixed source
SHA checks. On shared hardware, launch it through the site's scheduler.
Standalone operator profiling, offline reanalysis and independent numerical
checks are described in [PROBE.md](../../test/mega_recurrent_kda_replayssm_mc2/PROBE.md).
