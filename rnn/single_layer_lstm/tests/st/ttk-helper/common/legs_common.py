#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The input side of one case-table row, identical on the NPU box and the GPU box.

WHY THIS FILE EXISTS. The two-legs experiment scores the SAME NPU outputs twice, against two
different third-party legs:

    golden    CPU, every input at DTYPE_PROMOTE_MAP[its declared dtype]      (both scorings)
    party A   CPU, every input at its own declared dtype                     (ours, so far)
    party B   CUDA, every input at float32                                   (upstream's, spec's)

Leg A runs on whichever box runs the scoring, and so does the golden; the NPU leg runs on a5.
For the comparison to mean anything, all four legs must read THE SAME NUMBERS -- the same FNV-1a
seed, the same draw order, the same snap to storage width. That is what this module is: the input
half of `census/worker_l2.py`, lifted so both boxes can call it instead of each growing its own copy.

NOTHING HERE IS NEW. Every function below is a verbatim lift, with its source cited on the line
above it. The only edits are mechanical:
  * `build_inputs` calls the local `build_inputs_raw` instead of `import worker` (worker.py imports
    nothing that a GPU box lacks, but shipping one file beats shipping two);
  * `run_leg` generalises `worker_l2.run_cpu_leg` over device, and its retry arm disables the
    device's own backend (oneDNN on cpu, cuDNN on cuda) instead of oneDNN unconditionally;
  * the leg width is a function passed in, rather than the `promote` bool, because leg B's width is
    a constant and not a function of the declared dtype.
There is no re-derivation of a seed, a range, a shape or a promotion table anywhere in this file.

THE REFERENCE LEGS CALL `torch._VF.lstm` DIRECTLY, AND THAT IS NOT AN ASSUMPTION.
`worker_l2` dispatches all three legs through `npu_vf_testkits.lstm`, whose forward entry is
(npu_vf_testkits/__init__.py, wheel 1.1.0, md5 57e07cf8531b0e54cc57a4d6676120b8):

    :46   _TORCH_NATIVE_DEVICES = ("cpu", "cuda", "mps", "xpu", "hip")
    :66-67 def _on_npu(t): return t.device.type not in _TORCH_NATIVE_DEVICES
    :83-86 if _on_npu(input): _ensure_registered(); return torch.ops.npu_vf_testkits.lstm(*args)
           return torch._VF.lstm(*args)

`args` is the caller's nine arguments untouched, so for a cpu or cuda `input` the call IS
`torch._VF.lstm`, not a transcription of it. `assert_vf_dispatch()` below proves that at runtime by
substitution rather than by reading, and the diff test runs it. NOTE THE SCOPE: this holds for
`lstm` (forward). `lstm_train` is a different function -- it clones the leaves, calls autograd and
returns gradients -- so nothing here licenses calling `torch._VF.lstm` for a backward row.

TF32 IS NOT TOUCHED. Leg B is defined as "whatever torch does on CUDA at float32 under its own
defaults", which is what upstream measured; `cudnn.allow_tf32` is therefore read and recorded
(`backend_flags`) and never written. The one place a flag is entered at all is the retry arm, and it
re-passes the process's current values rather than the signature's defaults.
"""

from __future__ import annotations

import ast
import contextlib
import csv
import functools
import math
import os
import sys

import torch


# --------------------------------------------------------------------------------------------
# ops-test-kit, located rather than vendored. The promotion table is ttk's and is read, not
# restated (worker_l2.py:86-89 makes the same point). ttk is not installed into either box's
# site-packages -- it is a source tree that the runs put on PYTHONPATH -- so find it the same way.
# The file is bit-identical on both boxes: md5(ttk/utilities/dtypes.py) = d5be489021ae0fba4930231711b67699
# on a5:/home/xc/vflstm-lane1/ops-test-kit and on gpu-20101:/home/test/xc-ops-test-kit.
# --------------------------------------------------------------------------------------------
_TTK_CANDIDATES = (
    os.environ.get("TTK_ROOT", ""),
    "/home/xc/vflstm-lane1/ops-test-kit",          # a5, inside container xc-lane1
    os.path.expanduser("~/xc-ops-test-kit"),       # gpu-20101, our own copy
)


def ensure_ttk() -> str:
    """Put ops-test-kit on sys.path and return its root. Idempotent."""
    try:
        import ttk  # noqa: F401
        return os.path.dirname(os.path.dirname(os.path.abspath(ttk.__file__)))
    except ImportError:
        pass
    for root in _TTK_CANDIDATES:
        if root and os.path.isdir(os.path.join(root, "ttk")):
            sys.path.insert(0, root)
            import ttk  # noqa: F401
            return root
    raise ImportError("ops-test-kit not found; set TTK_ROOT to the directory containing ttk/")


ensure_ttk()
from ttk.utilities.dtypes import DTYPE_PROMOTE_MAP  # noqa: E402


# --------------------------------------------------------------------------------------------
# worker.py:39-46, verbatim.
# --------------------------------------------------------------------------------------------
TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
}

# worker.py:84-87, verbatim. Carried because they decide TWO things about the inputs -- whether they
# are built at float64 and whether they are snapped -- so a run that drops them builds different
# numbers, not merely a differently-budgeted run.
GOLDEN_BYTES_LIMIT = 16 << 30
GOLDEN_MACS_PER_SEC = 1.5e11
GOLDEN_SECS_BUDGET = 120.0
GOLDEN_MAC_LIMIT = GOLDEN_MACS_PER_SEC * GOLDEN_SECS_BUDGET

# worker_l2.py:84, verbatim.
SLOT_NAMES = ("y", "h_n", "c_n")

# worker_l2.py:86-89, verbatim. A dtype absent from the table promotes to itself.
PROMOTE = {TORCH_DTYPE[k]: TORCH_DTYPE[v] for k, v in DTYPE_PROMOTE_MAP.items()
           if k in TORCH_DTYPE and v in TORCH_DTYPE}


# --------------------------------------------------------------------------------------------
# Row parsing -- worker.py:100-114, verbatim.
# --------------------------------------------------------------------------------------------
class _FoldFloat(ast.NodeTransformer):
    """`float('nan')` is not a literal, and the non-finite columns are written exactly that way."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if (isinstance(node.func, ast.Name) and node.func.id == "float"
                and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)):
            return ast.copy_location(ast.Constant(float(node.args[0].value)), node)
        return node


def lit(text: str):
    """literal_eval over a CSV cell, with `float('nan')` / `float('inf')` folded first."""
    tree = ast.parse(text.strip(), mode="eval")
    return ast.literal_eval(ast.fix_missing_locations(_FoldFloat().visit(tree)))


def first_line(exc: BaseException, limit=600) -> str:
    """worker.py:196-198, verbatim."""
    msg = f"{type(exc).__name__}: {exc}".replace("\n", " | ")
    return msg[:limit]


# --------------------------------------------------------------------------------------------
# Input synthesis -- worker.py:123-166 and worker_l2.py:94-142, verbatim.
# --------------------------------------------------------------------------------------------
def seed_of(name: str) -> int:
    h = 1469598103934665603
    for ch in name.encode():
        h = ((h ^ ch) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFF


def make(shape, lo, hi, gen, integer=False, dtype=torch.float64):
    """One input tensor from the row's declared closed interval.

    Built at float64 when a golden will consume it, so both legs see the same numbers; built at the
    row's own dtype when no golden is affordable, because a 65536x16384 float64 weight costs 8 GB to
    generate and the row is only going to be offered to the operator and refused.

    NaN / +-Inf arrive as a degenerate interval (v, v) -- they have to be filled, never sampled.
    """
    if integer:
        return torch.randint(int(lo), int(hi) + 1, tuple(shape), generator=gen, dtype=torch.int32)
    if isinstance(lo, float) and math.isnan(lo):
        return torch.full(tuple(shape), float("nan"), dtype=dtype)
    if lo == hi:
        return torch.full(tuple(shape), float(lo), dtype=dtype)
    return torch.rand(tuple(shape), generator=gen, dtype=dtype) * (hi - lo) + lo


def build_inputs_raw(row, build_dtype):
    """worker.build_inputs (worker.py:148-166), verbatim."""
    shapes = lit(row["tensor_view_shapes"])
    dtypes = lit(row["tensor_dtypes"])
    ranges = lit(row["input_data_ranges"])
    attrs = lit(row["attributes"])

    gen = torch.Generator().manual_seed(seed_of(row["testcase_name"]))
    integer = TORCH_DTYPE[dtypes[0]] in (torch.int32, torch.int64)

    mk = lambda s, r: make(s, r[0], r[1], gen, integer, build_dtype)  # noqa: E731
    x = mk(shapes[0], ranges[0])
    hx = [mk(s, r) for s, r in zip(shapes[1], ranges[1])]
    params = [mk(s, r) for s, r in zip(shapes[2], ranges[2])]
    # Per tensor, not per row: the reject table has a row whose w_ih is float64 against a float32
    # input, and collapsing that to dtypes[0] deletes the mismatch it is there to provoke.
    dts = (TORCH_DTYPE[dtypes[0]],
           [TORCH_DTYPE[d] for d in dtypes[1]],
           [TORCH_DTYPE[d] for d in dtypes[2]])
    return x, hx, params, attrs, dts


def snap(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """worker_l2.py:119-123, verbatim.

    float64 -> the row's storage width -> float64, so all three legs read the same numbers.
    """
    if t.dtype != torch.float64 or not dt.is_floating_point:
        return t
    return t.to(dt).to(torch.float64)


def build_inputs(row, build_dtype, quantise: bool):
    """worker_l2.build_inputs (worker_l2.py:132-142), verbatim but for the local call."""
    x, hx, params, attrs, dts = build_inputs_raw(row, build_dtype)
    if quantise:
        x = snap(x, dts[0])
        hx = [snap(t, d) for t, d in zip(hx, dts[1])]
        params = [snap(t, d) for t, d in zip(params, dts[2])]
    return x, hx, params, attrs, dts


def promoted(dt: torch.dtype) -> torch.dtype:
    """worker_l2.py:94-96, verbatim. The golden leg's width: one notch, per DTYPE_PROMOTE_MAP."""
    return PROMOTE.get(dt, dt)


def cost(row):
    """worker.py:169-184, verbatim.

    (host bytes at float64, gate MACs) -- only used to decide whether a golden is affordable.
    """
    shapes = lit(row["tensor_view_shapes"])
    attrs = lit(row["attributes"])
    x = shapes[0]
    if len(x) != 3:
        return 0, 0
    T, B = (x[1], x[0]) if attrs["batch_first"] else (x[0], x[1])
    I = x[2]
    H = shapes[1][0][-1] if shapes[1] and len(shapes[1][0]) == 3 else 0
    L = max(1, int(attrs["num_layers"]))
    elems = T * B * I + sum(math.prod(s) for s in shapes[1])
    for w in shapes[2]:
        elems += w[0] * w[1] if len(w) == 2 else w[0]
    macs = sum(4 * H * T * B * (w + H) for w in [I] + [H] * (L - 1))
    return elems * 8, macs


# --------------------------------------------------------------------------------------------
# One row, materialised. The body is the first half of worker_l2.run_npu (worker_l2.py:146-175)
# with the NPU call removed -- the affordability gate, the build dtype, the snap flag and the
# argument tail, which are the four things that decide what the legs read.
# --------------------------------------------------------------------------------------------
class Case:
    """Everything about one row that is upstream of any leg."""

    __slots__ = ("idx", "row", "meta", "x", "hx", "params", "attrs", "dts",
                 "args_tail", "refs_affordable", "ref_cost")

    def __init__(self, idx, row):
        self.idx = idx
        self.row = row
        self.meta = row_meta(idx, row)

        b64, macs = cost(row)
        self.refs_affordable = b64 <= GOLDEN_BYTES_LIMIT and macs <= GOLDEN_MAC_LIMIT
        self.ref_cost = {"host_gib_f64": b64 / float(1 << 30), "macs": macs,
                         "est_secs": macs / GOLDEN_MACS_PER_SEC}

        case_dt = TORCH_DTYPE[lit(row["tensor_dtypes"])[0]]
        self.x, self.hx, self.params, self.attrs, self.dts = build_inputs(
            row, torch.float64 if self.refs_affordable else case_dt, self.refs_affordable)
        self.args_tail = (self.attrs["has_biases"], self.attrs["num_layers"],
                          self.attrs["dropout"], self.attrs["train"],
                          self.attrs["bidirectional"], self.attrs["batch_first"])

    def as_state(self, npu_out=None):
        """The exact 6-tuple `worker_l2.run_cpu_leg` / `worker_l2.judge` expect, so the shipped
        code can be pointed at these inputs without a shim."""
        return (self.x, self.hx, self.params, self.args_tail, self.dts, npu_out)

    def tensors(self):
        """(name, tensor, declared dtype) for every input, in draw order -- for bit comparison."""
        out = [("x", self.x, self.dts[0])]
        out += [(f"hx[{i}]", t, d) for i, (t, d) in enumerate(zip(self.hx, self.dts[1]))]
        out += [(f"p[{i}]", t, d) for i, (t, d) in enumerate(zip(self.params, self.dts[2]))]
        return out


def row_meta(idx, row):
    """worker_l2.run_npu:146-155, verbatim -- the record header, minus the NPU fields."""
    rec = {"idx": idx, "name": row["testcase_name"], "api": row["api_name"],
           "dtype": lit(row["tensor_dtypes"])[0]}
    shapes = lit(row["tensor_view_shapes"])
    attrs = lit(row["attributes"])
    x0 = shapes[0]
    if len(x0) == 3:
        T, B = (x0[1], x0[0]) if attrs["batch_first"] else (x0[0], x0[1])
        h0 = shapes[1][0] if shapes[1] else ()   # a reject row may pass no states at all
        rec.update(T=T, B=B, I=x0[2], H=h0[-1] if len(h0) == 3 else None)
    rec.update(L=attrs["num_layers"], batch_first=attrs["batch_first"], train=attrs["train"])
    return rec


# --------------------------------------------------------------------------------------------
# The legs.
# --------------------------------------------------------------------------------------------
def width_golden(dt: torch.dtype) -> torch.dtype:
    """Golden: one notch up, per tensor. worker_l2.run_cpu_leg(promote=True)."""
    return promoted(dt)


def width_party_a(dt: torch.dtype) -> torch.dtype:
    """Leg A: the tensor's own declared width. worker_l2.run_cpu_leg(promote=False)."""
    return dt


def width_party_b(dt: torch.dtype) -> torch.dtype:
    """Leg B: float32, flat, every tensor -- upstream's `_VfThirdParty`, which hands
    `_vf_lstm(args, torch.float32, device)` and so converts each input tensor, not just the
    floating ones. On the forward table the two readings coincide: `assert_all_float` checks that
    the row declares no integer tensor, and every row of torch-vf-lstm-forward.csv passes it."""
    return torch.float32


LEG_WIDTHS = {"golden": width_golden, "party_a": width_party_a, "party_b": width_party_b}


def assert_all_float(case: Case) -> None:
    bad = [(n, d) for n, _t, d in case.tensors() if not d.is_floating_point]
    if bad:
        raise RuntimeError(f"row {case.idx} declares non-floating inputs {bad}; leg B's "
                           "'every tensor to float32' reading is not safe here")


def _disable_backend(device_type: str):
    """The retry arm's context, for the backend that just refused.

    `torch.backends.cudnn.flags` resets every flag it is not given to the SIGNATURE's default, not
    to the process's current value, so allow_tf32 is re-passed explicitly -- leg B is defined as
    torch's defaults and this file must not be the thing that changes them.
    """
    if device_type == "cuda":
        return torch.backends.cudnn.flags(
            enabled=False,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        )
    return torch.backends.mkldnn.flags(enabled=False)


_PRIMARY_BACKEND = {"cpu": "aten+onednn", "cuda": "aten+cudnn"}


def run_leg(case: Case, width, device="cpu", inference=False, backward=False):
    """worker_l2.run_cpu_leg (worker_l2.py:219-263), generalised over device, width and direction.

    `width` maps a tensor's DECLARED dtype to the dtype this leg runs it at -- per tensor, not per
    row, because a row may declare a float64 w_ih against a float32 input and one row-wide width
    deletes that. Pass `width_golden` / `width_party_a` / `width_party_b`.

    Returns (outputs, backend). `backend` is "aten+onednn" / "aten+cudnn" for the device's default
    dispatch and "aten" when that backend refused and its flag was turned off for a second attempt.

    WHY THERE IS A SECOND ATTEMPT (worker_l2.py:230-241, unchanged in substance). `torch._VF.lstm`
    on CPU hands float32 and bfloat16 to oneDNN (`use_mkldnn` in aten/src/ATen/native/RNN.cpp,
    guarded by `Context::userEnabledMkldnn`), and oneDNN's LSTM primitive descriptor refuses
    `hidden_size == 0`. That is a limitation of one backend, not of the operation -- ATen's own cell
    loop returns the correct empty tensors, and so does the leg at float64, which oneDNN never sees.
    Six rows of the forward table died on it, and because the refusal lands on whichever leg happens
    to be float32 they died wearing two different labels. The retry fires only after an exception,
    so a leg that answered is never re-run and never re-judged against a different backend, and
    `backend` is recorded per leg rather than inferred.

    ON CUDA the retry disables cuDNN but keeps execution on CUDA. This is an accepted
    PyTorch CUDA reference, not a rejected row. Backend labels record dispatch configuration,
    not proof that a particular library kernel ran; that requires a trace.
    """
    dev = torch.device(device)
    # `torch._VF.lstm` IS `npu_vf_testkits.lstm` for any device in _TORCH_NATIVE_DEVICES; see the
    # module docstring, and assert_vf_dispatch() for the runtime proof.
    #
    # THE BACKWARD ROW IS THE ONE PLACE THAT IDENTITY DOES NOT COVER. `lstm_train` clones the
    # leaves, calls autograd and returns 6 + len(params) tensors; `torch._VF.lstm` returns three and
    # knows nothing about a seed. So the backward table has to go through the wheel's own
    # `lstm_train` -- the same function the tested leg called -- and `grad_seed_dtype` has to be the
    # row's DECLARED width, not `width(...)` of it. Seeding at each leg's own width is the defect
    # npu_vf_testkits 1.2.0 exists to fix: the float64 golden and an fp16 tested leg then
    # differentiate different problems, and the seed's own rounding is charged to the operator.
    if backward:
        import npu_vf_testkits as K      # imported here: a forward-only caller must not need it
        if not hasattr(K, "last_grad_seed_dtype"):
            raise RuntimeError(
                "npu_vf_testkits %s predates the grad-seed fix; its gradient slots are not "
                "comparable across legs" % getattr(K, "__version__", "?"))
        K.last_grad_seed_dtype = None
        call = functools.partial(K.lstm_train, grad_seed_dtype=case.dts[0])
    else:
        call = torch._VF.lstm

    def attempt():
        # The dtype cast happens on the host and the result is then moved, so the rounding that
        # produces leg B's float32 inputs is the same round-to-nearest-even on both boxes and the
        # GPU never sees a number the CPU legs did not.
        #
        # `inference_mode` is not available to a backward row and is not silently ignored either:
        # autograd cannot record a graph inside it, so `lstm_train` would raise rather than return
        # wrong numbers. The caller passing both is a bug in the caller and is refused as one.
        if backward and inference:
            raise RuntimeError("run_leg: inference=True has no meaning for a backward row -- "
                               "autograd records no graph under inference_mode")
        with torch.inference_mode() if inference else contextlib.nullcontext():
            out = call(case.x.to(width(case.dts[0])).to(dev),
                       [t.to(width(d)).to(dev) for t, d in zip(case.hx, case.dts[1])],
                       [t.to(width(d)).to(dev) for t, d in zip(case.params, case.dts[2])],
                       *case.args_tail)
        outs = list(out if isinstance(out, (tuple, list)) else [out])
        if dev.type == "cuda":
            # Surface an async launch failure here, where the retry arm can still see it.
            torch.cuda.synchronize()
        if dev.type != "cpu":
            outs = [t.detach().cpu() for t in outs]
        return outs

    primary = _PRIMARY_BACKEND.get(dev.type, f"aten+{dev.type}")
    try:
        return attempt(), primary
    except RuntimeError as first:
        try:
            with _disable_backend(dev.type):
                return attempt(), "aten"
        except RuntimeError as second:
            # Both backends refused: that is a property of the call, not of oneDNN, and the record
            # has to carry both refusals or the next reader repeats this probe.
            raise RuntimeError(f"{primary}: {first} || aten: {second}") from first


def leg_widths_record(case: Case) -> dict:
    """The width each leg runs the row's PRIMARY dtype at -- worker_l2.judge:344-345's field,
    extended with leg B."""
    dt = case.dts[0]
    return {"golden": str(promoted(dt)).replace("torch.", ""),
            "party_a": str(dt).replace("torch.", ""),
            "party_b": "float32"}


def backend_flags() -> dict:
    """Read-only snapshot of the numeric knobs a leg's backend answers to. Recorded with every
    run because leg B's whole point is that it is torch's DEFAULTS on CUDA -- a record without
    these cannot be checked against upstream's."""
    rec = {"mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
           "torch": torch.__version__}
    if torch.cuda.is_available():
        rec.update(cudnn_enabled=bool(torch.backends.cudnn.enabled),
                   cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                   cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                   cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
                   matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                   cudnn_version=torch.backends.cudnn.version(),
                   device_name=torch.cuda.get_device_name(0))
    return rec


# --------------------------------------------------------------------------------------------
# The one claim this file makes about somebody else's code, checked instead of cited.
# --------------------------------------------------------------------------------------------
def assert_vf_dispatch() -> str:
    """Prove that `npu_vf_testkits.lstm` on a non-NPU tensor calls `torch._VF.lstm` with the
    caller's arguments unchanged -- by substitution, not by reading the source.

    Returns the wheel's version string. Raises if npu_vf_testkits is importable and does NOT
    forward; returns "absent" if it is not importable (the GPU box has no reason to have it, and
    the equivalence it asserts was established on the box that does).
    """
    try:
        import npu_vf_testkits as K
    except ImportError:
        return "absent"

    seen = {}
    real = torch._VF.lstm                    # `torch._VF` resolves `lstm` through __getattr__,
    # so it has no `lstm` of its own; a plain setattr shadows it and delattr puts it back.

    def spy(*args):
        seen["args"] = args
        return real(*args)

    torch._VF.lstm = spy
    try:
        x = torch.zeros(1, 1, 2, dtype=torch.float32)
        hx = [torch.zeros(1, 1, 3, dtype=torch.float32) for _ in range(2)]
        p = [torch.zeros(12, 2), torch.zeros(12, 3), torch.zeros(12), torch.zeros(12)]
        args = (x, hx, p, True, 1, 0.0, True, False, False)
        K.lstm(*args)
    finally:
        del torch._VF.lstm
        assert torch._VF.lstm is not spy

    if "args" not in seen:
        raise RuntimeError("npu_vf_testkits.lstm did NOT route a cpu tensor to torch._VF.lstm")
    got = seen["args"]
    # Identity, not equality: the point is that the nine arguments are FORWARDED, not rebuilt.
    if not (got[0] is args[0] and got[1] is args[1] and got[2] is args[2]
            and tuple(got[3:]) == tuple(args[3:])):
        raise RuntimeError(f"npu_vf_testkits.lstm altered the argument list: {got!r} != {args!r}")
    return getattr(K, "__version__", "?")


PROMOTE_EXPECTED = {"float16": "float32", "bfloat16": "float32", "float32": "float64"}


def assert_promote_map():
    """The three entries this experiment depends on, read back from ttk rather than assumed."""
    got = {k: DTYPE_PROMOTE_MAP.get(k) for k in PROMOTE_EXPECTED}
    if got != PROMOTE_EXPECTED:
        raise RuntimeError(f"ttk DTYPE_PROMOTE_MAP moved: {got} != {PROMOTE_EXPECTED}")
    return got


def load_rows(csv_path):
    return list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
