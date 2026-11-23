"""Operator-local migration adapters for legacy non-ASC frontend helpers.

All emitted operations use installed public 0.8.0/0.8.2 APIs. New complete ASC GMM
resources/cube/supply modules must use their direct, explicit contracts instead.
Unsupported legacy controls fail explicitly; nothing is attached as a guessed IR
attribute. Full-kernel CPU/native validation remains required after migration.
"""
from dataclasses import dataclass
import cannbotdsl as dsl
from cannbotdsl import dtypes, make_layout
# 0.8.0 calls the zero-copy storage view `reinterpret`; 0.8.2 renamed it
# `from_tensor`. Keep the original allocation/resource identity and byte
# offset through the public operation. Do not replace it with a raw pointer
# view, which would hide the producer/consumer resource from the compiler.
if dsl.__version__ == '0.8.0':
    from cannbotdsl import reinterpret as _storage_view
else:
    from cannbotdsl import from_tensor as _storage_view
from cannbotdsl.tensor import MemLoc
from cannbotdsl.ops.memcpy import mem_copy as _copy, copy_options
from cannbotdsl.ops.matmul import matmul as _matmul
from cannbotdsl.ops.sync import onchip_rewind as channel_rewind


def clear_fp8_saturation_ctrl(value):
    """Clear only CTRL bit48, including when the saved i64 has bit63 set.

    0.8.0 lacks scalar ``&``. Unsigned power-of-two division/remainder
    expresses the same bit selection with public scalar operations. Keep
    the saved original CTRL for the existing restoration at kernel exit.
    """
    if dsl.__version__ == '0.8.0':
        unsigned = dtypes.uint64(value)
        bit48 = (unsigned // dtypes.uint64(281474976710656)) % dtypes.uint64(2)
        return dtypes.int64(unsigned - bit48 * dtypes.uint64(281474976710656))
    return value & dtypes.int64(-281474976710657)


def _fix_convert(src, dtype, *, scale=None):
    if dsl.__version__ == '0.8.0':
        return dsl.convert(src, dtype, scale=scale)
    return src.convert(dtype, scale=scale)


def row_copy_source(source, elements):
    """Avoid an unsupported flattened GM destination in 0.8.0 only."""
    if dsl.__version__ == '0.8.0':
        return source.view(1, elements)
    return source


def dense_workspace_input(workspace, layout, name):
    """Keep shared dense inputs on the canonical typed workspace binding."""
    if dsl.__version__ == '0.8.0' and name not in ('shared_gathered', 'shared_activated'):
        raise ValueError('Only shared dense BF16 input regions may be rebound')
    return layout.view(workspace, name)


def workspace_region_gm_view(workspace, *, byte_offset, dtype, shape, stride,
                             element_bytes, payload_bytes, total_bytes):
    """Bind a validated080 GM region with its actual emitted pointer type.

    The080 emitter otherwise uses the byte workspace root for FIX targets,
    selecting FP32->8bit quantization and byte-sized address increments.
    This helper accepts the complete original GM allocation only. Never
    rebind UB/L1/L0 resources or pass an already sliced workspace here.
    """
    if dsl.__version__ != '0.8.0':
        raise RuntimeError('Explicit GM root binding is only needed on080')
    if workspace.memloc != MemLoc.GM or workspace.dtype != dtypes.uint8:
        raise ValueError('Expected the original one-dimensional byte workspace')
    if tuple(workspace.shape) != (total_bytes,) or tuple(workspace.stride) != (1,):
        raise ValueError('Workspace must be the unsliced allocation, not a derived view')
    if not isinstance(byte_offset, int) or byte_offset < 0 or byte_offset % element_bytes:
        raise ValueError('Invalid GM byte offset/alignment')
    if len(shape) != len(stride) or any(not isinstance(x, int) or x < 0 for x in (*shape, *stride)):
        raise ValueError('Expected nonnegative static GM shape/element strides')
    span = 0 if any(x == 0 for x in shape) else (1 + sum((n - 1) * s for n, s in zip(shape, stride))) * element_bytes
    if span > payload_bytes or byte_offset + span > total_bytes:
        raise ValueError('Typed GM view exceeds its canonical region/allocation')
    # The old private getter strips view origins. Only the full original
    # byte allocation above is passed; all offsets below are explicit bytes.
    from cannbotdsl.ops.sync import _tensor_to_gm_addr
    from cannbotdsl.tensor import make_pointer, make_tensor
    from cannbotdsl.types._numeric import Int64
    address = Int64(_tensor_to_gm_addr(workspace)) + Int64(byte_offset)
    return make_tensor(make_pointer(dtype, address, MemLoc.GM),
                       make_layout(tuple(shape), stride=tuple(stride)))


def Buffer(mem_loc, shape, dtype, *, data_format=None):
    if mem_loc == MemLoc.L0A and dtype == dtypes.bfloat16 and data_format == 'zn':
        # Public 0.8.2 MMAD consumes A[M,K] in its native compact NZ order.
        # The producer is bound to this same layout, so the L1->L0 copy
        # performs the physical mapping rather than relabeling written bytes.
        data_format = 'nz'
    if data_format == 'zn':
        if len(shape) != 2:
            raise ValueError('legacy zn buffer requires a rank2 explicit layout')
        return dsl.Buffer(mem_loc, dtype, make_layout((shape[1], shape[0])), data_format='nz').permute(1, 0)
    return dsl.Buffer(mem_loc, dtype, make_layout(shape), data_format=data_format)


class Channel:
    """Legacy cursor spelling over the real public RingBuffer resource."""
    def __init__(self, mem_loc, shape, dtype, *, depth, data_format=None):
        if mem_loc == MemLoc.L0A and dtype == dtypes.bfloat16 and data_format == 'zn':
            data_format = 'nz'
        self._transposed = data_format == 'zn'
        self._depth = depth
        if self._transposed:
            if len(shape) != 2:
                raise ValueError('legacy zn ring requires a rank2 explicit layout')
            shape = (shape[1], shape[0])
            data_format = 'nz'
        self._ring = dsl.RingBuffer(mem_loc, dtype, make_layout(shape), depth=depth, data_format=data_format)

    def produce(self):
        selected = self._ring.next_write()
        if self._transposed:
            selected = selected.permute(1, 0)
        return selected

    def consume(self):
        selected = self._ring.next_read()
        if self._transposed:
            selected = selected.permute(1, 0)
        return selected

    @property
    def depth(self):
        return self._depth


def reinterpret(input, dtype=None, shape=None, *, stride=None, offset=0, data_format=None):
    layout = None
    if shape is not None:
        layout = make_layout(shape, stride=stride)
    elif stride is not None:
        raise ValueError('reinterpret stride requires explicit shape')
    return _storage_view(input, dtype=dtype, layout=layout, offset=offset, data_format=data_format)


@dataclass(frozen=True)
class _LegacyCopyPlan:
    format_transform: str | None = None
    transpose: bool = False


def make_copy_engine(*, format_transform=None, transpose=False, **unsupported):
    if unsupported:
        raise TypeError('Unmigrated legacy copy engine controls: '+str(sorted(unsupported)))
    if format_transform not in (None, 'nd2nz', 'mx_scale_and', 'mx_scale_bdn', 'mx_scale_bnd', 'transpose'):
        raise ValueError('Unmigrated legacy format transform: '+str(format_transform))
    return _LegacyCopyPlan(format_transform, transpose or format_transform == 'transpose')


def mem_copy(dst, src, *, engine=None, transpose=None, deq_scale=None, mx_scale=None,
             unit_flag=0, dst_subblock=None, l2_cache_ctl=0, atomic_add=False, **unsupported):
    if unsupported:
        raise TypeError('Unmigrated legacy copy controls: '+str(sorted(unsupported)))
    if engine is not None and not isinstance(engine, _LegacyCopyPlan):
        raise TypeError('Expected the operator-local immutable legacy copy plan')
    transform = None if engine is None else engine.format_transform
    do_transpose = bool(transpose) if transpose is not None else bool(engine is not None and engine.transpose)
    if transform == 'mx_scale_and':
        src = src.flatten(1, 2)
    elif transform == 'mx_scale_bdn':
        src = src.flatten(1, 2).permute(1, 0)
    elif transform == 'mx_scale_bnd':
        src = src.permute(1, 0, 2).flatten(1, 2).permute(1, 0)
    elif do_transpose:
        src = src.permute(1, 0)
    if not isinstance(src, (tuple, list)) and not isinstance(dst, (tuple, list)):
        if len(src.shape) != len(dst.shape):
            # Legacy rank-changing copies describe the same ordered logical
            # stream. Public flatten retains the actual address recurrence
            # and rejects a non-representable layout instead of guessing it.
            if len(dst.shape) == 1:
                src = src.flatten()
            elif len(src.shape) == 1:
                dst = dst.flatten()
            else:
                raise ValueError('legacy copy requires an explicit equal-rank view')
    if deq_scale is not None:
        src = _fix_convert(src, dst.dtype, scale=deq_scale)
    elif not isinstance(src, (tuple, list)) and not isinstance(dst, (tuple, list)):
        if src.memloc == MemLoc.L0C and src.dtype != dst.dtype:
            src = _fix_convert(src, dst.dtype)
    controls = dict(unit_flag=unit_flag, l2_cache_ctl=l2_cache_ctl, atomic_add=atomic_add)
    if mx_scale is not None:
        controls['mx_scale'] = mx_scale
    if dst_subblock is not None:
        controls['dst_subblock'] = dst_subblock
    _copy(dst, src, options=copy_options(**controls))


def matmul(dst, lhs, rhs, *, init=True, unit_flag=0, disable_gemv=True, mx_mode=False):
    # Legacy helper resources declare B as [N,K]. Public0.8.2 matmul uses [K,N].
    return _matmul(dst, lhs, rhs.permute(1, 0), init=init, unit_flag=unit_flag,
                   disable_gemv=disable_gemv, mx_mode=mx_mode)


def tile_view(input, tiler, coord):
    """Legalize legacy prefix-spanning tiles without changing their addresses.

    Legacy helpers used tile_slice(matrix, (columns,), (row,)) for a row.
    That origin is within the backing matrix but outside the trailing axis;
    stock0.8.2 correctly clips it to an empty tail for row>=1. Collapse only
    contiguous leading axes into the first tiled axis before selecting it.
    A fully ranked tile is unchanged. This is an operator adapter, not a
    framework bounds-check bypass: the full backing domain is still checked.
    """
    from cannbotdsl.tensor import tile_slice
    if not isinstance(tiler, (tuple, list)) or not isinstance(coord, (tuple, list)):
        raise TypeError('Legacy tile adapter requires explicit flat shape/coordinate tuples')
    if len(tiler) != len(coord) or not tiler:
        raise ValueError('Legacy tile adapter requires equally ranked nonempty tuples')
    rank = len(input.shape)
    target_rank = len(tiler)
    if rank > target_rank:
        last = rank - target_rank
        shape, stride = input.shape, input.stride
        for axis in range(last):
            if not all(type(value) is int for value in (shape[axis], shape[axis + 1], stride[axis], stride[axis + 1])):
                raise ValueError('Prefix tile adapter needs statically proven contiguous leading axes')
            if shape[axis] != 1 and stride[axis] != shape[axis + 1] * stride[axis + 1]:
                raise ValueError('Prefix tile adapter cannot flatten a pitched leading domain')
        input = input.flatten(0, last)
    return tile_slice(input, tiler, coord)
