"""MegaKDA PA/Replay with an in-operator CCU-MS ReduceScatter."""

import ctypes
from datetime import timedelta
from itertools import product
import json
from pathlib import Path
import threading
import time
import uuid

import torch
import torch.distributed as dist
from cannbotdsl.aot import export

if __package__:
    from .mega_recurrent_kda_mc2_compute import InputValidation, _MX_FORMATS, implementation
    from .mega_recurrent_kda_mc2_common import D, HIDDEN_SIZE, S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH, TP8_HEADS, TP8_TP_DEGREE
    from .mega_recurrent_kda_mc2_kernel import compile_tp8_producer, prepare_tp8_producer, publication_rows
else:
    from mega_recurrent_kda_mc2_compute import InputValidation, _MX_FORMATS, implementation
    from mega_recurrent_kda_mc2_common import D, HIDDEN_SIZE, S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH, TP8_HEADS, TP8_TP_DEGREE
    from mega_recurrent_kda_mc2_kernel import compile_tp8_producer, prepare_tp8_producer, publication_rows


_TP = TP8_TP_DEGREE
_SEQUENCES = (S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH)
_COMPACT_B1_S8 = (1, S8_SEQUENCE_LENGTH)
_COMPACT_S8_LAYOUTS = {
    _COMPACT_B1_S8: 'compact_b1_s8',
    (3, S8_SEQUENCE_LENGTH): 'compact_b3_s8_single_base_inline_finish',
    (4, S8_SEQUENCE_LENGTH): 'compact_b4_s8_single_base_inline_finish',
    (5, S8_SEQUENCE_LENGTH): 'compact_b5_s8_two_pass_inline_finish',
    **{(b, S4_SEQUENCE_LENGTH): f'compact_b{b}_s4_inline_finish' for b in range(1, 9)},
}
_STATE = ('conv_state', 'replay_u', 'replay_k', 'replay_decay')
_FIELDS = (
    'hidden_states', 'qkv_projection_weight', 'decay_projection_a_weight',
    'decay_projection_b_weight', 'beta_projection_weight', 'output_gate_projection_weight',
    'output_norm_weight', 'output_projection_weight', 'conv1d_weight', 'conv_state',
    'checkpoint_state', 'replay_u', 'replay_k', 'replay_decay', 'state_indices',
    'conv_num_accepted_tokens', 'A_log', 'dt_bias', 'scale', 'lower_bound', 'rms_norm_eps', 'mx_scale',
)
_LOCK = threading.RLock()
_BINDINGS = {}
_FAILED_BINDINGS = {}


def _metadata(arguments):
    tensors = InputValidation.mega_metadata(arguments)
    if arguments['beta_projection_weight'].shape[0] != TP8_HEADS:
        raise ValueError('The CCU producer requires twelve local heads for TP8')
    return tensors, _output_shape(arguments['hidden_states'])


def _output_shape(x):
    if (x.ndim != 3 or x.shape[1] not in _SEQUENCES or x.shape[2] != HIDDEN_SIZE or x.shape[0] % _TP
            or not 1 <= x.shape[0] // _TP <= 16):
        raise ValueError('The CCU producer requires TP8, BSH S4/S8 and per-rank batch 1..16')
    return x.shape[0] // _TP, x.shape[1], HIDDEN_SIZE


def _acquire_mesh(hccl, comm, group, key):
    """Choose reciprocal UBC_CTP endpoints on one die per rank."""
    rank = dist.get_rank(group)
    peers = [peer for peer in range(_TP) if peer != rank]
    layer = hccl.get_rank_graph_layers(comm)[0]
    endpoint_info = hccl._libhccl_fwk.HcclRankGraphGetEndpointInfo
    endpoint_info.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(hccl.EndpointDesc),
        ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p,
    ]
    endpoint_info.restype = ctypes.c_int

    def die(endpoint):
        value = ctypes.c_uint32()
        status = endpoint_info(comm, rank, ctypes.byref(endpoint), 1,
                               ctypes.sizeof(value), ctypes.byref(value))
        if status:
            raise RuntimeError(f'HcclRankGraphGetEndpointInfo(DIE_ID) returned {status}')
        return value.value

    def identity(endpoint):
        width = 4 if endpoint.commAddr.type in (0, 2) else 16
        return [endpoint.protocol, endpoint.commAddr.type, bytes(endpoint.commAddr.raws)[:width].hex()]

    links_by_peer = {}
    routes = []
    for peer in peers:
        links, _ = hccl.get_links(comm, layer, rank, peer)
        candidates = []
        for entry in links:
            link = hccl.CommLink.from_buffer_copy(bytes(entry))
            if link.linkAttr.linkProtocol == hccl.COMM_PROTOCOL_UBC_CTP:
                route = [peer, die(link.srcEndpointDesc), identity(link.srcEndpointDesc),
                         identity(link.dstEndpointDesc)]
                candidates.append((route, link))
                routes.append(route)
        if not candidates:
            raise RuntimeError(f'No CCU UBC_CTP link from rank {rank} to {peer}')
        links_by_peer[peer] = candidates

    store = dist.distributed_c10d._get_default_store()
    keys = [f'{key}/{r}' for r in range(_TP)]
    store.set(keys[rank], json.dumps(routes))
    store.wait(keys, timedelta(seconds=120))
    all_routes = [json.loads(store.get(k)) for k in keys]

    def reciprocal(src, route, dies):
        dst, src_die, src_ep, dst_ep = route
        return src_die == dies[src] and [src, dies[dst], dst_ep, src_ep] in all_routes[dst]

    choices = [sorted({row[1] for row in rows}) for rows in all_routes]
    dies = next((candidate for candidate in product(*choices)
                 if all(
                     all(any(r[0] == peer and reciprocal(src, r, candidate) for r in rows)
                         for peer in range(_TP) if src != peer)
                     for src, rows in enumerate(all_routes))), None)
    if dies is None:
        raise RuntimeError('No reciprocal single-die CCU mesh for this TP8 group')

    descriptions = (hccl.HcclChannelDesc * len(peers))()
    for i, peer in enumerate(peers):
        # Both peers use the lower rank's route order. Local link enumeration
        # can differ across endpoints even when several routes are reciprocal.
        src, dst = sorted((rank, peer))
        _, _, src_ep, dst_ep = next(route for route in all_routes[src]
                                   if route[0] == dst and reciprocal(src, route, dies))
        if rank != src:
            src_ep, dst_ep = dst_ep, src_ep
        selected = [peer, dies[rank], src_ep, dst_ep]
        link = next(link for route, link in links_by_peer[peer] if route == selected)
        desc = descriptions[i]
        hccl.init_channel_desc(desc)
        desc.remote_rank = peer
        desc.channel_protocol = hccl.COMM_PROTOCOL_UBC_CTP
        desc.notify_num = 3
        desc.local_endpoint = link.srcEndpointDesc
        desc.remote_endpoint = link.dstEndpointDesc
        desc.mem_handles = None
        desc.mem_handle_num = 0
    channels = (ctypes.c_uint64 * len(peers))()
    acquire = hccl._libhccl_fwk.HcclChannelAcquire
    acquire.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(hccl.HcclChannelDesc),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
    ]
    acquire.restype = ctypes.c_int
    status = acquire(comm, 5, descriptions, len(peers), channels)
    if status:
        raise RuntimeError(f'HcclChannelAcquire (CCU-MS) returned {status} on rank {rank}')
    return channels, dies[rank]


def _source_metadata_epoch(store, key, rank, timeout=120):
    """Acknowledge a fresh coordinator epoch before publishing source metadata."""
    prefix = f'{key}/source-metadata'
    sequence = store.add(f'{prefix}/sequence/{rank}', 1)
    nonce = f'{sequence}-{uuid.uuid4().hex}'
    store.set(f'{prefix}/request/{rank}', nonce)
    deadline = time.monotonic() + timeout

    if rank == 0:
        epoch = nonce
        participants = [None] * _TP
        participants[0] = nonce
        requests = {}
        while any(value is None for value in participants):
            for peer in range(1, _TP):
                if participants[peer] is not None:
                    continue
                request_key = f'{prefix}/request/{peer}'
                if not store.check([request_key]):
                    continue
                request = store.get(request_key).decode('ascii')
                if request != requests.get(peer):
                    store.set(f'{prefix}/challenge/{peer}/{request}', epoch)
                    requests[peer] = request
                ack_key = f'{prefix}/{epoch}/ack/{peer}/{request}'
                if store.check([ack_key]) and store.get(ack_key).decode('ascii') == request:
                    participants[peer] = request
            if time.monotonic() >= deadline:
                raise RuntimeError('Timed out acknowledging the current CCU source metadata participants')
            if any(value is None for value in participants):
                time.sleep(.01)
        store.set(f'{prefix}/{epoch}/participants', json.dumps(participants))
    else:
        challenge = f'{prefix}/challenge/{rank}/{nonce}'
        store.wait([challenge], timedelta(seconds=timeout))
        epoch = store.get(challenge).decode('ascii')
        store.set(f'{prefix}/{epoch}/ack/{rank}/{nonce}', nonce)
        accepted = f'{prefix}/{epoch}/participants'
        store.wait([accepted], timedelta(seconds=max(.001, deadline - time.monotonic())))
        participants = json.loads(store.get(accepted))
        if len(participants) != _TP or participants[0] != epoch or participants[rank] != nonce:
            raise RuntimeError('The CCU source metadata epoch accepted a different participant')
    return epoch, participants


def _exchange_compact_sources(lib, group, key, source, shape):
    """Exchange registered source metadata eagerly for one binding lifetime."""
    rank = dist.get_rank(group)
    address = source.data_ptr()
    size = source.numel() * source.element_size()
    token = ctypes.c_uint64()
    if lib.mc2_column_source_token(address, size, ctypes.byref(token)):
        detail = lib.mc2_column_error()
        raise RuntimeError(f'Export CCU source token: {detail.decode(errors="replace") if detail else "CCU runtime error"}')
    store = dist.distributed_c10d._get_default_store()
    epoch, participants = _source_metadata_epoch(store, key, rank)
    keys = [f'{key}/source-metadata/{epoch}/table/{peer}' for peer in range(_TP)]
    record = {'rank': rank, 'epoch': epoch, 'participant': participants[rank],
              'shape': list(shape), 'bytes': size, 'source': address, 'token': token.value}
    store.set(keys[rank], json.dumps(record))
    store.wait(keys, timedelta(seconds=120))
    records = [json.loads(store.get(peer_key)) for peer_key in keys]
    for peer, metadata in enumerate(records):
        if (metadata.get('rank') != peer or metadata.get('epoch') != epoch
                or metadata.get('participant') != participants[peer] or metadata.get('shape') != list(shape)
                or metadata.get('bytes') != size):
            raise RuntimeError(f'Inconsistent CCU source metadata from rank {peer}')
        for field in ('source', 'token'):
            value = metadata.get(field)
            if type(value) is not int or not (0 <= value < 1 << 64) or (field == 'source' and value == 0):
                raise RuntimeError(f'Invalid CCU source {field} from rank {peer}')
    if records[rank] != record:
        raise RuntimeError('The exchanged CCU metadata does not match the local registered source')
    words = ctypes.c_uint64 * _TP
    return (words(*(item['source'] for item in records)), words(*(item['token'] for item in records)),
            epoch.encode('ascii'))


def _load_communication(path, *, compact_s8=False, prepare_peer_sources=False):
    lib = ctypes.CDLL(str(path))

    def declare(name, restype, *argtypes):
        fn = getattr(lib, 'mc2_column_' + name)
        fn.argtypes = list(argtypes)
        fn.restype = restype

    ptr, u32, u64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
    declare('error', ctypes.c_char_p)
    declare('prepare_v2', ptr, ptr, u32, u32, u32, u32, u32, ctypes.POINTER(u64), u64, u64, u64, u64)
    if prepare_peer_sources:
        declare('source_token', ctypes.c_int, u64, u64, ctypes.POINTER(u64))
        declare('prepare_v3', ptr, ptr, u32, u32, u32, u32, u32, ctypes.POINTER(u64),
                u64, u64, u64, u64, ctypes.POINTER(u64), ctypes.POINTER(u64), u32, ctypes.c_char_p)
    declare('set_target', ctypes.c_int, ptr, u64)
    for stage in ('ready', 'data', 'ready_serial', 'data_serial', 'finish'):
        declare('launch_' + stage, ctypes.c_int, ptr, ptr)
    if compact_s8:
        declare('launch_single_s8', ctypes.c_int, ptr, ptr)
    declare('free', None, ptr)
    return lib


class _Binding:
    def __init__(self, group, group_key, hidden, library):
        from cannbotdsl.ops.distributed import _hccl

        self.group = group
        self.device = hidden.device
        self.shape = _output_shape(hidden)
        self.workspaces = {}
        self.last_eager = None
        self.failed = False
        self.plan = None
        self.producers = {}
        backend = group._get_backend(self.device)
        if backend.options.hccl_config.get('hccl_op_expansion_mode') != 5:
            raise ValueError('MC2 requires a dedicated HCCL group configured with CCU-MS mode 5')
        mb, seq, width = self.shape
        self.compact_s8 = (mb, seq) in _COMPACT_S8_LAYOUTS
        prepare_peer_sources = (seq == S8_SEQUENCE_LENGTH and mb in (3, 4, 5)) or (seq == S4_SEQUENCE_LENGTH and 1 <= mb <= 8)
        self.lib = _load_communication(library, compact_s8=self.compact_s8,
                                       prepare_peer_sources=prepare_peer_sources)
        rows = mb * _TP * seq
        device = self.device
        self.source = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        self.flags = torch.zeros((mb, 16), dtype=torch.int32, device=device)
        self.done = torch.zeros(16, dtype=torch.int32, device=device)
        if self.compact_s8:
            self.compact_impl = implementation(TP8_HEADS)
            # The MC2 compute module owns these compiled handles.
            self.compact_producers = {None: self.compact_impl.compiled_handle(seq, device)}
        else:
            self.gated = torch.empty((rows, TP8_HEADS * D), dtype=torch.bfloat16, device=device)
            self.ready_stream = torch.npu.Stream(device=device)
            self.data_stream = torch.npu.Stream(device=device)
            self.producers[None] = compile_tp8_producer(seq)

        comm_name = backend.get_hccl_comm_name(device.index)
        self.comm = _hccl.get_comm_handle(comm_name)
        self.memory = _hccl.register_mem(
            self.comm, group_key, self.source.data_ptr(), self.source.numel() * self.source.element_size())
        self.channels, die = _acquire_mesh(_hccl, self.comm, group, group_key)
        # Reserve a valid target for plan registration. Each invocation binds a
        # distinct output address before placing its data tasks on the stream.
        prepare = self.lib.mc2_column_prepare_v2
        peer_arguments = ()
        if prepare_peer_sources:
            sources, tokens, epoch = _exchange_compact_sources(self.lib, group, group_key, self.source, self.shape)
            prepare = self.lib.mc2_column_prepare_v3
            peer_arguments = (sources, tokens, _TP, epoch)
        plan = prepare(
            self.comm, dist.get_rank(group), mb, seq, publication_rows(seq, mb), die, self.channels,
            self.source.data_ptr(), self.source.data_ptr(), self.flags.data_ptr(), self.done.data_ptr(),
            *peer_arguments)
        if not plan:
            self._raise('prepare CCU plan')
        self.plan = plan

    def _raise(self, action):
        detail = self.lib.mc2_column_error()
        raise RuntimeError(f'{action}: {detail.decode(errors="replace") if detail else "CCU runtime error"}')

    def producer(self, arguments, capturing):
        dtype = arguments['qkv_projection_weight'].dtype if arguments['mx_scale'] is not None else None
        if dtype not in self.producers:
            if capturing:
                raise RuntimeError('Warm up this MegaKDA QKV format eagerly before graph capture')
            self.producers[dtype] = compile_tp8_producer(self.shape[1], dtype)
        return self.producers[dtype]

    def run_compact_s8(self, arguments, capturing, current):
        # The producer writes whole destination shards in rank order. Finish
        # synchronizing peer readers on this stream before reusing the source.
        mb, sequence, _ = self.shape
        launch, geometry, dtype, tail, _ = self.compact_impl.prepare_optimized(
            arguments, _TP * mb, sequence, 32, out=self.source, workspaces=self.workspaces)
        if dtype not in self.compact_producers:
            if capturing:
                raise RuntimeError('Warm up this MegaKDA QKV format eagerly before graph capture')
            self.compact_producers[dtype] = self.compact_impl.compiled_handle(sequence, self.device, dtype)
        output = torch.empty(self.shape, dtype=torch.bfloat16, device=self.device)
        if self.lib.mc2_column_set_target(self.plan, output.data_ptr()):
            self._raise('bind CCU output')
        for value in (*launch, *tail):
            if isinstance(value, torch.Tensor):
                value.record_stream(current)
        output.record_stream(current)
        try:
            self.compact_producers[dtype](*launch, *geometry, 32, *tail)
            if self.lib.mc2_column_launch_single_s8(self.plan, current.npu_stream):
                self._raise('launch rank-major CCU ReduceScatter and reader completion')
            if not capturing:
                event = torch.npu.Event()
                event.record(current)
                self.last_eager = event
        except Exception:
            self.failed = True
            raise
        return output

    def run(self, arguments, serial):
        if self.failed:
            raise RuntimeError('A partial MC2 launch failed. Retire this communicator before retrying')
        capturing = torch.npu.is_current_stream_capturing()
        current = torch.npu.current_stream(self.device)
        if self.last_eager is not None and not capturing:
            current.wait_event(self.last_eager)
        if self.compact_s8:
            return self.run_compact_s8(arguments, capturing, current)
        producer = self.producer(arguments, capturing)
        launch = prepare_tp8_producer(
            arguments, self.source, self.gated, self.flags, self.done, self.workspaces)
        output = torch.empty(self.shape, dtype=torch.bfloat16, device=self.device)
        if self.lib.mc2_column_set_target(self.plan, output.data_ptr()):
            self._raise('bind CCU output')
        output.record_stream(self.data_stream)
        for value in launch:
            if isinstance(value, torch.Tensor):
                value.record_stream(current)
        self.ready_stream.wait_stream(current)
        self.data_stream.wait_stream(current)
        ready = self.lib.mc2_column_launch_ready_serial if serial else self.lib.mc2_column_launch_ready
        data = self.lib.mc2_column_launch_data_serial if serial else self.lib.mc2_column_launch_data
        try:
            if ready(self.plan, self.ready_stream.npu_stream):
                self._raise('launch CCU readiness')
            if data(self.plan, self.data_stream.npu_stream):
                self._raise('launch CCU ReduceScatter')
            self.data_stream.wait_stream(self.ready_stream)
            if self.lib.mc2_column_launch_finish(self.plan, self.data_stream.npu_stream):
                self._raise('launch CCU completion')
            producer(*launch)
            current.wait_stream(self.data_stream)
            if not capturing:
                event = torch.npu.Event()
                event.record(current)
                self.last_eager = event
        except Exception:
            self.failed = True
            raise
        return output

    def close(self):
        if self.plan is not None:
            self.lib.mc2_column_free(self.plan)
            self.plan = None
        for dtype in tuple(self.producers):
            self.producers[dtype].close()
            del self.producers[dtype]


@export('mega_recurrent_kda_mc2')
def export_mega_recurrent_kda_mc2():
    for sequence in _SEQUENCES:
        compile_tp8_producer(sequence).close()
        for dtype in _MX_FORMATS:
            compile_tp8_producer(sequence, dtype).close()
    compact = implementation(TP8_HEADS)
    for sequence in (S4_SEQUENCE_LENGTH, S8_SEQUENCE_LENGTH):
        compact._compile(sequence).close()
        for dtype in _MX_FORMATS:
            compact._compile(sequence, dtype).close()


def prepare_mega_recurrent_kda_mc2(group, hidden_states, *, communication_library=None):
    """Collectively prepare one TP8 binding before graph capture."""
    if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
        raise RuntimeError('Prepare the MC2 communicator eagerly before capture')
    if dist.get_world_size(group) != _TP:
        raise ValueError('MC2 requires an eight-rank process group')
    shape = _output_shape(hidden_states)
    key = group.group_name
    library = (Path(communication_library) if communication_library is not None else
               Path(__file__).resolve().parent / '_mc2' / 'mega_recurrent_kda_mc2.so')
    if not library.is_file():
        raise FileNotFoundError(f'Missing MC2 communication library: {library}')
    with _LOCK:
        failed = _FAILED_BINDINGS.get(key)
        if failed is not None and failed.group is group:
            raise RuntimeError('MC2 preparation previously failed. Use a fresh HCCL group before retrying')
        binding = _BINDINGS.get(key)
        if binding is None:
            with torch.npu.device(hidden_states.device):
                binding = _Binding.__new__(_Binding)
                try:
                    binding.__init__(group, f'MegaKDA-MC2-{key}', hidden_states, library)
                except Exception:
                    _FAILED_BINDINGS[key] = binding
                    raise
            _BINDINGS[key] = binding
        elif binding.group is not group or binding.device != hidden_states.device or binding.shape != shape:
            raise RuntimeError('Use a group prepared for this device and shape')
        return key


def clear_mega_recurrent_kda_mc2_cache(group):
    """Release local handles before destroying the group, after graphs retire."""
    key = group.group_name
    with _LOCK:
        binding = _BINDINGS.get(key)
        if binding is not None and binding.group is group:
            torch.npu.synchronize(binding.device)
            binding.close()
            del _BINDINGS[key]
        failed = _FAILED_BINDINGS.get(key)
        if failed is not None and failed.group is group:
            torch.npu.synchronize(failed.device)
            failed.close()
            del _FAILED_BINDINGS[key]


_LIBRARY = torch.library.Library('cannbotdsl_mega_recurrent_kda_mc2', 'DEF')
_LIBRARY.define(
    'run(Tensor hidden_states, Tensor qkv_projection_weight, Tensor decay_projection_a_weight, '
    'Tensor decay_projection_b_weight, Tensor beta_projection_weight, Tensor output_gate_projection_weight, '
    'Tensor output_norm_weight, Tensor output_projection_weight, Tensor conv1d_weight, '
    'Tensor(a!) conv_state, Tensor checkpoint_state, Tensor(b!) replay_u, Tensor(c!) replay_k, '
    'Tensor(d!) replay_decay, Tensor state_indices, Tensor conv_num_accepted_tokens, Tensor A_log, Tensor dt_bias, '
    'float scale, float lower_bound, float rms_norm_eps, Tensor? mx_scale, str group_name, bool serial) '
    '-> Tensor')


@torch.library.impl(_LIBRARY, 'run', 'Meta')
def _meta(*values):
    arguments = dict(zip(_FIELDS, values))
    _, shape = _metadata(arguments)
    return arguments['hidden_states'].new_empty(shape)


@torch.library.impl(_LIBRARY, 'run', 'PrivateUse1')
def _dispatch(*values):
    arguments = dict(zip(_FIELDS, values))
    tensors, shape = _metadata(arguments)
    group_key, serial = values[-2:]
    hidden = arguments['hidden_states']
    with torch.npu.device(hidden.device), _LOCK:
        binding = _BINDINGS.get(group_key)
        if binding is None or binding.device != hidden.device or binding.shape != shape:
            raise ValueError('Prepare this MC2 process group for the current device and shape before launch')
        if InputValidation.real_boundary(tensors, _STATE) != 32:
            raise ValueError('The TP8 MC2 producer requires 32 AIC and 64 AIV')
        output = binding.run(arguments, serial)
    return output


def mega_recurrent_kda_mc2(hidden_states, qkv_projection_weight, decay_projection_a_weight,
    decay_projection_b_weight, beta_projection_weight, output_gate_projection_weight,
    output_norm_weight, output_projection_weight, conv1d_weight, conv_state, checkpoint_state,
    replay_u, replay_k, replay_decay, state_indices, conv_num_accepted_tokens, A_log, dt_bias,
    scale, lower_bound, rms_norm_eps=1e-5, cu_seqlens=None, mx_scale=None, *, group, serial=False):
    """Run the TP8 S4/S8 producer and return the local ReduceScatter shard and aliased state."""
    if cu_seqlens is not None:
        raise ValueError('The TP8 MC2 producer takes BSH input')
    group_key = group if isinstance(group, str) else group.group_name
    if not isinstance(group, str) and not torch.compiler.is_compiling():
        if not torch.npu.is_current_stream_capturing() and group_key not in _BINDINGS:
            prepare_mega_recurrent_kda_mc2(group, hidden_states)
    output = torch.ops.cannbotdsl_mega_recurrent_kda_mc2.run(
        hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
        beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight,
        conv1d_weight, conv_state, checkpoint_state, replay_u, replay_k, replay_decay,
        state_indices, conv_num_accepted_tokens, A_log, dt_bias, scale, lower_bound, rms_norm_eps,
        mx_scale, group_key, serial)
    return output, conv_state, replay_u, replay_k, replay_decay
