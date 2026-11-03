"""Shared deterministic inputs for pytest; never stores run results."""
import hashlib
import torch

NAMES=['hidden_states','qkv_projection_weight','decay_projection_a_weight','decay_projection_b_weight',
 'beta_projection_weight','output_gate_projection_weight','output_norm_weight','output_projection_weight',
 'conv1d_weight','conv_state','checkpoint_state','replay_u','replay_k','replay_decay','state_indices',
 'conv_num_accepted_tokens','A_log','dt_bias']
WEIGHTS=(1,2,3,4,5,7)


def _make(config=None,*,device='cpu',poison=False):
    c=dict(B=2,N=6,S=8,layout='BSH',seed=3,max_batch=512,conv_step=2,checkpoint_step=3)
    c.update(config or {});b,n,s=c['B'],c['N'],c['S'];p=n*128;mb=c['max_batch']
    lengths=c.get('lengths',[s]*b);capacity=c.get('capacity',max(lengths,default=max(s,1)))
    blocks=c.get('blocks',b+2);length=c.get('L',max(max(lengths,default=1)+2,3))
    width=c.get('H',7168);g=torch.Generator().manual_seed(c['seed'])
    def rand(shape,dt=torch.bfloat16,scale=.02):
        if device=='meta':return torch.empty(shape,dtype=dt,device='meta')
        return (torch.randn(shape,generator=g)*scale).to(dt)
    xshape=(sum(lengths),width) if c['layout']=='TH' else (b,s,width)
    tensors=[rand(xshape),rand((3*p,width)),rand((128,width)),rand((p,128)),rand((n,width)),
        rand((p,width)),rand((128,),torch.float32,.2),rand((width,p)),rand((4,3*p))]
    conv_backing=rand((blocks*c['conv_step'],length,3*p));conv=conv_backing[::c['conv_step']]
    cp_backing=rand((blocks*c['checkpoint_step'],n,128,128),torch.float32,.002);cp=cp_backing[::c['checkpoint_step']]
    # Reserve records for max_batch; poison is used only in invariant tests,
    # ordinary precision cases initialize untouched space to finite zero.
    fill=float('nan') if poison else 0.
    records=[torch.full((mb,n,capacity,128),fill,dtype=dt,device=device) for dt in (torch.float32,torch.float16,torch.float32)]
    indices=torch.arange(b-1,-1,-1,dtype=torch.int32,device=device)
    counts=torch.zeros(b,dtype=torch.int32,device=device)
    tensors += [conv,cp,*records,indices,counts,rand((n,),torch.float32,.1),rand((n,128),torch.float32,.1)]
    if device=='meta':cu=torch.empty(b+1,dtype=torch.int32,device='meta') if c['layout']=='TH' else None
    else:cu=torch.tensor([0,*torch.tensor(lengths).cumsum(0).tolist()],dtype=torch.int32) if c['layout']=='TH' else None
    args=dict(zip(NAMES,tensors));args.update(scale=128**-.5,lower_bound=-5.,rms_norm_eps=1e-5,cu_seqlens=cu,max_batch=mb)
    if c.get('zero'):
        for name in NAMES[:11]+['A_log','dt_bias']:args[name].zero_()
        args['output_norm_weight'].fill_(1.)
    return args,dict(conv=conv_backing,checkpoint=cp_backing),c


def to_npu(args):
    import torch_npu
    result={}
    for name,value in args.items():
        if not isinstance(value,torch.Tensor):result[name]=value;continue
        if name in ('conv_state','checkpoint_state'):
            # Preserve genuine PA gaps; this is allocation/copy, not arithmetic.
            actual=torch.empty_strided(value.shape,value.stride(),dtype=value.dtype,device='npu')
            if value.shape[0]>0:
                span=(value.shape[0]-1)*value.stride(0)+value[0].numel()
                actual.as_strided((span,),(1,)).fill_(43.)
            actual.copy_(value)
        else:actual=value.npu()
        if name in [NAMES[i] for i in WEIGHTS]:actual=torch_npu.npu_format_cast(actual,29)
        result[name]=actual
    return result


def as_positional(args):return [args[name] for name in NAMES]


def _make_commit(config=None,device='cpu'):
    c=dict(B=2,N=6,S=9,max_batch=512,seed=3,checkpoint_step=3,block_num=32)
    c.update(config or {});b,n,s,mb=(c[k] for k in ('B','N','S','max_batch'));g=torch.Generator().manual_seed(c['seed'])
    def rand(shape,dt=torch.float32,scale=.02):
        if device=='meta':return torch.empty(shape,dtype=dt,device='meta')
        return (torch.randn(shape,generator=g)*scale).to(dt)
    pool=rand(((b+2)*c['checkpoint_step'],n,128,128),scale=.002)
    cp=pool[::c['checkpoint_step']]
    accepted=torch.tensor(c.get('accepted',[0,s][:b] if b<=2 else [i%(s+1) for i in range(b)]),dtype=torch.int32,device=device)
    if accepted.ndim==0:accepted=accepted.expand(b).clone()
    return dict(checkpoint_state=cp,replay_u=rand((mb,n,s,128)),replay_k=rand((mb,n,s,128),torch.float16),
        replay_decay=torch.sigmoid(rand((mb,n,s,128))),num_accepted_tokens=accepted,
        state_indices=torch.arange(b-1,-1,-1,dtype=torch.int32,device=device),block_num=c['block_num'],max_batch=mb)


def make(config=None,*,device='cpu',poison=False):
    assert device in ('cpu','meta'),'Use to_npu to preserve PA strides and NZ weights'
    with torch.device(device):return _make(config,device=device,poison=poison)


def make_commit(config=None,device='cpu'):
    assert device in ('cpu','meta')
    with torch.device(device):return _make_commit(config,device=device)


def digest(tensor):
    if tensor.device.type in ('npu','privateuseone'):
        import torch_npu
        if torch_npu.get_npu_format(tensor)==29:tensor=torch_npu.npu_format_cast(tensor,2)
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def manifest(args):
    result={}
    for name,t in args.items():
        if not isinstance(t,torch.Tensor):continue
        entry=dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),sha256=digest(t))
        if t.device.type in ('npu','privateuseone'):
            import torch_npu
            entry['npu_format']=int(torch_npu.get_npu_format(t))
        result[name]=entry
    return result


def mutate(args,kind):
    """Mutations describe the new contract, independent of historical messages."""
    if kind=='missing_cu':args['cu_seqlens']=None
    elif kind=='extra_cu':args['cu_seqlens']=torch.arange(args['state_indices'].numel()+1,dtype=torch.int32,device=args['hidden_states'].device)
    elif kind=='cu_start':args['cu_seqlens'][0]=1
    elif kind=='cu_end':args['cu_seqlens'][-1]-=1
    elif kind=='cu_empty':args['cu_seqlens'][1]=args['cu_seqlens'][0]
    elif kind=='cu_descending':args['cu_seqlens'][1]=-1
    elif kind=='cu_dtype':args['cu_seqlens']=args['cu_seqlens'].float()
    elif kind=='cu_shape':args['cu_seqlens']=args['cu_seqlens'].reshape(1,-1)
    elif kind=='negative_index':args['state_indices'][0]=-1
    elif kind=='index_oob':args['state_indices'][0]=args['conv_state'].shape[0]
    elif kind=='duplicate_index':args['state_indices'][1]=args['state_indices'][0]
    elif kind=='count_negative':args['conv_num_accepted_tokens'][0]=-1
    elif kind=='count_oob':args['conv_num_accepted_tokens'][0]=args['conv_state'].shape[1]-1
    elif kind=='u_fp16':args['replay_u']=args['replay_u'].half()
    elif kind=='record_layout':args['replay_k']=args['replay_k'].transpose(1,2).contiguous()
    elif kind=='checkpoint_shape':args['checkpoint_state']=args['checkpoint_state'][:-1]
    elif kind=='hidden_dtype':args['hidden_states']=args['hidden_states'].half()
    elif kind=='inner_stride':args['conv_state']=args['conv_state'].transpose(1,2)
    elif kind=='epsilon':args['rms_norm_eps']=1e-40
    elif kind=='epsilon_zero':args['rms_norm_eps']=0.
    elif kind=='lower_bound':args['lower_bound']=1.
    elif kind=='scale':args['scale']=float('nan')
    elif kind=='missing_k':args.pop('replay_k')
    elif kind=='missing_decay':args.pop('replay_decay')
    elif kind=='weight_nd':
        import torch_npu
        args['qkv_projection_weight']=torch_npu.npu_format_cast(args['qkv_projection_weight'],2)
    elif kind=='pa_nz':
        import torch_npu
        args['conv_state']=torch_npu.npu_format_cast(args['conv_state'],29)
    elif kind is not None:raise KeyError(kind)
    return args
